"""Synthetic sealed Manager catalog -> compact scoring integration.

Modeled on audit/test_pod_seal.py: a real pod seal over a temporary
Manager DB (tiny synthetic PNGs, identity-only prepare executor), then
the trusted catalog projection feeding score_replay_stream through the
compact pod projection. No network, no real databases, no models.
"""
import copy
import hashlib
import hmac
import io
import json
import secrets
import tempfile
import unittest
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from audit.test_optimizer_store import plan as store_plan, versions
from audit.test_optimizer_store import profile as store_profile
from audit.test_pod_scoring import make_result
from manager import optimizer_data as data, optimizer_store, pod_api, pod_preparation as pod
from manager.catalog import Catalog
from manager.optimizer_api import OptimizerAccess
from manager.optimizer_contract import digest, snapshot_digest
from manager.pod_metrics import PodMetricsError, StreamingScorer, group_assignments_sha256
from manager.pod_preparation_groups import Candidate, Inventory, Post, Prior, inventory_receipt
from manager.pod_scoring import ReuseReceipt, TargetBinding, score_replay_stream
from manager import pod_scoring_catalog as catalog_mod
from manager.optimizer_contract import profile_digest, validate_profile
from manager.pod_scoring_catalog import (ApprovedTarget, PodScoringCatalogError,
                                         build_projection, reverify_projection,
                                         score_with_reverification)
from wdv3_server.contract import PROTOCOL, Plan, digest as contract_digest
from wdv3_server.journal import encode_result
from wdv3_server.manifest import LIMITS, Memory, Original, schedule
from wdv3_server.prepare import prepare_adapter
from wdv3_server.receipts import Challenge, Environment
from wdv3_server.replay_projection import ReplayProjector

VOCAB_CSV = b"name,category\nx,0\ny,0\nz,0\nsecret_character,4\nsafe_rating,9\n"
VOCAB_PIN = sha256(VOCAB_CSV).hexdigest()
PERSON_PIN = sha256(b"person-weights").hexdigest()


def strict_profile(threshold=0.35):
    """Compatible profile: labels bound to VOCAB_PIN, one YOLO Person detector."""
    profile = store_profile(threshold)
    profile["tagger"]["labels_sha256"] = VOCAB_PIN
    detector = dict(profile["detectors"][0])
    detector["name"] = "person"
    detector["model_sha256"] = PERSON_PIN
    profile["detectors"] = [detector]
    return profile
CALLS5 = {"wd_load", "wd_inference", "yolo_load", "yolo_inference", "sam_inference"}
SOURCE_PROFILES = ({"name": "pilot", "variant": "E"},)
TARGET_A = TargetBinding("A", sha256(b"target-a").hexdigest(), "pilot")
TARGET_C = TargetBinding("C", sha256(b"target-c").hexdigest(), "pilot")


def png(index, salt):
    with io.BytesIO() as raw, Image.new("RGB", (2, 1), (index % 256, index // 256, 3)) as img:
        info = PngImagePlugin.PngInfo()
        info.add_text("salt", str(salt))
        img.save(raw, "PNG", pnginfo=info)
        return raw.getvalue()


def md5(raw):
    return hashlib.md5(raw, usedforsecurity=False).hexdigest()


def grant(p):
    return dict(protocol=PROTOCOL, role=p.role, generation=p.generation,
                session_id=p.session_id, plans=[p.sha256])


class PodScoringCatalog(unittest.TestCase):
    def setup_campaign(self, count=297):
        work = self.enterContext(tempfile.TemporaryDirectory())
        trusted = self.enterContext(Catalog(Path(work) / "old").open(True))
        self.catalog_new = Catalog(Path(work) / "new")
        db = self.enterContext(self.catalog_new.open(True))
        pilots = [png(i, "blind") for i in range(1, 5)]
        hashes = [hashlib.sha256(raw).hexdigest() for raw in pilots]
        self.enterContext(patch.object(data, "REVEALED_PILOT_IMAGE_SHA256",
                                       frozenset(hashes)))
        data.register_pilot_pixels(trusted, pilots)
        posts, prior, candidates, images = [], [], [], {}
        for i in range(1, 15):
            raw = png(i, "original")
            ident = data.image_identity(raw)
            prior.append(Prior(md5(raw), ident["image_sha256"], ident["pixel_sha256"],
                               i if i <= 12 else None, hashes[i - 1] if i <= 4 else None))
            if i <= 12:
                posts.append(Post(i, None, md5(raw)))
        posts.append(Post(90, 1, md5(b"excluded parent")))
        # Unique label per candidate (shared only by the duplicate-pixel
        # pair 102/103, as in the seal fixture): a single shared label pin
        # would token-connect every frame into one group. The label text
        # is an OOV tag whose join-hash is the frame's label pin.
        self.label_texts = {}
        for i in range(100, 100 + count):
            color = {101: 2, 103: 102, 105: 104}.get(i, i)
            raw = png(color, i)
            images[f"{i}.png"] = raw
            ident = data.image_identity(raw)
            text = f"x{102 if i == 103 else i}"
            self.label_texts[f"{i}.png"] = text
            label_pin = sha256(text.encode()).hexdigest()
            posts.append(Post(i, {100: 90, 106: 101, 109: 108}.get(i), md5(raw)))
            original = Original(f"{i:032x}", ident["image_sha256"], len(raw), "png", 2, 1)
            candidates.append(Candidate(i, original, label_pin))
        source = inventory_receipt(posts, prior, candidates, VOCAB_PIN)
        inventory = Inventory(tuple(posts), tuple(prior), tuple(candidates),
                              VOCAB_PIN, digest(source))
        prep_env = Environment("operator", "pod1 ssh-ed25519 YWJj", 8189, "a" * 32,
                               digest("volume A"))
        search_env = Environment("operator", "pod2 ssh-ed25519 eHl6", 8189, "b" * 32,
                                 digest("volume B"))
        self.isolation = pod.Isolation(inventory.commitment,
                                       (prep_env,) * ((count + 127) // 128),
                                       search_env, True)
        sessions = [(secrets.token_hex(16), 1,
                     Challenge(secrets.token_hex(16), env.node, digest("code"),
                               digest("versions"), self.isolation.evidence_sha256,
                               env.commitment))
                    for env in self.isolation.prepare]
        campaign = pod.Campaign.build(inventory, sessions)
        envelopes, keys = [], []
        for spec in campaign.requests:
            p, challenge = spec.plan, spec.challenge
            key = secrets.token_bytes(32)
            executor, accept = prepare_adapter(spec, key=key, runtime=challenge,
                                               available=lambda: Memory(2 << 30, 0),
                                               upload=lambda ref: io.BytesIO(
                                                   images[f"{int(ref, 16)}.png"]))
            receipt = accept(p, executor(p, lambda _: None, lambda: False))
            job = secrets.token_hex(16)
            self.assertLessEqual(len(encode_result(job, p.sha256, receipt)), 60 * 1024)
            envelopes.append(dict(job_id=job, plan_sha256=p.sha256, result=receipt))
            keys.append(key)
        for func in ("manager.optimizer_data.image_identity",
                     "PIL.Image.open", "PIL.Image.Image.load"):
            self.enterContext(patch(func, side_effect=AssertionError("client decoded")))
        pod.copy_pilots(db, trusted)
        key_hashes = [hashlib.sha256(k).hexdigest() for k in keys]
        operator_key = secrets.token_bytes(32)
        payload = pod.audit_payload(source, self.isolation,
                                    [s.plan.sha256 for s in campaign.requests], key_hashes)
        pod.provision(db, campaign, inventory_sha256=inventory.commitment,
                      grants=[grant(s.plan) for s in campaign.requests],
                      key_hashes=key_hashes, inventory_receipt=source,
                      isolation=self.isolation, operator_key=operator_key,
                      audit_mac=hmac.digest(operator_key, payload, "sha256").hex())
        for index, envelope in enumerate(envelopes):
            pod.import_receipt(db, campaign, tuple(keys), index,
                               job_id=envelope["job_id"], envelope=envelope)
        actual = pod.plan_split(db, campaign, tuple(keys))
        self.split = pod.seal_split(db, campaign, tuple(keys), self.isolation,
                                    expected_plan_sha256=digest(actual))
        baseline = store_plan()
        baseline["snapshot"] = data.search_snapshot(db, self.split)
        run = optimizer_store.create_run(db, baseline, split_id=self.split,
                                         versions=versions())["id"]
        self.run2 = optimizer_store.create_run(
            db, copy.deepcopy(baseline), split_id=self.split,
            versions=versions())["id"]
        self.db, self.campaign, self.keys = db, campaign, tuple(keys)
        self.access = data.AccessContext("queue", self.split, run)
        self.run = run
        self.profile_input = [{"name": "pilot", "variant": "E"}]
        # Real grant path: pod-only optimizer access bound to this run.
        config = dict(schema_version=1,
                      operator_token_sha256=sha256(b"operator").hexdigest(),
                      grants={"podgrant": dict(
                          token_sha256=sha256(b"grant-token").hexdigest(),
                          split_id=self.split, pod_only=True, versions=versions())})
        self.access_config_text = json.dumps(config)
        (self.catalog_new.data / "optimizer-access.json").write_text(
            self.access_config_text, encoding="utf-8")
        db.commit()  # release the write lock before OptimizerAccess opens its own
        self.api_access = OptimizerAccess(self.catalog_new)
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT INTO optimizer_api_runs VALUES(?,?,?)",
                   (run, "podgrant", self.api_access._policy("podgrant")))
        db.commit()  # seal+run+grant committed; no transaction held open
        # Independently derived expected entries/plan (test-side oracle).
        eligible = data._eligible_frames(db, self.split, "search")
        originals = {f"{c.post_id}.{c.original.ext}": c.original
                     for c in campaign.inventory.candidates}
        self.entries = tuple(replace(originals[f["id"]], ref=ref)
                             for f, ref in eligible)
        record = data._split(db, self.split)
        self.plan = Plan(PROTOCOL, "a" * 32, 1, "search", "search",
                         record["manifest_digest"],
                         tuple(e.commitment for e in self.entries),
                         schedule(self.entries),
                         contract_digest(list(SOURCE_PROFILES)), LIMITS,
                         digest("versions"), VOCAB_PIN)
        self.record = record

    @contextmanager
    def _search_tx(self, grant="podgrant", surface="queue"):
        # Fresh OptimizerAccess from storage on every entry (no captured
        # grants): the same documented final-authorization path.
        fresh = OptimizerAccess(self.catalog_new)
        with pod_api.search_access(fresh, grant, write=True,
                                    surface=surface) as (db, scope, _run):
            yield db, scope

    def build(self, **overrides):
        args = dict(source_plan=self.plan, grant_name="podgrant",
                    source_profiles=tuple(self.profile_input),
                    expected_node_sha256=self.isolation.search.node)
        args.update(overrides)
        with self._search_tx() as (db, scope):
            return build_projection(db, scope, self.campaign, self.keys, **args)

    def compact_stream(self, projection):
        projector = ReplayProjector(plan_sha256=self.plan.sha256)
        compact = []
        for index, entry in enumerate(projection.source_entries):
            for target, tags in ((0, ["x"]), (1, [])):
                result = make_result(tags)
                from wdv3_server.replay_projection import frame_signature as _sig
                compact.append(projector.feed(dict(
                    index=index, ref=entry.ref, target=target, profile="pilot",
                    profile_digest=(TARGET_A if target == 0 else TARGET_C).profile_sha256,
                    caption="x", parity=_sig(result), result=result)))
        return compact, projector.finish()

    def test_sealed_projection_scores_compact_stream(self):
        self.setup_campaign()
        projection = self.build()
        self.assertEqual(projection.manifest_sha256, self.record["manifest_digest"])
        self.assertEqual(projection.vocabulary_sha256, VOCAB_PIN)
        self.assertEqual(projection.source_entries, self.entries)
        self.assertGreaterEqual(projection.control_groups, 20)
        self.assertEqual(projection.search_snapshot_sha256,
                         snapshot_digest(data.search_snapshot(self.db, self.split)))
        self.assertEqual(projection.group_assignments_sha256,
                         group_assignments_sha256(projection.split_frames))
        self.assertEqual({row["part"] for row in projection.split_frames}, {"search"})

        compact, replay_terminal = self.compact_stream(projection)
        # Frozen nested inputs: mutating the caller's profile dict after
        # the build cannot rewrite the projection (or its plan binding).
        self.profile_input[0]["variant"] = "evil"
        self.assertEqual(projection.source_profiles[0]["variant"], "E")

        def headers(cost):
            return dict(cost_us=cost, complete=True, mode="reuse_only",
                        model_calls=dict.fromkeys(CALLS5, 0))

        with tempfile.TemporaryDirectory() as tmp:
            # No catalog transaction is open while the stream is scored;
            # reverification happens in a fresh search_access afterward.
            self.assertFalse(self.db.in_transaction)
            result = score_with_reverification(
                iter(compact), projection,
                catalog=self.catalog_new, grant_name="podgrant",
                campaign=self.campaign, keys=self.keys,
                expected_node_sha256=self.isolation.search.node,
                references=lambda frame_id: [self.label_texts[frame_id]],
                general_vocabulary=VOCAB_CSV,
                terminal={"end": self.plan.sha256, "counters": [
                    dict(wd_load=1, wd_inference=3, yolo_load=1,
                         yolo_inference=2, sam_inference=0)]},
                replay_terminal=replay_terminal,
                targets=(TARGET_A, TARGET_C),
                reuse_receipt=ReuseReceipt(True, "reuse_only",
                                           dict.fromkeys(CALLS5, 0)),
                profile_headers={"A": headers(100), "C": headers(150)},
                spool_dir=tmp)
            spooled_a = list(result["history_values"]["A"])
        frames = len(self.entries)
        self.assertGreaterEqual(frames, 100)
        self.assertEqual(result["report"]["frames"], frames)
        self.assertEqual(result["report"]["selected"], "A")
        # References are per-frame OOV tags (unique label tokens), so the
        # in-vocab prediction ["x"] matches none; selection falls to cost.
        self.assertEqual(result["report"]["profiles"]["A"]["all"]["matches"], 0)
        self.assertEqual(result["report"]["profiles"]["C"]["all"]["matches"], 0)
        self.assertEqual(result["source"]["source_profile_count"], 1)
        self.assertEqual(result["replay"]["rows"], frames * 2)
        self.assertEqual(len(spooled_a), frames)

        # No replay terminal, no score: the kwargs builder refuses by type.
        with self.assertRaises(TypeError):
            projection.scoring_kwargs(
                references=lambda frame_id: ["x"], general_vocabulary=VOCAB_CSV,
                terminal={"end": self.plan.sha256, "counters": []},
                targets=(TARGET_A,), reuse_receipt=ReuseReceipt(
                    True, "reuse_only", dict.fromkeys(CALLS5, 0)),
                profile_headers={"A": headers(1)}, spool_dir="unused")

    def test_substitutions_and_premature_close_refused(self):
        self.setup_campaign()
        projection = self.build()

        def refused(**overrides):
            with self.assertRaises(PodScoringCatalogError):
                self.build(**overrides)

        with self.subTest(case="plan_inputs_reversed"):
            refused(source_plan=replace(self.plan,
                                        inputs=tuple(reversed(self.plan.inputs))))
        with self.subTest(case="source_profiles_substituted"):
            refused(source_profiles=({"name": "pilot", "variant": "evil"},))
        with self.subTest(case="wrong_run"):
            with self._search_tx() as (db, _scope):
                with self.assertRaises(PodScoringCatalogError):
                    build_projection(
                        db, data.AccessContext("queue", self.split, "f" * 32),
                        self.campaign, self.keys, source_plan=self.plan,
                        source_profiles=tuple(self.profile_input), grant_name="podgrant")
        with self.subTest(case="wrong_surface"):
            with self._search_tx(surface="api") as (db, scope):
                with self.assertRaises(PodScoringCatalogError):
                    build_projection(
                        db, scope, self.campaign, self.keys,
                        source_plan=self.plan,
                        source_profiles=tuple(self.profile_input), grant_name="podgrant")
        with self.subTest(case="wrong_grant"):
            with self.assertRaises(Exception):
                with self._search_tx(grant="nope"):
                    pass
        with self.subTest(case="vocabulary_mismatch"):
            with self._search_tx() as (db, scope):
                with self.assertRaises(PodScoringCatalogError):
                    build_projection(
                        db, scope,
                        replace(self.campaign,
                                inventory=replace(
                                    self.campaign.inventory,
                                    vocabulary_sha256=sha256(b"other").hexdigest())),
                        self.keys, source_plan=self.plan,
                        source_profiles=tuple(self.profile_input), grant_name="podgrant")
        with self.subTest(case="wrong_node"):
            refused(expected_node_sha256=digest("other-node"))

        # Group/frame substitution in the materialised projection rows is
        # caught downstream by the catalog-issued pins.
        rows = [dict(row) for row in projection.split_frames]
        swapped = next(i for i, row in enumerate(rows)
                       if row["group_key"] != rows[0]["group_key"])
        rows[0]["group_key"], rows[swapped]["group_key"] = (
            rows[swapped]["group_key"], rows[0]["group_key"])
        with self.subTest(case="group_key_permuted_rows"):
            with self.assertRaises(PodMetricsError):
                StreamingScorer(
                    manifest=projection.manifest,
                    manifest_sha256=projection.manifest_sha256,
                    vocabulary_sha256=projection.vocabulary_sha256,
                    profiles={"A": TARGET_A.profile_sha256},
                    split_frames=rows,
                    search_snapshot_sha256=projection.search_snapshot_sha256,
                    group_assignments_sha256=projection.group_assignments_sha256,
                    references=lambda frame_id: ["x"],
                    general_vocabulary=VOCAB_CSV, run_complete=True,
                    run_mode="reuse_only",
                    run_model_calls=dict.fromkeys(CALLS5, 0),
                    control_groups=projection.control_groups)
        rows = [dict(row) for row in projection.split_frames]
        rows[0]["image_sha256"] = sha256(b"substituted-frame").hexdigest()
        with self.subTest(case="frame_image_substituted"):
            with self.assertRaises(PodMetricsError):
                StreamingScorer(
                    manifest=projection.manifest,
                    manifest_sha256=projection.manifest_sha256,
                    vocabulary_sha256=projection.vocabulary_sha256,
                    profiles={"A": TARGET_A.profile_sha256},
                    split_frames=rows,
                    search_snapshot_sha256=projection.search_snapshot_sha256,
                    group_assignments_sha256=projection.group_assignments_sha256,
                    references=lambda frame_id: ["x"],
                    general_vocabulary=VOCAB_CSV, run_complete=True,
                    run_mode="reuse_only",
                    run_model_calls=dict.fromkeys(CALLS5, 0),
                    control_groups=projection.control_groups)

        # A later reveal of a CLOSED token cannot move the strict
        # seal-time reconstruction: assignments pin stays identical.
        with self._search_tx() as (db, _scope):
            closed_image = db.execute(
                """SELECT image_sha256 FROM optimizer_split_frames
                   WHERE split=? AND part='closed' ORDER BY frame_id LIMIT 1""",
                (self.split,)).fetchone()[0]
            data.reveal_identities(db, {("image", closed_image)},
                                   source="audit", reason="closed reveal")
        rebuilt = self.build()
        self.assertEqual(rebuilt.group_assignments_sha256,
                         projection.group_assignments_sha256)
        self.assertEqual(rebuilt.search_snapshot_sha256,
                         projection.search_snapshot_sha256)

        # Search closed after the projection (a reveal write in the
        # history log): scoring runs lock-free, reverification in the
        # fresh transaction refuses, and the spools are cleaned up.
        compact, replay_terminal = self.compact_stream(projection)

        def headers(cost):
            return dict(cost_us=cost, complete=True, mode="reuse_only",
                        model_calls=dict.fromkeys(CALLS5, 0))

        with tempfile.TemporaryDirectory() as tmp:
            with self._search_tx() as (db, _scope):
                data.reveal_identities(
                    db, {("image", projection.split_frames[0]["image_sha256"])},
                    source="audit", reason="close search")
            with self.assertRaises(PodScoringCatalogError):
                score_with_reverification(
                    iter(compact), projection,
                    catalog=self.catalog_new, grant_name="podgrant",
                    campaign=self.campaign, keys=self.keys,
                    expected_node_sha256=self.isolation.search.node,
                    references=lambda frame_id: [self.label_texts[frame_id]],
                    general_vocabulary=VOCAB_CSV,
                    terminal={"end": self.plan.sha256, "counters": [
                        dict(wd_load=1, wd_inference=3, yolo_load=1,
                             yolo_inference=2, sam_inference=0)]},
                    replay_terminal=replay_terminal,
                    targets=(TARGET_A, TARGET_C),
                    reuse_receipt=ReuseReceipt(True, "reuse_only",
                                               dict.fromkeys(CALLS5, 0)),
                    profile_headers={"A": headers(100), "C": headers(150)},
                    spool_dir=tmp)
            self.assertEqual(list(Path(tmp).glob("*.values")), [])

        # Premature close: no open transaction, no projection.
        self.assertFalse(self.db.in_transaction)
        with self.assertRaises(PodScoringCatalogError):
            build_projection(self.db, self.access, self.campaign, self.keys,
                             source_plan=self.plan,
                             source_profiles=tuple(self.profile_input), grant_name="podgrant")


    def _score_kwargs(self, compact, replay_terminal, tmp):
        def headers(cost):
            return dict(cost_us=cost, complete=True, mode="reuse_only",
                        model_calls=dict.fromkeys(CALLS5, 0))

        return dict(references=lambda frame_id: [self.label_texts[frame_id]],
                    general_vocabulary=VOCAB_CSV,
                    terminal={"end": self.plan.sha256, "counters": [
                        dict(wd_load=1, wd_inference=3, yolo_load=1,
                             yolo_inference=2, sam_inference=0)]},
                    replay_terminal=replay_terminal,
                    targets=(TARGET_A, TARGET_C),
                    reuse_receipt=ReuseReceipt(True, "reuse_only",
                                               dict.fromkeys(CALLS5, 0)),
                    profile_headers={"A": headers(100), "C": headers(150)},
                    spool_dir=tmp)

    def test_approved_targets_facts_frozen_and_invalid_refused(self):
        self.setup_campaign()
        chosen = [strict_profile(0.35), strict_profile(0.5)]
        approved = (ApprovedTarget("A", chosen[0]), ApprovedTarget("C", chosen[1]))
        filter_pin = sha256(b"filter-v1").hexdigest()
        source_e = strict_profile(0.4)
        plan_e = replace(self.plan,
                         profiles_sha256=contract_digest([source_e]))
        projection = self.build(source_plan=plan_e, source_profiles=(source_e,),
                                approved_targets=approved,
                                expected_filter_version=filter_pin)
        self.assertEqual([b.code for b in projection.approved_targets], ["A", "C"])
        for binding, raw in zip(projection.approved_targets, chosen):
            self.assertEqual(binding.profile_sha256,
                             profile_digest(validate_profile(raw)))
            self.assertEqual(binding.profile_name, "base")
        facts = projection.expected_replay_facts
        self.assertEqual(facts["filter_version"], filter_pin)
        self.assertEqual(facts["targets"][0]["weights"],
                         {"wd": "a" * 64, "detectors": {"person": PERSON_PIN}})
        self.assertEqual(projection.expected_refs,
                         tuple(e.ref for e in projection.source_entries))
        kwargs = projection.scoring_kwargs(
            references=lambda frame_id: ["x"], general_vocabulary=VOCAB_CSV,
            terminal={"end": self.plan.sha256, "counters": []},
            replay_terminal={}, targets=projection.approved_targets,
            reuse_receipt=ReuseReceipt(True, "reuse_only",
                                       dict.fromkeys(CALLS5, 0)),
            profile_headers={}, spool_dir="unused")
        self.assertEqual(kwargs["expected_replay_facts"], facts)
        # Caller mutation after build cannot rewrite frozen facts/profiles.
        chosen[0]["full"]["gen_threshold"] = 9.9
        self.assertEqual(projection.expected_replay_facts, facts)
        self.assertEqual(projection.approved_profiles[0]["full"]["gen_threshold"], 0.35)
        # WD pin differing from the pinned source profile refuses at build.
        wrong_wd = strict_profile(0.35)
        wrong_wd["tagger"]["weights_sha256"] = "b" * 64
        with self.assertRaises(PodScoringCatalogError):
            self.build(source_plan=plan_e, source_profiles=(source_e,),
                       approved_targets=(ApprovedTarget("A", wrong_wd),),
                       expected_filter_version=filter_pin)
        # Approved targets without an expected filter version refuse.
        with self.assertRaises(PodScoringCatalogError):
            self.build(approved_targets=approved)
        # Non-Person/Face enabled YOLO refuses even with matching weights.
        bow = strict_profile(0.35)
        bow["detectors"][0]["name"] = "bow_yolo"
        with self.assertRaises(PodScoringCatalogError):
            self.build(source_plan=plan_e, source_profiles=(source_e,),
                       approved_targets=(ApprovedTarget("A", bow),),
                       expected_filter_version=filter_pin)
        # Labels pin not bound to the manifest vocabulary refuses.
        bad_labels = strict_profile(0.35)
        bad_labels["tagger"]["labels_sha256"] = "b" * 64
        with self.assertRaises(PodScoringCatalogError):
            self.build(source_plan=plan_e, source_profiles=(source_e,),
                       approved_targets=(ApprovedTarget("A", bad_labels),),
                       expected_filter_version=filter_pin)
        # Ambiguous detector weights across pinned sources refuse.
        other_source = strict_profile(0.45)
        other_source["detectors"][0]["model_sha256"] = sha256(b"other").hexdigest()
        plan_two = replace(self.plan, profiles_sha256=contract_digest(
            [source_e, other_source]))
        unpinned = strict_profile(0.35)
        unpinned["detectors"][0]["model_sha256"] = None
        with self.assertRaises(PodScoringCatalogError):
            self.build(source_plan=plan_two,
                       source_profiles=(source_e, other_source),
                       approved_targets=(ApprovedTarget("A", unpinned),),
                       expected_filter_version=filter_pin)
        # A source with an enabled SAM refuses even for a Full-only target.
        sam_source = strict_profile(0.4)
        sam_source["detectors"].append(store_profile()["detectors"][1])
        plan_sam = replace(self.plan, profiles_sha256=contract_digest([sam_source]))
        full_only = strict_profile(0.35)
        full_only["detectors"] = []
        with self.assertRaises(PodScoringCatalogError):
            self.build(source_plan=plan_sam, source_profiles=(sam_source,),
                       approved_targets=(ApprovedTarget("A", full_only),),
                       expected_filter_version=filter_pin)
        # Foreign labels in ANY pinned source (even unused) refuse.
        bad_source = strict_profile(0.45)
        bad_source["tagger"]["labels_sha256"] = "b" * 64
        plan_two = replace(self.plan, profiles_sha256=contract_digest(
            [source_e, bad_source]))
        with self.assertRaises(PodScoringCatalogError):
            self.build(source_plan=plan_two,
                       source_profiles=(source_e, bad_source),
                       approved_targets=(ApprovedTarget("A", strict_profile(0.35)),),
                       expected_filter_version=filter_pin)
        # Two pinned sources with different WD weights: one archive has
        # one WD identity, even when the target matches the first source.
        other_wd = strict_profile(0.45)
        other_wd["tagger"]["weights_sha256"] = "b" * 64
        plan_two_wd = replace(self.plan, profiles_sha256=contract_digest(
            [source_e, other_wd]))
        with self.assertRaises(PodScoringCatalogError):
            self.build(source_plan=plan_two_wd,
                       source_profiles=(source_e, other_wd),
                       approved_targets=(ApprovedTarget("A", strict_profile(0.35)),),
                       expected_filter_version=filter_pin)
        # A generator of approved targets is materialized exactly once.
        fresh_approved = (ApprovedTarget("A", strict_profile(0.35)),
                          ApprovedTarget("C", strict_profile(0.5)))
        gen_projection = self.build(
            source_plan=plan_e, source_profiles=(source_e,),
            approved_targets=(x for x in fresh_approved),
            expected_filter_version=filter_pin)
        self.assertEqual(len(gen_projection.approved_profiles), 2)
        self.assertEqual(gen_projection.expected_replay_facts["targets"][0]
                         ["weights"]["detectors"], {"person": PERSON_PIN})

    def test_score_with_reverification_digest_checked_before_rows(self):
        self.setup_campaign()
        projection = self.build()
        projection.source_profiles[0]["variant"] = "evil"  # nested mutation
        compact, replay_terminal = self.compact_stream(projection)
        consumed = []

        def counting():
            for row in compact:
                consumed.append(row["index"])
                yield row

        with tempfile.TemporaryDirectory() as spool_tmp:
            with self.assertRaises(PodScoringCatalogError):
                score_with_reverification(
                    counting(), projection, catalog=self.catalog_new,
                    grant_name="podgrant", campaign=self.campaign, keys=self.keys,
                    expected_node_sha256=self.isolation.search.node,
                    **self._score_kwargs(compact, replay_terminal, spool_tmp))
        self.assertEqual(consumed, [])  # refused before a single row was read

    def test_final_authorization_fresh_config_run_and_closure(self):
        self.setup_campaign()
        projection = self.build()
        self.assertEqual(projection.grant_name, "podgrant")
        self.assertEqual(projection.run_id, self.run)
        self.assertEqual(len(projection.projection_sha256), 64)

        # Nested mutation of the frozen projection is caught by reverify.
        with self._search_tx() as (db, scope):
            derived = reverify_projection(
                projection, db, scope, self.campaign, self.keys,
                expected_node_sha256=self.isolation.search.node)
            self.assertEqual(derived.projection_sha256,
                             projection.projection_sha256)
            saved_profile = copy.deepcopy(projection.source_profiles[0])
            projection.source_profiles[0]["variant"] = "evil"
            with self.assertRaises(PodScoringCatalogError):
                reverify_projection(projection, db, scope, self.campaign,
                                    self.keys)
            projection.source_profiles[0].update(saved_profile)
            saved_manifest = copy.deepcopy(projection.manifest)
            projection.manifest["groups"] = list(
                reversed(projection.manifest["groups"]))
            with self.assertRaises(PodScoringCatalogError):
                reverify_projection(projection, db, scope, self.campaign,
                                    self.keys)
            projection.manifest.clear()
            projection.manifest.update(saved_manifest)

        # Grant revoked in the operator config mid-stream: the final
        # authorization loads fresh config and refuses; spools cleaned.
        compact, replay_terminal = self.compact_stream(projection)

        def revoking_rows():
            for pos, row in enumerate(compact):
                if pos == 0:
                    config = json.loads(self.access_config_text)
                    config["grants"] = {"othergrant": config["grants"]["podgrant"]}
                    (self.catalog_new.data / "optimizer-access.json").write_text(
                        json.dumps(config), encoding="utf-8")
                yield row

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PodScoringCatalogError):
                score_with_reverification(
                    revoking_rows(), projection, catalog=self.catalog_new,
                    grant_name="podgrant", campaign=self.campaign, keys=self.keys,
                    expected_node_sha256=self.isolation.search.node,
                    **self._score_kwargs(compact, replay_terminal, tmp))
            self.assertEqual(list(Path(tmp).glob("*.values")), [])
        (self.catalog_new.data / "optimizer-access.json").write_text(
            self.access_config_text, encoding="utf-8")

        # Run substituted (same split) mid-stream: final run_id mismatch.
        def swapping_rows():
            for pos, row in enumerate(compact):
                if pos == 0:
                    self.db.execute(
                        "UPDATE optimizer_api_runs SET run=? WHERE grant_name='podgrant'",
                        (self.run2,))
                    self.db.commit()
                yield row

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PodScoringCatalogError):
                score_with_reverification(
                    swapping_rows(), projection, catalog=self.catalog_new,
                    grant_name="podgrant", campaign=self.campaign, keys=self.keys,
                    expected_node_sha256=self.isolation.search.node,
                    **self._score_kwargs(compact, replay_terminal, tmp))
            self.assertEqual(list(Path(tmp).glob("*.values")), [])
        self.db.execute(
            "UPDATE optimizer_api_runs SET run=? WHERE grant_name='podgrant'",
            (self.run,))
        self.db.commit()

        # Search closed via optimizer_evaluation_finals after the build:
        # reverification refuses and cleans the spools.
        with self._search_tx() as (db, _scope):
            db.execute(
                "INSERT INTO optimizer_attempts(id,run,ordinal,repeat_key) VALUES(?,?,0,?)",
                ("a" * 32, self.run, sha256(b"attempt").hexdigest()))
            db.execute(
                """INSERT INTO optimizer_evaluation_finals(split,run,attempt,digest,body)
                   VALUES(?,?,?,?,?)""",
                (self.split, self.run, "a" * 32, digest("final"), "{}"))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PodScoringCatalogError):
                score_with_reverification(
                    iter(compact), projection, catalog=self.catalog_new,
                    grant_name="podgrant", campaign=self.campaign, keys=self.keys,
                    expected_node_sha256=self.isolation.search.node,
                    **self._score_kwargs(compact, replay_terminal, tmp))
            self.assertEqual(list(Path(tmp).glob("*.values")), [])

    def test_spool_delete_failure_is_loud_and_generic(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocked = Path(tmp) / "A.values"
            blocked.mkdir()
            (blocked / "inner").write_bytes(b"x")
            fake = {"history_values": {"A": SimpleNamespace(path=str(blocked))}}
            with self.assertRaises(PodScoringCatalogError) as failure:
                catalog_mod._discard_result_spools(fake)
            self.assertEqual(str(failure.exception),
                             "Trusted pod scoring projection unavailable")
            self.assertNotIn(tmp, str(failure.exception))
            removable = Path(tmp) / "B.values"
            removable.write_bytes(b"y")
            catalog_mod._discard_result_spools(
                {"history_values": {"B": SimpleNamespace(path=str(removable))}})
            self.assertFalse(removable.exists())


if __name__ == "__main__":
    unittest.main()

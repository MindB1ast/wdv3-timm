"""Real-seal scoring -> disclosure history integration (synthetic only).

Inherits the sealed-campaign fixture from test_pod_scoring_catalog
(synthetic temporary Manager DB, real seal), then drives the unified
score_and_disclose path against a real journal + registry. No
network, no real data, no models; nothing handed to an agent.
"""
import copy
import json
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from Scripts.optimizer_parity import frame_signature
from audit.test_optimizer_store import profile as store_profile
from audit.test_pod_scoring_catalog import (PERSON_PIN, TARGET_A, TARGET_C, VOCAB_CSV,
                                            VOCAB_PIN, PodScoringCatalog, strict_profile)


def pin(text):
    return sha256(text.encode()).hexdigest()


CALLS5 = {"wd_load", "wd_inference", "yolo_load", "yolo_inference", "sam_inference"}
from manager.catalog import Catalog
from manager.optimizer_contract import profile_digest, validate_profile
from manager.pod_scoring import ReuseReceipt
from manager.pod_scoring_catalog import ApprovedTarget
from wdv3_server.contract import digest as contract_digest
from wdv3_server.replay_projection import ProjectedStream
from manager.pod_disclosure_registry import PodDisclosureRegistry, RegistryError
from manager.pod_disclosures import PodDisclosureJournal
from manager.pod_metrics import digest as scoring_digest, project_split_frames
from manager import pod_scoring_history as history_mod
from manager.pod_scoring_catalog import PodScoringCatalogError
from manager.pod_disclosure_registry import RegistryError
from manager.pod_scoring_history import (PodScoringHistoryError,
                                         PodScoringHistoryUncertainError,
                                         _calculation_receipt, _discard_result_spools,
                                         _make_authorize_db,
                                         _require_receipt, score_and_disclose)


class PodScoringHistory(PodScoringCatalog):
    # Inherited catalog tests are not re-run under this module.
    def test_sealed_projection_scores_compact_stream(self):
        raise unittest.SkipTest("fixture only")

    def test_substitutions_and_premature_close_refused(self):
        raise unittest.SkipTest("fixture only")

    def test_final_authorization_fresh_config_run_and_closure(self):
        raise unittest.SkipTest("fixture only")

    def test_spool_delete_failure_is_loud_and_generic(self):
        raise unittest.SkipTest("fixture only")

    FILTER_PIN = sha256(b"filter-v1").hexdigest()

    def make_world(self, approved=True):
        self.setup_campaign()
        if approved:
            source_e = strict_profile(0.4)
            plan_e = replace(self.plan,
                             profiles_sha256=contract_digest([source_e]))
            projection = self.build(
                source_plan=plan_e, source_profiles=(source_e,),
                approved_targets=(ApprovedTarget("A", strict_profile(0.35)),
                                  ApprovedTarget("C", strict_profile(0.5))),
                expected_filter_version=self.FILTER_PIN)
        else:
            projection = self.build()
        cohort = project_split_frames(
            projection.split_frames, manifest=projection.manifest,
            manifest_sha256=projection.manifest_sha256,
            vocabulary_sha256=projection.vocabulary_sha256,
            search_snapshot_sha256=projection.search_snapshot_sha256,
            group_assignments_sha256=projection.group_assignments_sha256)
        registry = PodDisclosureRegistry(self.catalog_new)
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        journal_root = tmp / "journalroot"
        info = PodDisclosureJournal.initialize(
            journal_root, split=projection.split_id,
            population=projection.manifest_sha256, frames=cohort,
            registry=registry, expected_registry_head=registry.head())
        return SimpleNamespace(projection=projection, registry=registry,
                               journal_root=journal_root, info=info, tmp=tmp,
                               approved=approved)

    def strict_full_rows(self, projection):
        wd = "a" * 64
        profiles = [strict_profile(0.35), strict_profile(0.5)]
        full = []
        for index, entry in enumerate(projection.source_entries):
            for target, tags in ((0, ["x"]), (1, [])):
                result = dict(
                    pixel_identity=pin("pixels"),
                    model={"identity": {"files": {"weights": wd,
                                                  "selected_tags.csv": VOCAB_PIN}}},
                    full_image={"general": {"x": 0.5}, "character": {}, "ratings": {}},
                    merged_tags=dict(general={tag: 0.5 for tag in tags},
                                     character={}, ratings={}),
                    detectors={},
                    geometry={"sam": [], "yolo": [
                        {"name": "person",
                         "model_identity": {"files": {"weights": PERSON_PIN}}}]},
                    settings={"sources": [], "options": {}}, decisions=[])
                full.append(dict(
                    index=index, ref=entry.ref, target=target, profile="base",
                    profile_digest=profile_digest(validate_profile(profiles[target])),
                    caption="x", parity=frame_signature(result), result=result,
                    weights_sha256={"wd": wd, "detectors": {"person": PERSON_PIN}},
                    filter_version=self.FILTER_PIN, model_calls=0))
        return full

    def strict_stream(self, projection, full=None):
        return ProjectedStream(
            self.strict_full_rows(projection) if full is None else full,
            plan_sha256=projection.source_plan.sha256,
            expected_replay_facts=projection.expected_replay_facts,
            expected_refs=projection.expected_refs)

    def call(self, world, rows=None, spool_dir=None, **overrides):
        if world.approved:
            if rows is None:
                rows = self.strict_stream(world.projection)
        compact, replay_terminal = self.compact_stream(world.projection)
        kwargs = dict(catalog=self.catalog_new, grant_name="podgrant",
                      journal_root=world.journal_root, registry=world.registry,
                      expected_head_sha256=world.info["head"],
                      campaign=self.campaign, keys=self.keys,
                      expected_node_sha256=self.isolation.search.node)
        if "expected_registry_head" not in overrides:
            kwargs["expected_registry_head"] = world.registry.head()
        scored = self._score_kwargs(compact, replay_terminal, spool_dir)
        scored.pop("replay_terminal", None)
        scored.pop("targets", None)  # strict path takes both from projection
        if world.approved:
            scored["terminal"] = dict(
                scored["terminal"],
                end=world.projection.source_plan.sha256)
        kwargs.update(scored)
        kwargs.update(overrides)
        return score_and_disclose(iter(compact) if rows is None else rows,
                                  world.projection, **kwargs)

    def journal_head(self, world):
        return PodDisclosureJournal.open(
            world.journal_root, split=world.projection.split_id,
            population=world.projection.manifest_sha256).head_state()

    def test_publishes_once_then_previously_released(self):
        world = self.make_world(approved=True)
        self.assertEqual(world.projection.grant_name, "podgrant")
        with tempfile.TemporaryDirectory() as spool_tmp:
            out = self.call(world, spool_dir=spool_tmp)
            self.assertEqual(list(Path(spool_tmp).glob("*.values")), [])
        self.assertEqual(out["allowed"], ["A", "C"])
        self.assertFalse(out["suppressed"])
        self.assertEqual(out["batch_index"], 0)
        self.assertEqual(out["head_before"], world.info["head"])
        self.assertNotEqual(out["head_after"], world.info["head"])
        self.assertEqual(set(out["registry_receipt"]), {"seq", "head_sha256"})
        self.assertEqual(out["registry_receipt"], world.registry.head())
        self.assertFalse(out["spool_cleanup_failed"])
        receipt = out["calculation_receipt"]
        self.assertEqual(receipt["projection_sha256"],
                         world.projection.projection_sha256)
        self.assertEqual(receipt["source_plan_sha256"],
                         world.projection.source_plan.sha256)
        self.assertEqual([t["code"] for t in receipt["targets"]], ["A", "C"])
        self.assertEqual(receipt["profiles"]["A"]["profile_name"], "base")
        text = json.dumps(out)
        for forbidden in ("selected", "macro", "micro", "recall"):
            self.assertNotIn(forbidden, text)
        journal = PodDisclosureJournal.open(
            world.journal_root, split=world.projection.split_id,
            population=world.projection.manifest_sha256)
        self.assertEqual(
            len(list((journal.directory / "profiles").glob("*.jsonl"))), 2)
        # Second issuance with updated external heads: previously released.
        with tempfile.TemporaryDirectory() as spool_tmp:
            again = self.call(world, spool_dir=spool_tmp,
                              expected_head_sha256=out["head_after"],
                              expected_registry_head=world.registry.head())
        self.assertTrue(again["suppressed"])
        self.assertEqual(again["allowed"], [])
        self.assertEqual(again["previously_released"], ["A", "C"])
        self.assertEqual(again["head_after"], out["head_after"])

    def _strict_result(self, world, spool_tmp, stream=None):
        from manager.pod_scoring_catalog import score_with_reverification
        stream = self.strict_stream(world.projection) if stream is None else stream

        def headers(cost):
            return dict(cost_us=cost, complete=True, mode="reuse_only",
                        model_calls=dict.fromkeys(CALLS5, 0))

        return score_with_reverification(
            stream, world.projection, catalog=self.catalog_new,
            grant_name="podgrant", campaign=self.campaign, keys=self.keys,
            expected_node_sha256=self.isolation.search.node,
            references=lambda frame_id: [self.label_texts[frame_id]],
            general_vocabulary=VOCAB_CSV,
            terminal={"end": world.projection.source_plan.sha256, "counters": [
                dict(wd_load=1, wd_inference=3, yolo_load=1,
                     yolo_inference=2, sam_inference=0)]},
            replay_terminal=stream, targets=world.projection.approved_targets,
            reuse_receipt=ReuseReceipt(True, "reuse_only",
                                       dict.fromkeys(CALLS5, 0)),
            profile_headers={"A": headers(100), "C": headers(150)},
            spool_dir=spool_tmp)

    def test_forged_result_rejected_by_calculation_receipt(self):
        world = self.make_world(approved=True)
        with tempfile.TemporaryDirectory() as spool_tmp:
            result = self._strict_result(world, spool_tmp)
            _calculation_receipt(result, world.projection)  # positive control
            # Self-consistent forgery: values digest replaced, scoring hash
            # recomputed -- still refused against the spool lines.
            forged = copy.deepcopy(result)
            forged["history"]["profiles"]["A"]["values_sha256"] = sha256(b"bogus").hexdigest()
            core = {k: v for k, v in forged.items()
                    if k not in ("history_values", "scoring_sha256")}
            forged["scoring_sha256"] = scoring_digest(core)
            with self.assertRaises(PodScoringHistoryError):
                _calculation_receipt(forged, world.projection)
            # Spool tamper also breaks the receipt recomputation.
            spool = Path(result["history_values"]["A"].path)
            data = bytearray(spool.read_bytes())
            data[0] = ord("0") if data[0] != ord("0") else ord("1")
            spool.write_bytes(bytes(data))
            from manager.pod_scoring import PodScoringError
            with self.assertRaises(PodScoringError):
                _calculation_receipt(result, world.projection)
        self.assertEqual(self.journal_head(world)["local_head"],
                         world.info["head"])

    def test_strict_facts_required_before_any_row_is_read(self):
        world = self.make_world(approved=False)
        consumed = []

        def counting():
            for row in self.compact_stream(world.projection)[0]:
                consumed.append(row["index"])
                yield row

        with tempfile.TemporaryDirectory() as spool_tmp:
            with self.assertRaises(PodScoringHistoryError):
                self.call(world, rows=counting(), spool_dir=spool_tmp)
        self.assertEqual(consumed, [])  # refused before the stream moved

    def test_substituted_replay_receipt_rejected(self):
        world = self.make_world(approved=True)
        with tempfile.TemporaryDirectory() as spool_tmp:
            result = self._strict_result(world, spool_tmp)
            _calculation_receipt(result, world.projection)  # positive control
            # Missing receipt (single change + dependent scoring digest).
            missing = copy.deepcopy(result)
            del missing["replay_receipt"]
            core = {k: v for k, v in missing.items()
                    if k not in ("history_values", "scoring_sha256")}
            missing["scoring_sha256"] = scoring_digest(core)
            with self.assertRaises(PodScoringHistoryError):
                _calculation_receipt(missing, world.projection)
            # Wrong filter only, receipt+scoring digests recomputed.
            forged = copy.deepcopy(result)
            receipt = dict(forged["replay_receipt"])
            receipt["filter_version"] = sha256(b"wrong-filter").hexdigest()
            receipt["receipt_sha256"] = scoring_digest(
                {k: v for k, v in receipt.items() if k != "receipt_sha256"})
            forged["replay_receipt"] = receipt
            core = {k: v for k, v in forged.items()
                    if k not in ("history_values", "scoring_sha256")}
            forged["scoring_sha256"] = scoring_digest(core)
            with self.assertRaises(PodScoringHistoryError):
                _calculation_receipt(forged, world.projection)
        self.assertEqual(self.journal_head(world)["local_head"],
                         world.info["head"])

    def test_revoked_grant_and_substituted_run_refused(self):
        world = self.make_world()

        def hooked(mutate):
            for pos, row in enumerate(self.strict_full_rows(world.projection)):
                if pos == 0:
                    mutate()
                yield row

        def revoke():
            config = json.loads(self.access_config_text)
            config["grants"] = {"othergrant": config["grants"]["podgrant"]}
            (self.catalog_new.data / "optimizer-access.json").write_text(
                json.dumps(config), encoding="utf-8")

        with tempfile.TemporaryDirectory() as spool_tmp:
            with self.assertRaises(PodScoringCatalogError):
                self.call(world, rows=self.strict_stream(
                    world.projection, full=hooked(revoke)), spool_dir=spool_tmp)
            self.assertEqual(list(Path(spool_tmp).glob("*.values")), [])
        (self.catalog_new.data / "optimizer-access.json").write_text(
            self.access_config_text, encoding="utf-8")

        def swap():
            self.db.execute(
                "UPDATE optimizer_api_runs SET run=? WHERE grant_name='podgrant'",
                (self.run2,))
            self.db.commit()

        with tempfile.TemporaryDirectory() as spool_tmp:
            with self.assertRaises(PodScoringCatalogError):
                self.call(world, rows=self.strict_stream(
                    world.projection, full=hooked(swap)), spool_dir=spool_tmp)
            self.assertEqual(list(Path(spool_tmp).glob("*.values")), [])
        self.db.execute(
            "UPDATE optimizer_api_runs SET run=? WHERE grant_name='podgrant'",
            (self.run,))
        self.db.commit()
        self.assertEqual(self.journal_head(world)["local_head"],
                         world.info["head"])

    def test_authorize_callbacks_and_receipt_shape(self):
        world = self.make_world(approved=False)
        with self._search_tx() as (db, _scope):
            callback_db = _make_authorize_db(world.projection, self.catalog_new,
                                             "podgrant")
            self.assertIs(callback_db(db), True)
        # Revoked in fresh config: the callback form refuses.
        config = json.loads(self.access_config_text)
        config["grants"] = {"othergrant": config["grants"]["podgrant"]}
        try:
            with self._search_tx() as (db, _scope):
                (self.catalog_new.data / "optimizer-access.json").write_text(
                    json.dumps(config), encoding="utf-8")
                with self.assertRaises(Exception):
                    _make_authorize_db(world.projection, self.catalog_new,
                                       "podgrant")(db)
        finally:
            (self.catalog_new.data / "optimizer-access.json").write_text(
                self.access_config_text, encoding="utf-8")

        class StubJournal:
            def head_state(self):
                return {"local_head": sha256(b"head").hexdigest()}

        for decision in (
                {"head_after": sha256(b"h").hexdigest()},                       # missing
                {"registry_receipt": None},                                     # broken
                {"registry_receipt": {"seq": True,
                                      "head_sha256": sha256(b"h").hexdigest()}},  # bool seq
                {"registry_receipt": {"seq": 1, "head_sha256": "nope"}},        # bad pin
                {"registry_receipt": {"seq": 1,
                                      "head_sha256": sha256(b"h").hexdigest(),
                                      "extra": 1}}):                            # extra key
            with self.assertRaises(PodScoringHistoryUncertainError):
                _require_receipt(decision, StubJournal())
        good = {"registry_receipt": {"seq": 3,
                                     "head_sha256": sha256(b"h").hexdigest()}}
        self.assertEqual(_require_receipt(good, StubJournal()),
                         good["registry_receipt"])

    def test_unexpected_failure_keeps_cleanup_flag_and_classification(self):
        world = self.make_world()
        with patch.object(history_mod, "_calculation_receipt",
                          side_effect=RuntimeError("boom-private")):
            with patch.object(history_mod, "_discard_result_spools",
                              return_value=True) as discard:
                with tempfile.TemporaryDirectory() as spool_tmp:
                    with self.assertRaises(PodScoringHistoryError) as failure:
                        self.call(world, spool_dir=spool_tmp)
        self.assertNotIsInstance(failure.exception,
                                 PodScoringHistoryUncertainError)
        self.assertTrue(failure.exception.spool_cleanup_failed)
        self.assertNotIn("boom-private", str(failure.exception))
        discard.assert_called_once()

    def test_history_spool_cleanup_semantics(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocked = Path(tmp) / "A.values"
            blocked.mkdir()
            (blocked / "inner").write_bytes(b"x")
            fake = {"history_values": {"A": SimpleNamespace(path=str(blocked))}}
            self.assertTrue(_discard_result_spools(fake))
            removable = Path(tmp) / "B.values"
            removable.write_bytes(b"y")
            self.assertFalse(_discard_result_spools(
                {"history_values": {"B": SimpleNamespace(path=str(removable))}}))
            self.assertFalse(removable.exists())

    def test_stale_external_heads_foreign_commit_refused(self):
        world = self.make_world()
        genesis_receipt = world.registry.head()
        with tempfile.TemporaryDirectory() as spool_tmp:
            first = self.call(world, spool_dir=spool_tmp)
        head_after_first = self.journal_head(world)["local_head"]
        self.assertEqual(head_after_first, first["head_after"])
        # Replaying with the original (now stale) external heads refuses
        # safely -- not uncertain, journal head untouched by this attempt.
        with tempfile.TemporaryDirectory() as spool_tmp:
            with self.assertRaises(PodScoringHistoryError) as failure:
                self.call(world, spool_dir=spool_tmp)
        self.assertNotIsInstance(failure.exception,
                                 PodScoringHistoryUncertainError)
        self.assertEqual(self.journal_head(world)["local_head"], head_after_first)
        # Stale registry receipt alone (current local head) also refuses
        # safely on the no-op path; the adapter never substitutes fresh.
        with tempfile.TemporaryDirectory() as spool_tmp:
            with self.assertRaises(PodScoringHistoryError) as failure:
                self.call(world, spool_dir=spool_tmp,
                          expected_head_sha256=head_after_first,
                          expected_registry_head=genesis_receipt)
        self.assertNotIsInstance(failure.exception,
                                 PodScoringHistoryUncertainError)
        self.assertEqual(self.journal_head(world)["local_head"], head_after_first)

    def test_uncertain_outcome_after_local_commit(self):
        world = self.make_world()
        genesis_head = world.info["head"]
        genesis_receipt = world.registry.head()

        class FailingCommitRegistry(PodDisclosureRegistry):
            def commit(self, *args, **kwargs):
                raise RegistryError("simulated registry commit failure")

        failing = FailingCommitRegistry(self.catalog_new)
        with tempfile.TemporaryDirectory() as spool_tmp:
            with self.assertRaises(PodScoringHistoryUncertainError) as failure:
                self.call(world, spool_dir=spool_tmp, registry=failing)
        # Local journal append committed; registry reserved (seq advanced
        # by the reservation entry) but never confirmed the commit.
        self.assertEqual(failure.exception.local_head_after,
                         self.journal_head(world)["local_head"])
        self.assertIs(failure.exception.applied, True)
        self.assertIsNone(failure.exception.registry_receipt)
        self.assertEqual(len(failure.exception.reservation_id), 64)
        self.assertNotEqual(failure.exception.local_head_after, genesis_head)
        self.assertEqual(world.registry.head()["seq"], genesis_receipt["seq"] + 1)
        status = world.registry.status(world.info["identity_id"])
        self.assertIsNotNone(status["pending"])

    def test_rollback_with_surviving_pin_refused_safely(self):
        world = self.make_world()
        journal = PodDisclosureJournal.open(
            world.journal_root, split=world.projection.split_id,
            population=world.projection.manifest_sha256)
        journal_db = journal.directory / "journal.db"
        catalog_db = self.catalog_new.file
        import sqlite3
        snap_dir = journal_db.parent / "snapshots"
        snap_dir.mkdir()
        snap_journal = snap_dir / "journal.db"
        snap_catalog = snap_dir / "catalog.sqlite3"

        def backup(source, dest):
            src = source if hasattr(source, "execute") else sqlite3.connect(source)
            dst = dest if hasattr(dest, "execute") else sqlite3.connect(dest)
            try:
                src.backup(dst)
            finally:
                if dst is not dest:
                    dst.close()
                if src is not source:
                    src.close()

        backup(journal_db, snap_journal)
        backup(self.db, snap_catalog)
        with tempfile.TemporaryDirectory() as spool_tmp:
            first = self.call(world, spool_dir=spool_tmp)
        surviving_head = first["head_after"]
        surviving_receipt = world.registry.head()
        # Roll both storages back (sqlite backup restore, WAL-safe) while
        # the operator keeps the post-publish pins.
        self.db.commit()
        backup(snap_catalog, self.db)
        backup(snap_journal, journal_db)
        with tempfile.TemporaryDirectory() as spool_tmp:
            with self.assertRaises(PodScoringHistoryError) as failure:
                self.call(world, spool_dir=spool_tmp,
                          expected_head_sha256=surviving_head,
                          expected_registry_head=surviving_receipt)
        self.assertNotIsInstance(failure.exception,
                                 PodScoringHistoryUncertainError)
        self.assertEqual(self.journal_head(world)["local_head"],
                         world.info["head"])

    def test_evaluation_final_closes_search_before_issue(self):
        world = self.make_world()
        with self._search_tx() as (db, _scope):
            db.execute(
                "INSERT INTO optimizer_attempts(id,run,ordinal,repeat_key) VALUES(?,?,0,?)",
                ("a" * 32, self.run, sha256(b"attempt").hexdigest()))
            db.execute(
                """INSERT INTO optimizer_evaluation_finals(split,run,attempt,digest,body)
                   VALUES(?,?,?,?,?)""",
                (self.split, self.run, "a" * 32,
                 sha256(b"final").hexdigest(), "{}"))
        with tempfile.TemporaryDirectory() as spool_tmp:
            with self.assertRaises(PodScoringCatalogError):
                self.call(world, spool_dir=spool_tmp)
            self.assertEqual(list(Path(spool_tmp).glob("*.values")), [])
        self.assertEqual(self.journal_head(world)["local_head"],
                         world.info["head"])


    def test_mixed_catalog_registry_refused(self):
        world = self.make_world()
        other = PodDisclosureRegistry(Catalog(world.tmp / "othercatalog"))
        with tempfile.TemporaryDirectory() as spool_tmp:
            with self.assertRaises(PodScoringHistoryError) as failure:
                self.call(world, spool_dir=spool_tmp, registry=other)
            self.assertEqual(list(Path(spool_tmp).glob("*.values")), [])
        self.assertNotIsInstance(failure.exception,
                                 PodScoringHistoryUncertainError)
        self.assertEqual(self.journal_head(world)["local_head"],
                         world.info["head"])

    def test_authorize_db_requires_transaction_and_bound_connection(self):
        world = self.make_world()
        callback = _make_authorize_db(world.projection, self.catalog_new,
                                      "podgrant")
        # Outside any transaction: refused.
        raw = sqlite3.connect(self.catalog_new.file)
        try:
            with self.assertRaises(Exception):
                callback(raw)
        finally:
            raw.close()
        # Inside a transaction on the WRONG catalog file: refused.
        other_tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        other = Catalog(other_tmp / "data")
        with other.open(True) as other_db:
            with self.assertRaises(Exception):
                callback(other_db)
        # Inside the bound catalog transaction: admitted, strictly True.
        with self._search_tx() as (db, _scope):
            self.assertIs(callback(db), True)

    def test_unexpected_error_after_commit_is_uncertain_unapplied(self):
        world = self.make_world()
        genesis_head = world.info["head"]
        with patch.object(PodDisclosureJournal, "_commit",
                          side_effect=TypeError("crash-after-append")):
            with tempfile.TemporaryDirectory() as spool_tmp:
                with self.assertRaises(PodScoringHistoryUncertainError) as failure:
                    self.call(world, spool_dir=spool_tmp)
                self.assertEqual(list(Path(spool_tmp).glob("*.values")), [])
        # applied stays unproven (None), never guessed from head movement.
        self.assertIsNone(failure.exception.applied)
        self.assertIsNone(failure.exception.registry_receipt)
        self.assertEqual(failure.exception.local_head_after,
                         self.journal_head(world)["local_head"])
        self.assertNotEqual(failure.exception.local_head_after, genesis_head)

    def test_uncertain_commit_outcome_applied_none_passthrough(self):
        from manager.pod_disclosures import DisclosureUncertain
        world = self.make_world()
        seen = {}

        def uncertain_commit(self_, registry, reservation, planned,
                             authorize_db=None):
            seen["reservation_id"] = reservation["reservation_id"]
            raise DisclosureUncertain(
                reservation_id=reservation["reservation_id"],
                local_head_after=planned["head"], applied=None)

        with patch.object(PodDisclosureJournal, "_commit", uncertain_commit):
            with tempfile.TemporaryDirectory() as spool_tmp:
                with self.assertRaises(PodScoringHistoryUncertainError) as failure:
                    self.call(world, spool_dir=spool_tmp)
                self.assertEqual(list(Path(spool_tmp).glob("*.values")), [])
        self.assertIsNone(failure.exception.applied)
        self.assertIsNone(failure.exception.registry_receipt)
        self.assertEqual(failure.exception.reservation_id,
                         seen["reservation_id"])
        self.assertEqual(failure.exception.local_head_after,
                         self.journal_head(world)["local_head"])

    def test_broken_receipt_after_commit_is_uncertain_applied(self):
        world = self.make_world()

        def broken_commit(self_, registry, reservation, planned, authorize_db=None):
            current = registry.head()
            registry.commit(reservation["reservation_id"],
                            local_head_after=planned["head"],
                            expected_registry_head=current,
                            authorize_db=authorize_db)
            return {"bogus": 1}

        with patch.object(PodDisclosureJournal, "_commit", broken_commit):
            with tempfile.TemporaryDirectory() as spool_tmp:
                with self.assertRaises(PodScoringHistoryUncertainError) as failure:
                    self.call(world, spool_dir=spool_tmp)
                self.assertEqual(list(Path(spool_tmp).glob("*.values")), [])
        self.assertIs(failure.exception.applied, True)
        self.assertIsNone(failure.exception.registry_receipt)
        self.assertEqual(failure.exception.local_head_after,
                         self.journal_head(world)["local_head"])

    def test_cleanup_failure_does_not_hide_uncertain_outcome(self):
        world = self.make_world()

        class FailingCommitRegistry(PodDisclosureRegistry):
            def commit(self, *args, **kwargs):
                raise RegistryError("simulated registry commit failure")

        failing = FailingCommitRegistry(self.catalog_new)
        with patch.object(history_mod, "_discard_result_spools",
                          return_value=True):
            with tempfile.TemporaryDirectory() as spool_tmp:
                with self.assertRaises(PodScoringHistoryUncertainError) as failure:
                    self.call(world, spool_dir=spool_tmp, registry=failing)
        self.assertTrue(failure.exception.spool_cleanup_failed)
        self.assertIs(failure.exception.applied, True)
        self.assertEqual(failure.exception.local_head_after,
                         self.journal_head(world)["local_head"])


if __name__ == "__main__":
    unittest.main()

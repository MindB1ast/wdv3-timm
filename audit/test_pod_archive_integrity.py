"""Archive-admission regressions for review items 1-4. Small and offline.

No network, no raster, model or database code: every archive is built in
memory with the stock v1 lines / v2 Writer from a metadata fixture row,
then admitted through ``manager.pod_archive_check.validate`` and, for v2,
the ``PodRecords`` replay adapter. Damaged variants are produced by
rewriting payloads with valid framing hashes, so only the integrity rules
under review can reject them.

Review items covered:
1. exact type match between the skeleton and scores sections;
2. mandatory derived ``weights_sha256`` per the producer contract;
3. extra ``manual_rule`` decisions must reproduce the stock prefix/suffix
   emission of ``comfy_evidence.merge_tag_sets``;
4. tail counters: exact composition, no ``[{}]``, no false zeros, tied to
   the computed/reused stages, on both v1 and v2.
"""
import base64
import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from Scripts.artifact_store import computation_key
from Scripts.optimizer_parity import frame_signature
from wdv3_server.archive_stream import PodRecords, V2, Writer
from wdv3_server.contract import Plan, PROTOCOL, digest
from wdv3_server.inference import Inference, SCHEMA
from wdv3_server.manifest import LIMITS, Original

from manager.optimizer_contract import digest as content_hash
from manager.optimizer_contract import validate_profile
from manager.optimizer_planner import policy_options
from manager.pod_archive_check import _evidence_hash, dictionary, validate, view_for
from manager.pod_archive_parity import manual_expectations
from manager.pod_client import Denied

LABELS = b"name,category\nbow,0\nhero,4\nsafe,9\n"
JSON = dict(ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def profile():
    return dict(schema_version=1, name="integrity",
                tagger=dict(model="vit", weights_sha256="a" * 64),
                detectors=[dict(name="person", kind="yolo", model_path="person.pt",
                                confidence=.3, classes=[0], enabled=True)],
                full=dict(gen_threshold=.35, char_threshold=.75,
                          remove_tags=[], add_tags=["portrait"], remove_tags_regex=[]))


def spec_fixture(tmp, *, role="tag", count=1, full_options=None, rules=None):
    labels = Path(tmp) / "labels.csv"
    labels.write_bytes(LABELS)
    entries = tuple(Original(f"{i:032x}", content_hash(["image", i]), 4, "png", 2, 1)
                    for i in range(count))
    profiles = (profile(), profile()) if role == "search" else (profile(),)
    if full_options is not None:
        profiles[0]["full"].update(full_options)
    if rules is not None:
        profiles[0]["detectors"][0]["rules"] = rules
    plan = Plan(PROTOCOL, "a" * 32, 1, role, {"tag": "ordinary", "search": "search"}[role],
                "b" * 64 if role == "search" else None,
                tuple(e.commitment for e in entries), (count,),
                digest(profiles), LIMITS, "1" * 64, hashlib.sha256(LABELS).hexdigest())
    return Inference(plan, entries, profiles), labels


def full_row(spec, index, *, reuse=False):
    """One self-consistent row: WD full image, one person region, one stock
    manual prefix tag emitted by merge_tag_sets. ``reuse`` marks every stage
    as taken from an earlier profile of the same frame."""
    entry = spec.entries[index]
    rgb = content_hash(index)
    size = [2, 1]
    pixels = computation_key("pixels", dict(size=size, mode="RGB", pixels=rgb,
                                            decode="exif-rgb-white-alpha-v1"))
    facts = dict(ref=entry.ref, image_sha256=entry.image_sha256, size=entry.size,
                 width=size[0], height=size[1], pixel_sha256=content_hash(["rgba", index]),
                 format="PNG", status="verified")
    wd = dict(files={"weights": "a" * 64, "config.json": "b" * 64,
                     "selected_tags.csv": spec.plan.vocabulary_sha256},
              adapter="wdv3-v1", profile={}, compute={"device": "cuda"})
    wd["weights_sha256"] = content_hash({"weights": wd["files"]["weights"]})
    yolo = dict(files={"weights": "c" * 64}, adapter="legacy-yolo-v1",
                compute={"device": "cuda"})
    yolo["weights_sha256"] = content_hash({"weights": "c" * 64})
    categories = {"general": ["bow"], "character": ["hero"], "ratings": ["safe"]}
    model = dict(identity=wd, categories=categories, labels_count=3,
                 labels_sha256=_evidence_hash(categories))
    values = dict(general=dict(bow=.8), character=dict(hero=.8), ratings=dict(safe=.9))
    region_values = dict(general=dict(bow=.6), character=dict(hero=.5),
                         ratings=dict(safe=.8))
    detector = validate_profile(spec.profiles[0])["detectors"][0]
    view = view_for([0, 0, 2, 1], size, detector["wd_view"], rgb)
    region = dict(region_id=0, class_id=0, confidence=.92, bbox=[0, 0, 2, 1], view=view,
                  **{k: dict(v) for k, v in region_values.items()})
    params = dict(confidence=detector["confidence"], classes=detector["classes"], kind="yolo")
    geometry = dict(name="person", model_identity=yolo, **params)
    source = dict(detector["rules"], name="person", confidence=detector["confidence"],
                  classes=detector["classes"],
                  wd_view=dict(schema_version=1, **detector["wd_view"]))
    pub = dict(run_id="1" * 32, generation=1, publication_id="2" * 32)
    status = "reused" if reuse else "computed"

    def stage(kind, inputs, payload, identity, **extra):
        key = computation_key(kind, dict(inputs=inputs, dependencies=[], model=identity))
        artifact = content_hash(dict(schema_version=1, computation_key=key, stage=kind,
                                     **pub, dependencies=[], blobs={}, payload=payload))
        return dict(stage=kind, computation_key=key, status=status,
                    artifact_id=artifact, inputs=inputs, publication=pub, **extra)

    full = stage("wd_full", dict(pixels=pixels), values, wd)
    crop_pixels = content_hash(["crop", rgb])
    crop = stage("wd_crop", dict(pixels=crop_pixels, crop_policy=view["fingerprint"]),
                 region_values, wd)
    regions = [{k: region[k] for k in ("region_id", "class_id", "confidence", "bbox")}]
    geom = stage("yolo_geometry", dict(pixels=pixels, geometry=params),
                 dict(regions=regions), yolo, source="person")
    crop["parents"] = [{"geometry": geom["computation_key"], "region": 0}]
    stages = [full, geom, crop]

    frame = dict(image_size=size, image_id=_evidence_hash([rgb, size]),
                 pixel_identity=pixels, geometry=dict(yolo=[geometry], sam=[]),
                 detectors={"person": [dict(region)]}, source_settings=[source],
                 full_image=dict(values))
    local = dict(score=.8, status="accepted", reason="threshold_pass")
    full_detail = dict(values, general=dict(values["general"]), raw_scores=values,
                       decisions=dict(general=dict(bow=local),
                                      character=dict(hero=dict(local))))
    region_local = dict(score=.6, status="accepted", reason="threshold_pass")
    region_detail = dict(region, general=dict(region["general"]), character={}, raw_scores=region_values,
                         decisions=dict(general=dict(bow=region_local),
                                        character=dict(hero=dict(
                                            score=.5, status="rejected",
                                            reason="below_threshold"))))
    merged = dict(general=dict(bow=.8, portrait=1.0), character=dict(hero=.8),
                  ratings={}, caption="bow, portrait, hero",
                  provenance={"portrait": dict(source="manual_rule", assigned_score=1.0),
                              "bow": dict(source="full", model_score=.8),
                              "hero": dict(source="full", model_score=.8)})
    decisions = [
        dict(local, tag="bow", category="general", source="full", region_id=None,
             reason="merged"),
        dict(local, tag="hero", category="character", source="full", region_id=None,
             reason="merged"),
        dict(region_local, tag="bow", category="general", source="person", region_id=0,
             reason="lower_score"),
        dict(region_detail["decisions"]["character"]["hero"], tag="hero",
             category="character", source="person", region_id=0),
        dict(tag="portrait", category="general", source="manual_rule", region_id=None,
             score=1.0, status="accepted", reason="manual_rule"),
    ]
    result = dict(frame, model=model, stage="results", full_image=full_detail,
                  detectors={"person": [region_detail]}, merged_tags=merged,
                  decisions=decisions,
                  settings=dict(sources=[source], options=policy_options(spec.profiles[0])))
    return dict(identity=facts, rgb_sha256=rgb, index=index, profile=0, stages=stages,
                caption="bow, portrait, hero", raw=dict(frames=[frame], model=model),
                result=result, parity=frame_signature(result))


def reused_row(spec, index):
    """The second profile of a frame: identical stage keys already seen, so
    every stage is reused and the profile did no inference."""
    row = full_row(spec, index)
    row["profile"] = 1
    for stage in row["stages"]:
        stage["status"] = "reused"
    return row


def computed_counters():
    # One computed wd_full + one computed wd_crop, one computed yolo_geometry.
    return dict(wd_load=1, wd_inference=2, yolo_load=1, yolo_inference=1, sam_inference=0)


def reused_counters():
    return dict(wd_load=0, wd_inference=0, yolo_load=0, yolo_inference=0, sam_inference=0)


def v1_bytes(spec, rows, counters):
    header = dict(schema=SCHEMA, **asdict(spec))
    lines = [json.dumps(header, **JSON)]
    lines += [json.dumps(row, **JSON) for row in rows]
    lines.append(json.dumps(dict(end=spec.plan.sha256, counters=counters), **JSON))
    return b"".join(line.encode() + b"\n" for line in lines)


def v2_bytes(spec, rows, counters):
    stream = io.StringIO()
    writer = Writer(stream)
    writer.section("header", dict(schema=V2, **asdict(spec)))
    for row in rows:
        writer.row(row)
    writer.section("end", dict(end=spec.plan.sha256, counters=counters))
    return stream.getvalue().encode()


def rewrite_v2(data, kind, name, mutate):
    """Rewrite one section payload (selected by kind and payload[0]) keeping
    every framing hash valid."""
    lines = data.splitlines(True)
    target = None
    for position, line in enumerate(lines):
        fields = json.loads(line)
        if fields[1] != kind or (name is not None and _payload(fields)[0] != name):
            continue
        if name is None and kind == "decisions" and not _payload(fields):
            continue  # the empty terminator batch carries no decisions
        target = position
        break
    if target is None:
        raise AssertionError("section not found")
    fields = json.loads(lines[target])
    payload = _payload(fields)
    mutate(payload)
    body = json.dumps(payload, **JSON).encode()
    fields = [fields[0], kind, 0,
              base64.b64encode(hashlib.sha256(body).digest()).decode("ascii"),
              hashlib.sha256(body).hexdigest(),
              base64.b64encode(body).decode("ascii")]
    lines[target] = (json.dumps(fields, **JSON) + "\n").encode()
    return b"".join(lines)


def _payload(fields):
    return json.loads(base64.b64decode(fields[5]))


def damage_v1(data, mutate):
    lines = data.splitlines(True)
    row = json.loads(lines[1])
    mutate(row)
    row["parity"] = frame_signature(row["result"])
    lines[1] = (json.dumps(row, **JSON) + "\n").encode()
    return b"".join(lines)


class Integrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.spec, cls.labels_path = spec_fixture(cls.tmp.name)
        cls.labels = dictionary(cls.labels_path, cls.spec.plan.vocabulary_sha256)
        cls.row = full_row(cls.spec, 0)
        cls.counters = [computed_counters()]
        cls.v1 = v1_bytes(cls.spec, [cls.row], cls.counters)
        cls.v2 = v2_bytes(cls.spec, [cls.row], cls.counters)
        cls.tie_spec, _ = spec_fixture(cls.tmp.name, role="search", count=2)
        cls.tie_rows = []
        for index in range(2):
            cls.tie_rows += [full_row(cls.tie_spec, index), reused_row(cls.tie_spec, index)]
        # Two frames: profile 0 computes wd_full+wd_crop and one geometry
        # per frame; profile 1 reuses every stage and pays nothing.
        cls.tie_counters = [dict(wd_load=1, wd_inference=4, yolo_load=1,
                                 yolo_inference=2, sam_inference=0),
                            reused_counters()]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check_v1(self, data, spec=None):
        spec = spec or self.spec
        return list(validate(io.BytesIO(data), spec, self.labels, lambda _n: None))

    def check_v2(self, data, spec=None):
        spec = spec or self.spec
        scratch = Path(self.tmp.name) / "scratch"
        scratch.mkdir(exist_ok=True)
        return list(validate(io.BytesIO(data), spec, self.labels, lambda _n: None,
                             schema=V2, scratch=scratch))

    def replay_v2(self, data, spec=None):
        spec = spec or self.spec
        path = Path(self.tmp.name) / "replay.jsonl"
        path.write_bytes(data)
        records = PodRecords(path, spec, hashlib.sha256(data).hexdigest(),
                             len(data), lambda _size: None)
        return list(records.records())

    def denied(self, run):
        with self.assertRaises((Denied, ValueError)):
            run()

    def test_clean_archive_is_admitted_v1_v2_and_replay(self):
        self.assertEqual([r["end"] for r in self.check_v1(self.v1)], [1])
        self.assertEqual([r["end"] for r in self.check_v2(self.v2)], [1])
        rows = self.replay_v2(self.v2)
        self.assertEqual(len(rows), 3)  # header, restore-pass row, tail
        self.assertEqual(rows[1]["result"], self.row["result"])

    def test_stage_tie_is_admitted(self):
        data = v1_bytes(self.tie_spec, self.tie_rows, self.tie_counters)
        self.assertEqual([r["end"] for r in self.check_v1(data, self.tie_spec)], [2])
        tie_v2 = v2_bytes(self.tie_spec, self.tie_rows, self.tie_counters)
        self.assertEqual([r["end"] for r in self.check_v2(tie_v2, self.tie_spec)], [2])
        self.assertEqual(len(self.replay_v2(tie_v2, self.tie_spec)), 2 * 2 + 2)

    # --- (1) exact type match between the skeleton and scores sections ---

    def test_scores_bbox_floats_rejected(self):
        def mutate(payload):
            payload[3]["bbox"] = [0.0, 0.0, 2.0, 1.0]
        self.denied(lambda: self.check_v2(rewrite_v2(self.v2, "scores", "person", mutate)))

    def test_scores_bbox_bool_rejected(self):
        def mutate(payload):
            payload[3]["bbox"] = [False, 0, 2, 1]
        self.denied(lambda: self.check_v2(rewrite_v2(self.v2, "scores", "person", mutate)))

    def test_scores_bbox_floats_rejected_in_replay(self):
        def mutate(payload):
            payload[3]["bbox"] = [0.0, 0.0, 2.0, 1.0]
        self.denied(lambda: self.replay_v2(
            rewrite_v2(self.v2, "scores", "person", mutate)))

    def test_skeleton_bbox_floats_rejected(self):
        def mutate(payload):
            payload["raw"]["frames"][0]["detectors"]["person"][0]["bbox"] = [0.0, 0.0, 2.0, 1.0]
        self.denied(lambda: self.check_v2(rewrite_v2(self.v2, "frame", None, mutate)))

    def test_v1_scores_geometry_drift_rejected(self):
        def mutate(row):
            row["result"]["detectors"]["person"][0]["bbox"] = [0.0, 0.0, 2.0, 1.0]
        self.denied(lambda: self.check_v1(damage_v1(self.v1, mutate)))

    def test_v1_skeleton_geometry_drift_rejected(self):
        def mutate(row):
            row["raw"]["frames"][0]["detectors"]["person"][0]["bbox"] = [0.0, 0.0, 2.0, 1.0]
        self.denied(lambda: self.check_v1(damage_v1(self.v1, mutate)))

    # --- (2) mandatory derived weights_sha256 ---

    def weights_variant(self, mutate_identity):
        def mutate(row):
            mutate_identity(row["raw"]["model"]["identity"])
        return damage_v1(self.v1, mutate)

    def test_missing_weights_sha256_rejected(self):
        self.denied(lambda: self.check_v1(self.weights_variant(
            lambda wd: wd.pop("weights_sha256"))))

    def test_wrong_weights_sha256_rejected(self):
        self.denied(lambda: self.check_v1(self.weights_variant(
            lambda wd: wd.update(weights_sha256="0" * 64))))

    def test_weights_sha256_must_be_derived_from_weight_files(self):
        # A hash over every file (including non-weight entries) is not the
        # producer contract: only the "weight"-named entries are hashed.
        self.denied(lambda: self.check_v1(self.weights_variant(
            lambda wd: wd.update(weights_sha256=content_hash(wd["files"])))))

    def test_missing_weights_sha256_rejected_v2(self):
        def mutate(payload):
            payload["raw"]["model"]["identity"].pop("weights_sha256")
        self.denied(lambda: self.check_v2(rewrite_v2(self.v2, "frame", None, mutate)))

    def test_detector_weights_sha256_rejected(self):
        def mutate(row):
            geometry, = row["raw"]["frames"][0]["geometry"]["yolo"]
            geometry["model_identity"]["weights_sha256"] = "0" * 64
        self.denied(lambda: self.check_v1(damage_v1(self.v1, mutate)))

    # --- (3) extra manual_rule decisions ---

    def admit_row(self, row, spec):
        row["parity"] = frame_signature(row["result"])
        self.check_v1(v1_bytes(spec, [row], self.counters), spec)
        self.check_v2(v2_bytes(spec, [row], self.counters), spec)

    def reject_row(self, row, spec=None):
        spec = spec or self.spec
        row["parity"] = frame_signature(row["result"])
        v1 = v1_bytes(spec, [row], self.counters)
        v2 = v2_bytes(spec, [row], self.counters)
        self.denied(lambda: self.check_v1(v1, spec))
        self.denied(lambda: self.check_v2(v2, spec))

    def reject_decisions(self, mutate):
        row = full_row(self.spec, 0)
        mutate(row["result"]["decisions"])
        self.reject_row(row)

    def test_manual_rule_tag_must_be_a_real_prefix_or_suffix_tag(self):
        self.reject_decisions(lambda items: items.append(dict(
            tag="invented", category="general", source="manual_rule", region_id=None,
            score=1.0, status="rejected", reason="manual_rule")))

    def test_manual_rule_category_follows_the_raw_characters(self):
        self.reject_decisions(lambda items: items[-1].update(category="character"))

    def test_manual_rule_reason_follows_the_stock_rules(self):
        self.reject_decisions(
            lambda items: items[-1].update(reason="owned_by_other_sources"))

    def test_manual_rule_score_is_the_assigned_score(self):
        self.reject_decisions(lambda items: items[-1].update(score=.5))

    def test_manual_rule_status_follows_the_merged_tags(self):
        self.reject_decisions(lambda items: items[-1].update(status="rejected"))

    def test_manual_must_follow_all_local_decisions(self):
        self.reject_decisions(lambda items: items.insert(1, items.pop()))

    def test_missing_manual_and_provenance_cannot_invent_a_winner(self):
        row = full_row(self.spec, 0)
        result = row["result"]
        del result["merged_tags"]["provenance"]["portrait"]
        result["decisions"].pop()
        self.reject_row(row)

    def test_manual_cannot_bypass_owner(self):
        spec, _ = spec_fixture(self.tmp.name, rules=dict(only_from_source=["portrait"]))
        row = full_row(spec, 0)
        self.reject_row(row, spec)

        result = row["result"]
        merged = result["merged_tags"]
        del merged["general"]["portrait"]
        del merged["provenance"]["portrait"]
        merged["caption"] = row["caption"] = "bow, hero"
        result["decisions"][-1].update(status="rejected", reason="owned_by_other_sources")
        row["parity"] = frame_signature(result)
        self.check_v1(v1_bytes(spec, [row], self.counters), spec)
        self.check_v2(v2_bytes(spec, [row], self.counters), spec)

    def test_manual_cannot_choose_its_own_assigned_score(self):
        row = full_row(self.spec, 0)
        result = row["result"]
        result["merged_tags"]["provenance"]["portrait"]["assigned_score"] = .5
        result["decisions"][-1]["score"] = .5
        self.reject_row(row)
        result["merged_tags"]["general"]["portrait"] = .5
        self.reject_row(row)

    def row_without_portrait(self, options):
        spec, _ = spec_fixture(self.tmp.name, full_options=options)
        row = full_row(spec, 0)
        result = row["result"]
        merged = result["merged_tags"]
        del merged["general"]["portrait"]
        del merged["provenance"]["portrait"]
        merged["caption"] = row["caption"] = "bow, hero"
        if options.get("remove_tags"):
            result["decisions"][-1].update(status="rejected", reason="global_remove")
        else:
            result["decisions"].pop()
        row["parity"] = frame_signature(result)
        return spec, row

    def test_manual_rule_missing_emission_rejected(self):
        for status in ("accepted", "rejected"):
            with self.subTest(status=status):
                if status == "accepted":
                    spec, row = self.spec, full_row(self.spec, 0)
                else:
                    spec, row = self.row_without_portrait(dict(remove_tags=["portrait"]))
                self.check_v1(v1_bytes(spec, [row], self.counters), spec)
                self.check_v2(v2_bytes(spec, [row], self.counters), spec)

                # Drop the entire manual tail and regenerate both parity and framing.
                result = row["result"]
                self.assertEqual(result["decisions"].pop()["source"], "manual_rule")
                self.reject_row(row, spec)

    def test_no_manual_tail_for_empty_prefix_or_existing_winner(self):
        for tags in ([], ["bow"]):
            with self.subTest(tags=tags):
                spec, row = self.row_without_portrait(dict(add_tags=tags))
                self.admit_row(row, spec)

    def test_invented_full_winner_without_raw_score(self):
        row = full_row(self.spec, 0)
        result = row["result"]
        full = result["full_image"]
        self.assertNotIn("portrait", full["raw_scores"]["general"])
        full["general"]["portrait"] = .5
        local = dict(score=.5, status="accepted", reason="threshold_pass")
        full["decisions"]["general"]["portrait"] = local
        result["decisions"].pop()
        result["decisions"].insert(1, dict(local, tag="portrait", category="general",
                                           source="full", region_id=None, reason="merged"))
        merged = result["merged_tags"]
        merged["general"]["portrait"] = .5
        merged["provenance"]["portrait"] = dict(source="full", model_score=.5)
        self.reject_row(row)

    def test_full_winner_requires_stock_provenance(self):
        spec, row = self.row_without_portrait(dict(add_tags=["bow"]))
        self.admit_row(row, spec)
        provenance = row["result"]["merged_tags"]["provenance"]
        for origin in ({}, dict(source="face:999", model_score=.8),
                       dict(source="full", model_score=.6)):
            with self.subTest(origin=origin):
                provenance["bow"] = origin
                self.reject_row(row, spec)

    def test_full_winner_score_must_come_from_raw(self):
        spec, row = self.row_without_portrait(dict(add_tags=["bow"]))
        result = row["result"]
        result["full_image"]["general"]["bow"] = .9
        result["full_image"]["decisions"]["general"]["bow"]["score"] = .9
        result["decisions"][0]["score"] = .9
        result["merged_tags"]["general"]["bow"] = .9
        result["merged_tags"]["provenance"]["bow"]["model_score"] = .9
        self.reject_row(row, spec)

    def test_regional_addition_requires_exact_region_source(self):
        spec, _ = spec_fixture(self.tmp.name, rules=dict(add_tags_to_region={"portrait": .5}))
        row = full_row(spec, 0)
        result = row["result"]
        region = result["detectors"]["person"][0]
        region["general"]["portrait"] = .5
        origin = dict(source="manual_rule", assigned_score=.5)
        region["provenance"] = {"portrait": origin}
        local = dict(score=.5, status="accepted", reason="manual_rule",
                     model_score=None, assigned_score=.5)
        region["decisions"]["general"]["portrait"] = local
        result["decisions"].pop()
        result["decisions"].insert(3, dict(local, tag="portrait", category="general",
                                           source="person", region_id=0, reason="merged"))
        merged = result["merged_tags"]
        merged["general"]["portrait"] = .5
        merged["provenance"]["portrait"] = dict(origin, region_source="person:0")
        self.admit_row(row, spec)
        for forged in (origin, dict(origin, region_source="face:999"),
                       dict(source="person:0", model_score=.5)):
            with self.subTest(origin=forged):
                merged["provenance"]["portrait"] = forged
                self.reject_row(row, spec)
        merged["provenance"]["portrait"] = dict(origin, region_source="person:0")
        region["provenance"]["portrait"] = {}
        self.reject_row(row, spec)

    def test_false_global_removal_cannot_reenable_manual_prefix(self):
        spec, row = self.row_without_portrait(dict(add_tags=["bow"]))
        result = row["result"]
        for item in result["decisions"]:
            if item["tag"] == "bow":
                item.update(status="rejected", reason="global_remove")
        result["decisions"].append(dict(tag="bow", category="general", source="manual_rule",
                                        region_id=None, score=1.0, status="accepted", reason="manual_rule"))
        merged = result["merged_tags"]
        merged["general"]["bow"] = 1.0
        merged["provenance"]["bow"] = dict(source="manual_rule", assigned_score=1.0)
        self.reject_row(row, spec)

    def test_configured_global_removal_rejects_both_sources_and_manual(self):
        spec, _ = spec_fixture(self.tmp.name, full_options=dict(add_tags=["bow"], remove_tags=["bow"]))
        row = full_row(spec, 0)
        result = row["result"]
        result["decisions"][-1]["tag"] = "bow"
        for item in result["decisions"]:
            if item["tag"] == "bow":
                item.update(status="rejected", reason="global_remove")
        merged = result["merged_tags"]
        merged.update(general={}, caption="hero", provenance={"hero": dict(source="full", model_score=.8)})
        row["caption"] = "hero"
        self.admit_row(row, spec)

    def test_only_globally_accepted_owner_can_supply_the_prefix(self):
        spec, _ = spec_fixture(self.tmp.name, full_options=dict(add_tags=["bow"]),
                               rules=dict(only_from_source=["bow"]))
        row = full_row(spec, 0)
        result = row["result"]
        merged = result["merged_tags"]
        merged.update(general=dict(bow=.6), caption="bow, hero")
        del merged["provenance"]["portrait"]
        merged["provenance"]["bow"] = dict(source="person:0", model_score=.6)
        row["caption"] = merged["caption"]
        decisions = result["decisions"]
        decisions.pop()
        decisions[0].update(status="rejected", reason="owned_by_other_sources")
        decisions[2].update(reason="merged")
        self.admit_row(row, spec)

        # Confirmation is not required, and Full already has the tag.
        decisions[2].update(status="rejected", reason="requires_full_confirmation")
        self.reject_row(row, spec)
        # Nor may a higher Full score override the exclusive region owner.
        decisions[2].update(status="accepted", reason="lower_score")
        decisions[0].update(status="accepted", reason="merged")
        merged["general"]["bow"] = .8
        merged["provenance"]["bow"] = dict(source="full", model_score=.8)
        self.reject_row(row, spec)

    def test_manual_ownership_preserves_prefix_suffix_overlap(self):
        source = dict(name="person", full_image_only_tags=[], full_image_only_tags_regex=[],
                      only_from_source=["hat"], only_from_source_regex=["bo."])
        rules = manual_expectations(dict(prefix_tags="bow, hat, bow", suffix_tags="bow"),
                                    [source], (), dict(general={}, character={}))
        self.assertEqual([item["tag"] for item in rules], ["bow", "hat", "bow"])
        self.assertTrue(all(item["reason"] == "owned_by_other_sources" for item in rules))
        self.assertEqual(rules[0]["matched_rules"], [
            dict(kind="regex", pattern="bo.", action="only_from_source", source="person")])
        self.assertNotIn("matched_rules", rules[1])

    # --- (4) tail counters ---

    def counter_variants(self):
        good = computed_counters()
        return {
            "empty": [{}],
            "missing_keys": [dict(wd_inference=2)],
            "false_zero_wd": [dict(good, wd_inference=0)],
            "overcount_wd": [dict(good, wd_inference=3)],
            "false_zero_yolo": [dict(good, yolo_inference=0)],
            "overcount_yolo": [dict(good, yolo_inference=2)],
            "double_load": [dict(good, wd_load=2)],
            "load_without_inference": [dict(good, wd_load=1, wd_inference=0)],
            "bool_counter": [dict(good, wd_load=True)],
            "float_counter": [dict(good, wd_load=1.0)],
            "negative": [dict(good, wd_inference=-1)],
            "extra_key": [dict(good, extra=1)],
            "sam_inference": [dict(good, sam_inference=1)],
            "wrong_length": [good, dict(good)],
        }

    def test_counter_variants_rejected_v1_and_v2(self):
        for name, counters in self.counter_variants().items():
            with self.subTest(name):
                self.denied(lambda: self.check_v1(v1_bytes(self.spec, [self.row], counters)))
                self.denied(lambda: self.check_v2(v2_bytes(self.spec, [self.row], counters)))

    def test_reused_profile_must_report_no_inference(self):
        for field in ("wd_inference", "yolo_inference"):
            with self.subTest(field=field):
                counters = [self.tie_counters[0], dict(reused_counters(), **{field: 1})]
                data = v1_bytes(self.tie_spec, self.tie_rows, counters)
                self.denied(lambda: self.check_v1(data, self.tie_spec))

    def test_counters_tied_in_replay(self):
        def mutate(payload):
            payload["counters"][0]["wd_inference"] = 0
        self.denied(lambda: self.replay_v2(rewrite_v2(self.v2, "end", None, mutate)))


if __name__ == "__main__":
    unittest.main()

"""Synthetic integration stand for the pod replay chain (tasks 3.3/3.4).

Real chain, physically separated into subprocess phases sharing only
files in a temporary directory:

    producer   inference_adapter (one E spec) -> Writer V2 archive
    manager    pod_archive_check.validate + PodRecords (verified receipt)
    replay     replay() -> ProjectedStream -> score_replay_stream

The producer phase patches ``inference._series`` (the seam existing
tests use) to write synthetic E rows through the real Writer; no model
is ever loaded in any phase, and the manager/replay phases assert that
torch stayed unloaded. Targets are the six synthetic definitions
A/C/E/G-fast/G/H: the real cohort definitions behind
``audit.cohort_search_replay.profiles(base, configs)`` require private
operator configs pinned by ``DEFINITIONS`` and are absent from this
repository, so this stand uses the synthetic set from
``wdv3_server.test_replay`` and says so in its report (see docs).

Seam state: ``wdv3_server.replay.replay`` rows carry 11 keys, while
the legacy ``ProjectedStream.feed`` contract is exactly the 8
documented keys, so a plain feed refuses. The strict production path
(``expected_replay_facts`` on ``ProjectedStream``) verifies every
receipt field -- weights pins per target, filter version, validated
profile pin/name, exact ``model_calls`` int 0 -- before projecting,
and issues ``replay_receipt`` only after EOF. The replay phase asserts
the legacy refusal first, then runs the strict path with facts from
the producer sidecar (never derived from the stream). This stand is a
seam check, not a trusted API.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_NAMES = ("A", "C", "E", "G-fast", "G", "H")
_DIMS = {"small": (10, 10), "medium": (600, 600), "large": (2000, 2000)}
# Synthetic scoring fixture aligned with audit.test_pod_scoring semantics.
_FRAMES = (
    dict(frame_id="frame-0", group="g0", size="small", bow=0.8, label="x y"),
    dict(frame_id="frame-1", group="g0", size="medium", bow=0.4, label="y"),
    dict(frame_id="frame-2", group="g1", size="large", bow=0.6, label="x"),
)
# Scoring-fixture vocabulary (audit.test_pod_metrics VOCAB), used for the
# producer's synthetic scores too so label pins/references/scorer agree.
_VOCAB_BYTES = b"name,category\nx,0\ny,0\nz,0\nsecret_character,4\nsafe_rating,9\n"
_VOCAB_SHA = hashlib.sha256(_VOCAB_BYTES).hexdigest()
_BOXES = {
    "small": ([1, 1, 8, 8], [2, 2, 6, 6]),
    "medium": ([10, 10, 400, 400], [50, 50, 200, 200]),
    "large": ([100, 100, 1200, 1200], [200, 200, 800, 800]),
}
_COUNTER_KEYS = ("wd_load", "wd_inference", "yolo_load", "yolo_inference",
                 "sam_inference")


def _pin(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _entries():
    from wdv3_server.manifest import Original

    entries = []
    for i, spec in enumerate(_FRAMES):
        width, height = _DIMS[spec["size"]]
        entries.append(Original(f"{i:032x}", _pin("img-" + spec["frame_id"]),
                                1234, "png", width, height))
    return tuple(entries)


def _split_rows():
    rows = []
    for i, spec in enumerate(_FRAMES):
        width, height = _DIMS[spec["size"]]
        body = dict(id=spec["frame_id"], image_sha256=_pin("img-" + spec["frame_id"]),
                    label_sha256=_pin(spec["label"]), label_status="unverified",
                    evidence={}, width=width, height=height,
                    group="orig-" + spec["group"],
                    pixel_sha256=_pin("pixel-" + spec["frame_id"]))
        rows.append(dict(ref=f"{i:032x}", frame_id=spec["frame_id"],
                         group_key=spec["group"], part="search",
                         image_sha256=body["image_sha256"],
                         label_sha256=body["label_sha256"], frame_body=body))
    return rows


def _manifest(vocabulary_sha):
    return dict(schema_version=1, source_digest=_pin("source"),
                vocabulary_sha256=vocabulary_sha,
                closed_snapshot=_pin("closed"),
                groups=[["g0", "search"], ["g1", "search"]])


def _search_pin(split_rows, vocabulary_sha):
    from manager.optimizer_contract import snapshot_digest

    bodies = {}
    for row in sorted((r for r in split_rows if r["part"] == "search"),
                      key=lambda r: r["frame_id"]):
        bodies.setdefault(row["frame_body"]["pixel_sha256"],
                          row["frame_body"])
    subset = dict(schema_version=1, vocabulary_sha256=vocabulary_sha,
                  frames=[bodies[k] for k in sorted(bodies, key=lambda k: bodies[k]["id"])])
    return snapshot_digest(subset)


def _load_spec(root):
    from wdv3_server.contract import Plan
    from wdv3_server.inference import Inference
    from wdv3_server.manifest import Original

    raw = json.loads((root / "spec.json").read_text("utf-8"))
    plan = Plan(**dict(raw["plan"], inputs=tuple(raw["plan"]["inputs"]),
                       ends=tuple(raw["plan"]["ends"])))
    entries = tuple(Original(**entry) for entry in raw["entries"])
    profiles = tuple(dict(profile) for profile in raw["profiles"])
    return Inference(plan, entries, profiles)


def _torch_loaded_real():
    module = sys.modules.get("torch")
    return module is not None


# -- producer phase -----------------------------------------------------------

def _phase_producer(root):
    from types import SimpleNamespace

    from unittest.mock import patch

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with patch.dict(sys.modules, {
            "_wdv3_backend.Scripts.region_tagging":
                SimpleNamespace(RegionTagger=None),
            "_wdv3_backend.Scripts.model":
                SimpleNamespace(load_yolo_model=None),
            "torch": None}):
        from copy import deepcopy
        from dataclasses import asdict

        from Scripts.artifact_store import computation_key
        from Scripts.configs import DetectorConfig
        from Scripts.optimizer_parity import frame_signature
        from manager.optimizer_contract import digest as content_hash
        from manager.optimizer_contract import validate_profile
        from manager.optimizer_planner import policy_options
        from manager.pod_metrics import digest as pod_digest
        from wdv3_server import inference as inference_module
        from wdv3_server.archive_stream import V2
        from wdv3_server.contract import PROTOCOL, Plan, digest as contract_digest
        from wdv3_server.inference import Inference, inference_adapter
        from wdv3_server.manifest import LIMITS, Memory, schedule
        from wdv3_server.replay import _filter_version, _ops
        from manager.pod_archive_check import _evidence_hash
        from wdv3_server.test_replay import (
            WD_WEIGHTS, _det_identity, _profile, _sha, _view)

        wd_identity = {"model_id": "vit", "compute": {"device": "cuda"},
                       "files": {"weights": WD_WEIGHTS,
                                 "selected_tags.csv": _VOCAB_SHA}}
        wd_identity["weights_sha256"] = content_hash({"weights": WD_WEIGHTS})
        _categories = {"general": ["x", "y", "z"],
                       "character": ["secret_character"],
                       "ratings": ["safe_rating"]}
        model = {"model_id": "vit", "identity": deepcopy(wd_identity),
                 "categories": _categories, "labels_count": 5,
                 "labels_sha256": _evidence_hash(_categories)}

        def stage(kind, inputs, payload, model, source=None, parents=None, seen=None):
            key = computation_key(kind, dict(inputs=inputs, dependencies=[],
                                             model=model))
            publication = {"run_id": _sha("run-" + key)[:32], "generation": 1,
                           "publication_id": _sha("pub-" + key)[:32]}
            artifact = content_hash(dict(schema_version=1, computation_key=key,
                                         stage=kind, **publication, dependencies=[],
                                         blobs={}, payload=payload))
            row = {"stage": kind, "computation_key": key,
                   "status": "reused" if key in seen else "computed",
                   "artifact_id": artifact, "source": source,
                   "inputs": inputs, "publication": publication}
            seen.add(key)
            if parents is not None:
                row["parents"] = parents
            return row

        entries = _entries()
        split_rows = _split_rows()
        manifest = _manifest(_VOCAB_SHA)
        manifest_sha = pod_digest(manifest)
        raw_e = _profile("E", True, True, .15)
        raw_e["tagger"]["labels_sha256"] = _VOCAB_SHA
        profile = validate_profile(deepcopy(raw_e))
        plan = Plan(PROTOCOL, "a" * 32, 1, "search", "search", manifest_sha,
                    tuple(entry.commitment for entry in entries),
                    schedule(entries), contract_digest((raw_e,)), LIMITS,
                    _pin("versions"), _VOCAB_SHA)
        spec = Inference(plan, entries, (raw_e,))
        targets = [_profile("A", False, False, .15), _profile("C", True, False, .15),
                   _profile("E", True, True, .15), _profile("G-fast", True, False, .45),
                   _profile("G", True, True, .25), _profile("H", True, True, .85)]
        for _target in targets:
            _target["tagger"]["labels_sha256"] = _VOCAB_SHA
        region_scores = {
            "person": {"general": {"x": .3, "z": .9, "y": .2},
                       "character": {"secret_character": .6},
                       "ratings": {"safe_rating": .5}},
            "face": {"general": {"x": .95, "z": .2, "y": .8},
                     "character": {"secret_character": .85},
                     "ratings": {"safe_rating": .4}}}
        ops = _ops()
        e_rows = []
        for index, (entry, frame_spec) in enumerate(zip(entries, _FRAMES)):
            size = [entry.width, entry.height]
            rgb = _pin("pixels-" + frame_spec["frame_id"])
            pixels = computation_key(
                "pixels", dict(size=size, mode="RGB", pixels=rgb,
                               decode="exif-rgb-white-alpha-v1"))
            facts = {"ref": entry.ref, "image_sha256": entry.image_sha256,
                     "size": entry.size, "width": size[0], "height": size[1],
                     "pixel_sha256": _sha(f"encoded-{index}"), "format": "PNG",
                     "status": "verified"}
            full = {"general": {"x": frame_spec["bow"], "z": .01, "y": .5},
                    "character": {"secret_character": .75},
                    "ratings": {"safe_rating": .94}}
            detectors, settings, geometry = {}, [], []
            for detector in profile["detectors"]:
                if not detector["enabled"]:
                    continue
                name = detector["name"]
                box = _BOXES[frame_spec["size"]][0 if name == "person" else 1]
                detectors[name] = [dict(
                    region_id=0, class_id=0, confidence=.92, bbox=box,
                    view=_view(box, size, detector["wd_view"], rgb),
                    **deepcopy(region_scores[name]))]
                settings.append(DetectorConfig(
                    name, "models/" + name + ".pt",
                    confidence=detector["confidence"],
                    classes=list(detector["classes"]),
                    wd_view=dict(schema_version=1, **detector["wd_view"]),
                    **deepcopy(detector["rules"])).to_dict())
                geometry.append({
                    "name": name, "model_path": "models/" + name + ".pt",
                    "confidence": detector["confidence"],
                    "classes": list(detector["classes"]), "device": "auto",
                    "download_missing": True,
                    "model_identity": _det_identity(name)})
            frame = {"image_id": _sha(json.dumps([rgb, size])),
                     "pixel_identity": pixels, "image_size": size,
                     "full_image": deepcopy(full), "detectors": detectors,
                     "source_settings": settings,
                     "geometry": {"yolo": geometry, "sam": [],
                                  "sam_model": None},
                     "image_index": 0}
            raw = {"model": deepcopy(model), "frames": [frame]}
            result = ops.apply_filters(
                ops.Bundle.pack("evidence", deepcopy(raw)),
                policy_options(profile)).data()["frames"][0]
            seen = set()
            stages = [stage("wd_full", {"pixels": pixels}, deepcopy(full),
                            wd_identity, seen=seen)]
            geom_keys = {}
            for detector in profile["detectors"]:
                if not detector["enabled"]:
                    continue
                name = detector["name"]
                row = stage(
                    "yolo_geometry",
                    {"pixels": pixels,
                     "geometry": {"confidence": detector["confidence"],
                                  "classes": list(detector["classes"]),
                                  "kind": "yolo"}},
                    {"regions": [{"region_id": 0, "class_id": 0,
                                  "confidence": .92,
                                  "bbox": detectors[name][0]["bbox"]}]},
                    _det_identity(name), source=name, seen=seen)
                geom_keys[name] = row["computation_key"]
                stages.append(row)
            for detector in profile["detectors"]:
                if not detector["enabled"]:
                    continue
                name = detector["name"]
                stages.append(stage(
                    "wd_crop",
                    {"pixels": _sha(json.dumps([rgb, name, 0])),
                     "crop_policy": detectors[name][0]["view"]["fingerprint"]},
                    deepcopy(region_scores[name]), wd_identity,
                    parents=[{"geometry": geom_keys[name], "region": 0}],
                    seen=seen))
            e_rows.append({
                "index": index, "profile": 0, "identity": facts, "raw": raw,
                "result": result, "stages": stages,
                "parity": frame_signature(result), "rgb_sha256": rgb,
                "caption": ops.formatted_text(result)})

        counter = dict.fromkeys(_COUNTER_KEYS, 0)
        counter.update(wd_load=1, wd_inference=3 * len(entries), yolo_load=2,
                       yolo_inference=2 * len(entries))

        def fake_series(spec_, settings, workspace, available, upload, pins,
                        directory, out, progress, cancelled, event, hooks,
                        resident=None):
            out.section("header", dict(schema=V2, **asdict(spec_)))
            for row in e_rows:
                out.row(row)
                progress(row["index"] + 1)
            out.section("end", dict(end=spec_.plan.sha256, counters=[counter]))

        work = root / "producer-work"
        work.mkdir(parents=True, exist_ok=True)
        execute, accept = inference_adapter(
            spec, settings={}, workspace=Memory(1024, 0),
            available=lambda: Memory(2 << 30, 0),
            upload=lambda ref: __import__("io").BytesIO(b""),
            directory=work, schema=V2)
        with patch.object(inference_module, "_series", fake_series):
            published = execute(spec.plan, lambda i: None, lambda: False)
            published = accept(spec.plan, published)
        archive = work / f"{spec.plan.sha256}.jsonl"
        shutil.copyfile(archive, root / "archive.v2")
        (root / "receipt.json").write_text(
            json.dumps(published, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        (root / "spec.json").write_text(
            json.dumps(asdict(spec), sort_keys=True, indent=1) + "\n", encoding="utf-8")
        (root / "vocabulary.csv").write_bytes(_VOCAB_BYTES)
        (root / "targets.json").write_text(
            json.dumps(targets, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        # Independently expected replay facts for the strict projector
        # path, computed here from the fixture definitions -- never from
        # replay output rows.
        facts_targets = []
        for _target in targets:
            _validated = validate_profile(deepcopy(_target))
            facts_targets.append({
                "profile_sha256": content_hash(_validated),
                "profile_name": _validated["name"],
                "weights": {"wd": WD_WEIGHTS, "detectors": {
                    d["name"]: _det_identity(d["name"])["files"]["weights"]
                    for d in _validated["detectors"] if d["enabled"]}}})
        (root / "expected-facts.json").write_text(json.dumps({
            "filter_version": _filter_version(), "targets": facts_targets},
            sort_keys=True, indent=1) + "\n", encoding="utf-8")
        from manager.pod_metrics import group_assignments_sha256

        (root / "scoring.json").write_text(json.dumps({
            "manifest": manifest,
            "manifest_sha256": manifest_sha,
            "vocabulary_sha256": _VOCAB_SHA,
            "search_snapshot_sha256": _search_pin(split_rows, _VOCAB_SHA),
            "group_assignments_sha256": group_assignments_sha256(split_rows),
            "split_frames": split_rows,
            "references": {
                "frame-0": {"general": ["x", "y"]},
                "frame-1": {"general": ["y"]},
                "frame-2": {"general": ["x"]}},
            "general_vocabulary": _VOCAB_BYTES.decode("utf-8"),
            "terminal_counter": counter,
        }, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        cohort_configs = (
            (REPO_ROOT / "configs" / "candidates.json").exists()
            or bool(list((REPO_ROOT / "audit").glob("**/candidates.json"))))
        (root / "producer.json").write_text(json.dumps({
            "plan_sha256": spec.plan.sha256,
            "archive_sha256": published["sha256"],
            "rows": len(e_rows),
            "profiles_source": "synthetic-fallback",
            "cohort_configs_present": cohort_configs,
            "incompatibilities": [
                "cohort_search_replay.profiles(base, configs) requires "
                "private configs (candidates.json + H-local.json pinned "
                "by DEFINITIONS); absent from this repository, so the "
                "synthetic test_replay definitions are used instead",
                "legacy 8-key ProjectedStream feed refuses replay() "
                "11-key rows (direct feed without expected_replay_facts); "
                "the strict production path verifies all receipt fields "
                "against expected-facts.json and issues replay_receipt "
                "only after EOF",
                "synthetic vocabulary aligned to the scoring fixture "
                "(x/y/z/secret_character/safe_rating) so label pins, "
                "references and scorer agree; test_replay's bow/low/"
                "ribbon vocabulary differs and cannot be mixed in"],
            "torch_loaded_real": _torch_loaded_real(),
        }, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return 0


# -- manager phase ------------------------------------------------------------

def _phase_manager(root):
    from manager.pod_archive_check import dictionary, validate
    from wdv3_server.archive_stream import PodRecords, V2

    root = Path(root)
    spec = _load_spec(root)
    receipt = json.loads((root / "receipt.json").read_text("utf-8"))
    labels = dictionary(root / "vocabulary.csv", spec.plan.vocabulary_sha256)
    charges = {"max": 0}

    def admit(size):
        charges["max"] = max(charges["max"], size)

    scratch = root / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    with (root / "archive.v2").open("rb") as stream:
        ranges = list(validate(stream, spec, labels, admit, schema=V2,
                               scratch=scratch))
    source = PodRecords(root / "archive.v2", spec, receipt["sha256"],
                        receipt["size"], admit)
    rows = 0
    tail = None
    for item in source.records():
        if isinstance(item, dict) and "raw" in item:
            rows += 1
        elif isinstance(item, dict) and "counters" in item:
            tail = item
    (root / "manager.json").write_text(json.dumps({
        "ranges": ranges, "rows_verified": rows,
        "terminal": tail, "memory_charge_max": charges["max"],
        "torch_loaded_real": _torch_loaded_real(),
    }, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return 0


# -- replay phase -------------------------------------------------------------

def _phase_replay(root):
    # The replay/scoring client must not load models: stub torch and the
    # heavy backend modules absent, exactly as wdv3_server.test_replay
    # does, so any accidental model import fails instead of loading.
    from types import SimpleNamespace

    sys.modules["_wdv3_backend.Scripts.region_tagging"] = SimpleNamespace(
        RegionTagger=None)
    sys.modules["_wdv3_backend.Scripts.model"] = SimpleNamespace(
        load_yolo_model=None)
    sys.modules["torch"] = None

    from copy import deepcopy

    from manager.optimizer_contract import digest as content_hash
    from manager.optimizer_contract import validate_profile
    from manager.pod_archive_check import dictionary
    from manager.pod_scoring import ReuseReceipt, TargetBinding, score_replay_stream
    from wdv3_server.archive_stream import PodRecords
    from wdv3_server.replay import replay
    from wdv3_server.replay_projection import (ProjectedStream,
                                                ReplayProjectionError)

    root = Path(root)
    spec = _load_spec(root)
    receipt = json.loads((root / "receipt.json").read_text("utf-8"))
    labels = dictionary(root / "vocabulary.csv", spec.plan.vocabulary_sha256)
    targets = json.loads((root / "targets.json").read_text("utf-8"))
    facts = json.loads((root / "expected-facts.json").read_text("utf-8"))
    scoring = json.loads((root / "scoring.json").read_text("utf-8"))
    manager = json.loads((root / "manager.json").read_text("utf-8"))
    charges = {"max": 0}

    def admit(size):
        charges["max"] = max(charges["max"], size)

    source = PodRecords(root / "archive.v2", spec, receipt["sha256"],
                        receipt["size"], admit)
    emitted = {"rows": 0, "model_calls": 0}
    failure = {}

    def run_replay():
        return replay(source, spec.plan, spec.entries, spec.profiles, labels,
                      targets=targets, receipt=receipt)

    try:
        # Seam check, no bypass: feeding replay rows directly must refuse
        # (11 keys vs the projector's documented 8), with no terminal.
        direct_refused = False
        try:
            list(ProjectedStream(run_replay(), plan_sha256=spec.plan.sha256))
        except ReplayProjectionError:
            direct_refused = True

        def counting(rows):
            for row in rows:
                emitted["rows"] += 1
                emitted["model_calls"] += row["model_calls"]
                yield row

        # Strict production path: rows flow direct from replay() into
        # the projector, which verifies every receipt field against the
        # independently expected facts before projecting anything.
        stream = ProjectedStream(
            counting(run_replay()), plan_sha256=spec.plan.sha256,
            expected_replay_facts=facts,
            expected_refs=tuple(entry.ref for entry in spec.entries))
        zeros = dict.fromkeys(_COUNTER_KEYS, 0)
        spool_dir = root / "spool"
        spool_dir.mkdir(parents=True, exist_ok=True)
        score_kwargs = dict(
            manifest=scoring["manifest"],
            manifest_sha256=scoring["manifest_sha256"],
            vocabulary_sha256=scoring["vocabulary_sha256"],
            search_snapshot_sha256=scoring["search_snapshot_sha256"],
            group_assignments_sha256=scoring["group_assignments_sha256"],
            split_frames=scoring["split_frames"],
            source_plan=spec.plan, source_entries=spec.entries,
            source_profiles=spec.profiles,
            # replay() digests the *validated* target profile
            # (_Resolution.target), so bindings pin that digest, not the
            # raw dict's.
            targets=tuple(
                TargetBinding(code,
                              content_hash(validate_profile(deepcopy(target))),
                              target["name"])
                for code, target in zip(TARGET_NAMES, targets)),
            references=scoring["references"],
            general_vocabulary=scoring["general_vocabulary"].encode(),
            terminal=manager["terminal"],
            replay_terminal=stream,
            reuse_receipt=ReuseReceipt(True, "reuse_only", dict(zeros)),
            profile_headers={
                code: dict(cost_us=100 + i, complete=True, mode="reuse_only",
                           model_calls=dict(zeros))
                for i, code in enumerate(TARGET_NAMES)},
            spool_dir=spool_dir)
        # Mandatory explicit pass-through: the same independently
        # expected facts go to Manager scoring, with no introspection
        # or fallback shape.
        score_kwargs["expected_replay_facts"] = facts
        score_facts_status = "passed"
        report = score_replay_stream(stream, **score_kwargs)
    except BaseException as error:  # stand: record refusal, emit nothing else
        failure = {"rows_emitted": emitted["rows"],
                   "model_calls": emitted["model_calls"],
                   "error_type": type(error).__name__}
        (root / "replay-failure.json").write_text(
            json.dumps(failure, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        return 1
    receipt = stream.replay_receipt  # only available now, after EOF
    (root / "replay.json").write_text(json.dumps({
        "rows_emitted": emitted["rows"],
        "model_calls_total": emitted["model_calls"],
        "direct_projected_stream": "refused" if direct_refused else "accepted",
        "strict_projected_stream": "accepted",
        "score_replay_facts": score_facts_status,
        "primary_terminal_counters": manager["terminal"]["counters"][0],
        "reuse_model_calls": emitted["model_calls"],
        "receipt_sha256": receipt["receipt_sha256"],
        "refs_sha256": receipt["refs_sha256"],
        "replay_receipt_targets": len(receipt["targets"]),
        "filter_version": receipt["filter_version"],
        "targets": sorted(b["code"] for b in report["targets"]["bindings"]),
        "scoring_sha256": report["scoring_sha256"],
        "torch_loaded_real": _torch_loaded_real(),
    }, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return 0


def _run_phase(root, phase):
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(REPO_ROOT) if not existing else str(REPO_ROOT) + os.pathsep + existing)
    return subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), "--phase",
         phase, str(root)],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=300)


class PodReplayProjectionChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            LowRamMonitor().preflight()  # the real 768 MiB reserve, once
        except LowRamRefusal as error:
            raise unittest.SkipTest(
                f"768 MiB reserve unavailable on this machine: {error.reason}"
            ) from None

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def _phase_ok(self, phase):
        completed = _run_phase(self.root, phase)
        self.assertEqual(
            completed.returncode, 0,
            f"{phase} phase failed:\n{completed.stderr[-3000:]}")
        return completed

    def test_full_chain_six_targets_zero_model_calls(self):
        self._phase_ok("producer")
        producer = json.loads((self.root / "producer.json").read_text("utf-8"))
        self.assertEqual(producer["profiles_source"], "synthetic-fallback")
        self.assertFalse(producer["cohort_configs_present"])
        self.assertFalse(producer["torch_loaded_real"])
        self._phase_ok("manager")
        manager = json.loads((self.root / "manager.json").read_text("utf-8"))
        self.assertEqual(manager["rows_verified"], len(_FRAMES))
        self.assertEqual([item["end"] for item in manager["ranges"]],
                         [len(_FRAMES)])
        self.assertFalse(manager["torch_loaded_real"])
        self._phase_ok("replay")
        replayed = json.loads((self.root / "replay.json").read_text("utf-8"))
        self.assertEqual(replayed["rows_emitted"], len(_FRAMES) * len(TARGET_NAMES))
        self.assertEqual(replayed["model_calls_total"], 0)
        self.assertEqual(replayed["direct_projected_stream"], "refused")
        self.assertEqual(replayed["strict_projected_stream"], "accepted")
        self.assertEqual(replayed["score_replay_facts"], "passed")
        # Primary (producer-declared) counters stay distinct from the
        # reuse declaration: 9 synthetic primary WD calls, 0 reuse calls.
        self.assertEqual(replayed["primary_terminal_counters"]["wd_inference"], 9)
        self.assertEqual(replayed["reuse_model_calls"], 0)
        self.assertEqual(len(replayed["receipt_sha256"]), 64)
        self.assertEqual(len(replayed["refs_sha256"]), 64)
        self.assertEqual(replayed["replay_receipt_targets"], len(TARGET_NAMES))
        self.assertEqual(replayed["targets"], sorted(TARGET_NAMES))
        self.assertFalse(replayed["torch_loaded_real"])

    def test_tampered_archive_refused_without_early_result(self):
        self._phase_ok("producer")
        self._phase_ok("manager")
        archive = self.root / "archive.v2"
        body = bytearray(archive.read_bytes())
        body[len(body) // 2] ^= 1
        archive.write_bytes(bytes(body))
        completed = _run_phase(self.root, "replay")
        self.assertEqual(completed.returncode, 1)
        failure = json.loads((self.root / "replay-failure.json").read_text("utf-8"))
        self.assertEqual(failure["rows_emitted"], 0)
        self.assertFalse((self.root / "replay.json").exists())

    def _strict_fixture(self):
        from copy import deepcopy

        from Scripts.optimizer_parity import frame_signature

        def result():
            return dict(
                pixel_identity=_pin("pixels"),
                model={"identity": {"weights": _pin("weights")}},
                full_image={"general": {"x": 0.5}, "character": {},
                            "ratings": {}},
                merged_tags=dict(general={"x": 0.5}, character={},
                                 ratings={}, caption="x"),
                detectors={}, geometry={"sam": [], "yolo": []},
                settings={"sources": [], "options": {}}, decisions=[])

        base_result = result()
        facts = {"filter_version": _pin("fv"), "targets": (
            {"profile_sha256": _pin("t0"), "profile_name": "A",
             "weights": {"wd": _pin("wd"), "detectors": {"person": _pin("y")}}},
            {"profile_sha256": _pin("t1"), "profile_name": "C",
             "weights": {"wd": _pin("wd"), "detectors": {}}})}

        def result_for(target):
            out = deepcopy(base_result)
            weights = facts["targets"][target]["weights"]
            out["model"]["identity"] = {"files": {"weights": weights["wd"]}}
            out["geometry"]["yolo"] = [
                {"name": name,
                 "model_identity": {"files": {"weights": det_pin}}}
                for name, det_pin in weights["detectors"].items()]
            return out

        def row(target=0, index=0, ref="0" * 32, **over):
            known = target if type(target) is int and 0 <= target < len(facts["targets"]) else 0
            res = result_for(known)
            entry = dict(
                index=index, ref=ref, target=target,
                profile=facts["targets"][known]["profile_name"],
                profile_digest=facts["targets"][known]["profile_sha256"],
                caption="x", parity=frame_signature(res), result=res,
                weights_sha256=deepcopy(facts["targets"][known]["weights"]),
                filter_version=facts["filter_version"], model_calls=0)
            entry.update(over)
            return entry

        return facts, row, result_for, _pin("plan"), ("0" * 32,)

    def test_strict_projected_stream_pins_and_receipt(self):
        from Scripts.optimizer_parity import frame_signature
        from wdv3_server.replay_projection import (ProjectedStream,
                                                    ReplayProjectionError)

        facts, row, result_for, plan_sha, EXPECTED_REFS = self._strict_fixture()

        plan_sha = _pin("plan")
        stream = ProjectedStream([row(0), row(1)], plan_sha256=plan_sha,
                                 expected_replay_facts=facts, expected_refs=EXPECTED_REFS)
        with self.assertRaises(ReplayProjectionError):
            _ = stream.replay_receipt  # nothing before EOF
        self.assertEqual(len(list(stream)), 2)
        receipt = stream.replay_receipt
        self.assertEqual(receipt["filter_version"], facts["filter_version"])
        self.assertEqual(len(receipt["targets"]), 2)
        self.assertEqual(receipt["sequence_sha256"],
                         stream.terminal["sequence_sha256"])
        self.assertEqual(receipt["by_target"], {"0": 1, "1": 1})
        self.assertIs(type(receipt["model_calls"]), int)
        self.assertEqual(receipt["model_calls"], 0)
        # Independent canonical digest (not the projector's own helper).
        def canon_digest(value):
            return hashlib.sha256(json.dumps(
                value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                separators=(",", ":")).encode()).hexdigest()

        self.assertEqual(receipt["refs_sha256"], canon_digest(list(EXPECTED_REFS)))
        unsigned = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        self.assertEqual(receipt["receipt_sha256"], canon_digest(unsigned))

        substitutions = [
            dict(model_calls=1), dict(model_calls=True),
            dict(model_calls=False), dict(model_calls=0.0),
            dict(index=False), dict(index=0.0),
            dict(target=False), dict(target=0.0),
            dict(ref="f" * 32),
            dict(filter_version=_pin("other")),
            dict(profile_digest=_pin("x")), dict(profile="Z"),
            dict(weights_sha256={"wd": _pin("bad"),
                                 "detectors": {"person": _pin("y")}}),
            dict(weights_sha256={"wd": _pin("wd"), "detectors": {}}),
            dict(weights_sha256={"wd": _pin("wd"), "detectors": {
                "person": _pin("y"), "face": _pin("y2")}}),
            dict(target=7),
        ]
        # Field negatives refuse on the FIRST next() (bad row first, full
        # matrix after it), so an EOF-completeness refusal can never mask
        # a field error that was not actually checked.
        for over in substitutions:
            with self.subTest(over=sorted(over)):
                bad_first = ProjectedStream(
                    [row(**over), row(0), row(1)], plan_sha256=plan_sha,
                    expected_replay_facts=facts, expected_refs=EXPECTED_REFS)
                with self.assertRaises(ReplayProjectionError):
                    next(bad_first)
        missing = row()
        del missing["filter_version"]
        with self.assertRaises(ReplayProjectionError):
            next(ProjectedStream([missing, row(0), row(1)], plan_sha256=plan_sha,
                                 expected_replay_facts=facts, expected_refs=EXPECTED_REFS))
        legacy8 = {key: row()[key] for key in (
            "index", "ref", "target", "profile", "profile_digest",
            "caption", "parity", "result")}
        with self.assertRaises(ReplayProjectionError):  # no 8-key fallback
            next(ProjectedStream([legacy8, row(0), row(1)], plan_sha256=plan_sha,
                                 expected_replay_facts=facts, expected_refs=EXPECTED_REFS))
        with self.assertRaises(ReplayProjectionError):  # legacy refuses 11
            next(ProjectedStream([row()], plan_sha256=plan_sha))

        # Declared weights must match the actual result identities.
        tampered_wd = result_for(0)
        tampered_wd["model"]["identity"]["files"]["weights"] = _pin("zzz")
        with self.assertRaises(ReplayProjectionError):
            next(ProjectedStream(
                [row(0, result=tampered_wd,
                     parity=frame_signature(tampered_wd)), row(1)],
                plan_sha256=plan_sha, expected_replay_facts=facts,
                expected_refs=EXPECTED_REFS))
        tampered_geo = result_for(0)
        tampered_geo["geometry"]["yolo"] = []
        with self.assertRaises(ReplayProjectionError):
            next(ProjectedStream(
                [row(0, result=tampered_geo,
                     parity=frame_signature(tampered_geo)), row(1)],
                plan_sha256=plan_sha, expected_replay_facts=facts,
                expected_refs=EXPECTED_REFS))
        # Duplicate pair and an extra row past the full sequence refuse.
        with self.assertRaises(ReplayProjectionError):
            list(ProjectedStream([row(0), row(0)], plan_sha256=plan_sha,
                                 expected_replay_facts=facts,
                                 expected_refs=EXPECTED_REFS))
        with self.assertRaises(ReplayProjectionError):
            list(ProjectedStream([row(0), row(1), row(0)],
                                 plan_sha256=plan_sha,
                                 expected_replay_facts=facts,
                                 expected_refs=EXPECTED_REFS))
        # Fail-latch: after a feed error the stream never polls upstream
        # again and neither terminal nor receipt ever appears.
        pulls = []

        def gen():
            pulls.append(1)
            yield row(model_calls=1)
            pulls.append(2)
            yield row(0)

        latched = ProjectedStream(gen(), plan_sha256=plan_sha,
                                  expected_replay_facts=facts,
                                  expected_refs=EXPECTED_REFS)
        with self.assertRaises(ReplayProjectionError):
            next(latched)
        with self.assertRaises(ReplayProjectionError):
            next(latched)
        self.assertEqual(pulls, [1])
        with self.assertRaises(ReplayProjectionError):
            _ = latched.terminal
        with self.assertRaises(ReplayProjectionError):
            _ = latched.replay_receipt

        # EOF after one full frame of two targets is incomplete: no
        # terminal and no receipt, however the stream ended cleanly.
        incomplete = ProjectedStream([row(0)], plan_sha256=plan_sha,
                                     expected_replay_facts=facts,
                                     expected_refs=EXPECTED_REFS)
        with self.assertRaises(ReplayProjectionError):
            list(incomplete)
        with self.assertRaises(ReplayProjectionError):
            _ = incomplete.terminal
        with self.assertRaises(ReplayProjectionError):
            _ = incomplete.replay_receipt

    def test_strict_two_refs_first_frame_eof_refused(self):
        from wdv3_server.replay_projection import (ProjectedStream,
                                                    ReplayProjectionError)

        facts, row, _result_for, plan_sha, _refs = self._strict_fixture()
        refs2 = ("0" * 32, "1" * 32)

        def rows2(*specs):
            return [row(target, index=index, ref=refs2[index])
                    for index, target in specs]

        complete = ProjectedStream(
            rows2((0, 0), (0, 1), (1, 0), (1, 1)), plan_sha256=plan_sha,
            expected_replay_facts=facts, expected_refs=refs2)
        self.assertEqual(len(list(complete)), 4)
        self.assertEqual(complete.replay_receipt["by_target"], {"0": 2, "1": 2})

        # EOF after all targets of the first frame only: no terminal,
        # no receipt -- incomplete is incomplete however cleanly it ended.
        partial = ProjectedStream(rows2((0, 0), (0, 1)), plan_sha256=plan_sha,
                                  expected_replay_facts=facts,
                                  expected_refs=refs2)
        with self.assertRaises(ReplayProjectionError):
            list(partial)
        with self.assertRaises(ReplayProjectionError):
            _ = partial.terminal
        with self.assertRaises(ReplayProjectionError):
            _ = partial.replay_receipt

        # Frame permutation refuses on the first next().
        permuted = ProjectedStream(
            rows2((1, 0), (1, 1), (0, 0), (0, 1)), plan_sha256=plan_sha,
            expected_replay_facts=facts, expected_refs=refs2)
        with self.assertRaises(ReplayProjectionError):
            next(permuted)

        # Duplicate expected refs refuse at construction.
        with self.assertRaises(ReplayProjectionError):
            ProjectedStream([], plan_sha256=plan_sha,
                            expected_replay_facts=facts,
                            expected_refs=("0" * 32, "0" * 32))

    def test_cohort_private_configs_absent_synthetic_fallback(self):
        from audit import cohort_search_replay

        self.assertEqual(cohort_search_replay.NAMES, TARGET_NAMES)
        self.assertFalse((REPO_ROOT / "configs" / "candidates.json").exists())
        self.assertEqual(
            list((REPO_ROOT / "audit").glob("**/candidates.json")), [])
        (self.root / "configs").mkdir()
        with self.assertRaises((OSError, ValueError, KeyError)):
            cohort_search_replay.profiles({}, self.root / "configs")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--phase"]:
        raise SystemExit(
            {"producer": _phase_producer, "manager": _phase_manager,
             "replay": _phase_replay}[sys.argv[2]](sys.argv[3]))
    unittest.main()

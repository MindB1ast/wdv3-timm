"""Archive-to-history chain: real producer -> Manager -> strict projector
-> score_and_disclose into a real temporary Catalog + journal + registry.

Phases are separate processes sharing only files in a temporary
directory, except the final Manager scoring/publication step, which
runs in this (Manager) process exactly like
``audit.test_pod_scoring_history``:

    producer (subprocess): inference_adapter (one E) -> Writer V2
    manager  (subprocess): pod_archive_check.validate + PodRecords
    replay   (subprocess): replay() -> strict ProjectedStream -> compact.jsonl
    manager-score (here):  score_and_disclose(compact + receipts,
                                              sealed projection)
                           -> Catalog + journal + disclosure registry

The Manager side receives only compact rows, receipts (archive,
replay receipt, terminal) and trusted expectations from the sealed
projection; it never imports the producer/replay stack or models.
Synthetic only: no network, GPU, private data or real keys. This is a
seam stand, not a trusted production API.
"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_CODES = ("A", "C", "E", "G-fast", "G", "H")
_TARGET_GENS = {"A": .15, "C": .15, "E": .15, "G-fast": .45, "G": .25, "H": .85}
_COVERAGE = {"A": (False, False), "C": (True, False), "E": (True, True),
             "G-fast": (True, False), "G": (True, True), "H": (True, True)}
_CALLS = ("wd_load", "wd_inference", "yolo_load", "yolo_inference",
          "sam_inference")


def _pin(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _target_profile(code):
    """Actual Full/Person/Face profile aligned to the catalog fixture.

    Deliberately built from the person/face synthetic definition, not
    from ``test_optimizer_store.profile`` (whose bow_yolo/ribbon_sam
    detectors the catalog no longer accepts): WD pin is the test_replay
    WD weights pin, detector pins are its DET_WEIGHTS, and
    labels_sha256 is the catalog vocabulary pin -- all consistent with
    the synthetic archive the producer builds from this profile.
    """
    from audit.test_pod_scoring_catalog import VOCAB_PIN
    from wdv3_server.test_replay import _profile

    person, face = _COVERAGE[code]
    profile = _profile(code, person, face, _TARGET_GENS[code])
    profile["tagger"]["weights_sha256"] = _pin("wd-weights")
    profile["tagger"]["labels_sha256"] = VOCAB_PIN
    return profile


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
    return sys.modules.get("torch") is not None


# -- producer phase (subprocess): real adapter + Writer V2, stub _series ----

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
        from dataclasses import asdict

        from Scripts.artifact_store import computation_key
        from Scripts.configs import DetectorConfig
        from Scripts.optimizer_parity import frame_signature
        from manager.optimizer_contract import digest as content_hash
        from manager.optimizer_contract import validate_profile
        from manager.optimizer_planner import policy_options
        from manager.pod_archive_check import _evidence_hash
        from wdv3_server import inference as inference_module
        from wdv3_server.archive_stream import V2
        from wdv3_server.inference import inference_adapter
        from wdv3_server.manifest import Memory
        from wdv3_server.replay import _ops
        from wdv3_server.test_replay import _det_identity, _sha, _view
        from audit.test_pod_replay_projection_chain import _VOCAB_BYTES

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

        spec = _load_spec(root)
        profile = validate_profile(copy.deepcopy(spec.profiles[0]))
        wd_pin = profile["tagger"]["weights_sha256"]
        wd_identity = {"model_id": "vit", "compute": {"device": "cuda"},
                       "files": {"weights": wd_pin,
                                 "selected_tags.csv": spec.plan.vocabulary_sha256}}
        wd_identity["weights_sha256"] = content_hash({"weights": wd_pin})
        categories = {"general": ["x", "y", "z"],
                      "character": ["secret_character"],
                      "ratings": ["safe_rating"]}
        model = {"model_id": "vit", "identity": copy.deepcopy(wd_identity),
                 "categories": categories, "labels_count": 5,
                 "labels_sha256": _evidence_hash(categories)}
        region_scores = {
            "person": {"general": {"x": .3, "z": .9, "y": .2},
                       "character": {"secret_character": .6},
                       "ratings": {"safe_rating": .5}},
            "face": {"general": {"x": .95, "z": .2, "y": .8},
                     "character": {"secret_character": .85},
                     "ratings": {"safe_rating": .4}}}
        ops = _ops()
        rows = []
        for index, entry in enumerate(spec.entries):
            size = [entry.width, entry.height]
            rgb = _pin("pixels-" + entry.ref)
            pixels = computation_key(
                "pixels", dict(size=size, mode="RGB", pixels=rgb,
                               decode="exif-rgb-white-alpha-v1"))
            facts = {"ref": entry.ref, "image_sha256": entry.image_sha256,
                     "size": entry.size, "width": size[0], "height": size[1],
                     "pixel_sha256": _sha(f"encoded-{index}"), "format": "PNG",
                     "status": "verified"}
            full = {"general": {"x": .8 if index % 2 == 0 else .4,
                                "z": .01, "y": .5},
                    "character": {"secret_character": .75},
                    "ratings": {"safe_rating": .94}}
            detectors, settings, geometry = {}, [], []
            for detector in profile["detectors"]:
                if not detector["enabled"]:
                    continue
                name = detector["name"]
                box = [0, 0, size[0], size[1]] if name == "person" else \
                    [0, 0, max(1, size[0] - 1), size[1]]
                detectors[name] = [dict(
                    region_id=0, class_id=0, confidence=.92, bbox=box,
                    view=_view(box, size, detector["wd_view"], rgb),
                    **copy.deepcopy(region_scores[name]))]
                settings.append(DetectorConfig(
                    name, "models/" + name + ".pt",
                    confidence=detector["confidence"],
                    classes=list(detector["classes"]),
                    wd_view=dict(schema_version=1, **detector["wd_view"]),
                    **copy.deepcopy(detector["rules"])).to_dict())
                geometry.append({
                    "name": name, "model_path": "models/" + name + ".pt",
                    "confidence": detector["confidence"],
                    "classes": list(detector["classes"]), "device": "auto",
                    "download_missing": True,
                    "model_identity": _det_identity(name)})
            frame = {"image_id": _sha(json.dumps([rgb, size])),
                     "pixel_identity": pixels, "image_size": size,
                     "full_image": copy.deepcopy(full), "detectors": detectors,
                     "source_settings": settings,
                     "geometry": {"yolo": geometry, "sam": [],
                                  "sam_model": None},
                     "image_index": 0}
            raw = {"model": copy.deepcopy(model), "frames": [frame]}
            result = ops.apply_filters(
                ops.Bundle.pack("evidence", copy.deepcopy(raw)),
                policy_options(profile)).data()["frames"][0]
            seen = set()
            stages = [stage("wd_full", {"pixels": pixels}, copy.deepcopy(full),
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
                    copy.deepcopy(region_scores[name]), wd_identity,
                    parents=[{"geometry": geom_keys[name], "region": 0}],
                    seen=seen))
            rows.append({
                "index": index, "profile": 0, "identity": facts, "raw": raw,
                "result": result, "stages": stages,
                "parity": frame_signature(result), "rgb_sha256": rgb,
                "caption": ops.formatted_text(result)})

        counter = dict.fromkeys(_CALLS, 0)
        counter.update(wd_load=1, wd_inference=3 * len(rows), yolo_load=2,
                       yolo_inference=2 * len(rows))

        def fake_series(spec_, settings, workspace, available, upload, pins,
                        directory, out, progress, cancelled, event, hooks,
                        resident=None):
            out.section("header", dict(schema=V2, **asdict(spec_)))
            for row in rows:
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
            published = accept(spec.plan, execute(spec.plan, lambda i: None,
                                                  lambda: False))
        shutil.copyfile(work / f"{spec.plan.sha256}.jsonl", root / "archive.v2")
        (root / "receipt.json").write_text(
            json.dumps(published, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        (root / "producer.json").write_text(json.dumps({
            "plan_sha256": spec.plan.sha256, "rows": len(rows),
            "archive_sha256": published["sha256"],
            "torch_loaded_real": _torch_loaded_real(),
        }, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return 0


# -- manager-validate phase (subprocess): validate + PodRecords ---------------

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


# -- replay phase (subprocess): replay -> strict ProjectedStream -> compact --

def _phase_replay(root):
    from types import SimpleNamespace

    sys.modules["_wdv3_backend.Scripts.region_tagging"] = SimpleNamespace(
        RegionTagger=None)
    sys.modules["_wdv3_backend.Scripts.model"] = SimpleNamespace(
        load_yolo_model=None)
    sys.modules["torch"] = None

    from manager.pod_archive_check import dictionary
    from wdv3_server.archive_stream import PodRecords
    from wdv3_server.replay import replay
    from wdv3_server.replay_projection import ProjectedStream

    root = Path(root)
    spec = _load_spec(root)
    receipt = json.loads((root / "receipt.json").read_text("utf-8"))
    labels = dictionary(root / "vocabulary.csv", spec.plan.vocabulary_sha256)
    targets = json.loads((root / "targets.json").read_text("utf-8"))
    facts = json.loads((root / "expected-facts.json").read_text("utf-8"))
    charges = {"max": 0}

    def admit(size):
        charges["max"] = max(charges["max"], size)

    source = PodRecords(root / "archive.v2", spec, receipt["sha256"],
                        receipt["size"], admit)
    emitted = {"rows": 0, "model_calls": 0}

    def counting(rows):
        for row in rows:
            emitted["rows"] += 1
            emitted["model_calls"] += row["model_calls"]
            yield row

    try:
        stream = ProjectedStream(
            counting(replay(source, spec.plan, spec.entries, spec.profiles,
                            labels, targets=targets, receipt=receipt)),
            plan_sha256=spec.plan.sha256, expected_replay_facts=facts,
            expected_refs=tuple(entry.ref for entry in spec.entries))
        compact = list(stream)
        replay_receipt = stream.replay_receipt
    except BaseException as error:
        (root / "replay-failure.json").write_text(json.dumps({
            "rows_emitted": emitted["rows"],
            "error_type": type(error).__name__,
        }, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        return 1
    with (root / "compact.jsonl").open("w", encoding="utf-8", newline="") as out:
        for row in compact:
            out.write(json.dumps(row, sort_keys=True) + "\n")
    (root / "replay_receipt.json").write_text(
        json.dumps(replay_receipt, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    (root / "replay.json").write_text(json.dumps({
        "rows_emitted": emitted["rows"],
        "model_calls_total": emitted["model_calls"],
        "receipt_targets": len(replay_receipt["targets"]),
        "receipt_sha256": replay_receipt["receipt_sha256"],
        "torch_loaded_real": _torch_loaded_real(),
    }, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return 0


def _phase_python(phase):
    # Producer/replay phases need the dev environment (simple-parsing for
    # Scripts.configs); the Manager/catalog parent needs fastapi. Prefer
    # the project .venv for producer/replay when present (local split
    # environments), otherwise the interpreter running this test.
    if phase in ("producer", "replay"):
        candidate = REPO_ROOT / ".venv" / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python")
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def _run_phase(root, phase):
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(REPO_ROOT) if not existing else str(REPO_ROOT) + os.pathsep + existing)
    return subprocess.run(
        [_phase_python(phase), "-B", str(Path(__file__).resolve()), "--phase",
         phase, str(root)],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=600)


class _CompactDeferred:
    """File-backed deferred reader for the Manager scoring phase.

    Carries only compact rows plus the already-verified terminal and
    replay receipt read back from files -- the shape
    ``score_replay_stream`` accepts as its deferred reader. It performs
    no validation of its own; scoring re-verifies the receipt.
    """

    def __init__(self, rows, terminal, receipt):
        self._rows = iter(rows)
        self._terminal = terminal
        self._receipt = receipt

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._rows)

    def expect_terminal(self):
        return copy.deepcopy(self._terminal)

    def expect_replay_receipt(self):
        return copy.deepcopy(self._receipt)


class PodArchiveToHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            LowRamMonitor().preflight()  # the real 768 MiB reserve, once
        except LowRamRefusal as error:
            raise unittest.SkipTest(
                f"768 MiB reserve unavailable on this machine: {error.reason}"
            ) from None

    def setUp(self):
        from audit.test_pod_scoring_catalog import PodScoringCatalog
        from manager.pod_scoring_catalog import ApprovedTarget
        from manager.pod_metrics import project_split_frames
        from manager.pod_disclosure_registry import PodDisclosureRegistry
        from manager.pod_disclosures import PodDisclosureJournal
        from wdv3_server.contract import digest as contract_digest

        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.fixture = PodScoringCatalog(
            methodName="test_sealed_projection_scores_compact_stream")
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setup_campaign(count=150)
        self.catalog_new = self.fixture.catalog_new
        self.campaign = self.fixture.campaign
        self.keys = self.fixture.keys
        self.isolation = self.fixture.isolation
        self.label_texts = self.fixture.label_texts

        from Scripts.inference_plan import file_digest
        from wdv3_server.contract import digest as _contract_digest

        source_e = _target_profile("E")
        self.source_e = source_e
        plan_e = replace(self.fixture.plan,
                         profiles_sha256=_contract_digest([source_e]))
        filter_pin = file_digest(REPO_ROOT / "comfy_evidence.py")
        targets = tuple(
            ApprovedTarget(code, _target_profile(code)) for code in TARGET_CODES)
        self.projection = self.fixture.build(
            source_plan=plan_e, source_profiles=(source_e,),
            approved_targets=targets, expected_filter_version=filter_pin)

        registry = PodDisclosureRegistry(self.catalog_new)
        cohort = project_split_frames(
            self.projection.split_frames, manifest=self.projection.manifest,
            manifest_sha256=self.projection.manifest_sha256,
            vocabulary_sha256=self.projection.vocabulary_sha256,
            search_snapshot_sha256=self.projection.search_snapshot_sha256,
            group_assignments_sha256=self.projection.group_assignments_sha256)
        info = PodDisclosureJournal.initialize(
            self.tmp / "journalroot", split=self.projection.split_id,
            population=self.projection.manifest_sha256, frames=cohort,
            registry=registry, expected_registry_head=registry.head())
        self.registry = registry
        self.journal_root = self.tmp / "journalroot"
        self.journal_info = info

        bundle = self.tmp / "bundle"
        bundle.mkdir()
        self.bundle = bundle
        from dataclasses import asdict

        from wdv3_server.inference import Inference

        spec = Inference(plan_e, self.projection.source_entries, (source_e,))
        (bundle / "spec.json").write_text(
            json.dumps(asdict(spec), sort_keys=True, indent=1) + "\n",
            encoding="utf-8")
        from audit.test_pod_scoring_catalog import VOCAB_CSV

        (bundle / "vocabulary.csv").write_bytes(VOCAB_CSV)
        (bundle / "targets.json").write_text(json.dumps(
            [copy.deepcopy(t.profile) for t in targets],
            sort_keys=True, indent=1) + "\n", encoding="utf-8")
        (bundle / "expected-facts.json").write_text(json.dumps(
            self.projection.expected_replay_facts,
            sort_keys=True, indent=1) + "\n", encoding="utf-8")

    def _phase_ok(self, phase):
        completed = _run_phase(self.bundle, phase)
        self.assertEqual(
            completed.returncode, 0,
            f"{phase} phase failed:\n{completed.stderr[-3000:]}")

    def _journal_head(self):
        from manager.pod_disclosures import PodDisclosureJournal

        return PodDisclosureJournal.open(
            self.journal_root, split=self.projection.split_id,
            population=self.projection.manifest_sha256).head_state()

    def _score(self, compact, replay_receipt, *, expected_head,
               expected_registry_head):
        from manager.pod_scoring import ReuseReceipt
        from manager.pod_scoring_history import score_and_disclose

        manager = json.loads((self.bundle / "manager.json").read_text("utf-8"))
        terminal = {"end": replay_receipt["plan_sha256"],
                    "sequence_sha256": replay_receipt["sequence_sha256"],
                    "rows": replay_receipt["rows"],
                    "by_target": replay_receipt["by_target"]}
        reader = _CompactDeferred(compact, terminal, replay_receipt)
        zeros = dict.fromkeys(_CALLS, 0)
        Path(self.tmp / "spool").mkdir(parents=True, exist_ok=True)
        return score_and_disclose(
            reader, self.projection, catalog=self.catalog_new,
            grant_name="podgrant", campaign=self.campaign, keys=self.keys,
            journal_root=self.journal_root, registry=self.registry,
            expected_head_sha256=expected_head,
            expected_registry_head=expected_registry_head,
            expected_node_sha256=self.isolation.search.node,
            references=lambda frame_id: [self.label_texts[frame_id]],
            general_vocabulary=(
                self.bundle / "vocabulary.csv").read_bytes(),
            terminal=manager["terminal"], reuse_receipt=ReuseReceipt(
                True, "reuse_only", dict(zeros)),
            profile_headers={
                code: dict(cost_us=100 + i, complete=True, mode="reuse_only",
                           model_calls=dict(zeros))
                for i, code in enumerate(TARGET_CODES)},
            spool_dir=str(self.tmp / "spool"))

    def _compact_and_receipt(self):
        compact = [json.loads(line) for line in
                   (self.bundle / "compact.jsonl").read_text("utf-8").splitlines()]
        receipt = json.loads(
            (self.bundle / "replay_receipt.json").read_text("utf-8"))
        receipt["targets"] = tuple(receipt["targets"])
        return compact, receipt

    def test_archive_to_history_publishes_once(self):
        self._phase_ok("producer")
        producer = json.loads((self.bundle / "producer.json").read_text("utf-8"))
        self.assertFalse(producer["torch_loaded_real"])
        self._phase_ok("manager")
        manager = json.loads((self.bundle / "manager.json").read_text("utf-8"))
        entries = len(self.projection.source_entries)
        self.assertEqual(manager["rows_verified"], entries)
        self.assertFalse(manager["torch_loaded_real"])
        self._phase_ok("replay")
        replayed = json.loads((self.bundle / "replay.json").read_text("utf-8"))
        self.assertEqual(replayed["rows_emitted"], entries * len(TARGET_CODES))
        self.assertEqual(replayed["model_calls_total"], 0)
        self.assertEqual(replayed["receipt_targets"], len(TARGET_CODES))
        self.assertFalse(replayed["torch_loaded_real"])

        compact, receipt = self._compact_and_receipt()
        out = self._score(compact, receipt,
                          expected_head=self.journal_info["head"],
                          expected_registry_head=self.registry.head())
        # All six were scored (receipt targets), but the journal's
        # support policy publishes only the supported subset.
        self.assertEqual([t["code"] for t in out["calculation_receipt"]["targets"]],
                         list(TARGET_CODES))
        self.assertEqual(out["allowed"], ["A", "C"])
        self.assertFalse(out["suppressed"])
        self.assertEqual(out["head_before"], self.journal_info["head"])
        self.assertNotEqual(out["head_after"], self.journal_info["head"])
        self.assertEqual(out["registry_receipt"], self.registry.head())
        journal = self._journal_head()
        self.assertEqual(journal["local_head"], out["head_after"])

        # Repeat accepted calculation: no second publication.
        registry_head = self.registry.head()
        again = self._score(compact, receipt,
                            expected_head=out["head_after"],
                            expected_registry_head=registry_head)
        self.assertTrue(again["suppressed"])
        self.assertEqual(again["allowed"], [])
        self.assertEqual(again["previously_released"], out["allowed"])
        self.assertEqual(again["head_after"], out["head_after"])
        self.assertEqual(self.registry.head(), registry_head)
        self.assertEqual(self._journal_head()["local_head"], out["head_after"])
        from manager.pod_disclosures import PodDisclosureJournal

        journal = PodDisclosureJournal.open(
            self.journal_root, split=self.projection.split_id,
            population=self.projection.manifest_sha256)
        profiles_dir = journal.directory / "profiles"
        self.assertEqual(len(list(profiles_dir.glob("*.jsonl"))),
                         len(out["allowed"]))

    def test_damaged_archive_and_truncated_stream_leave_no_trace(self):
        from manager.pod_scoring import PodScoringError
        from manager.pod_scoring_history import PodScoringHistoryError

        self._phase_ok("producer")
        registry_before = self.registry.head()
        journal_before = self._journal_head()
        archive = self.bundle / "archive.v2"
        body = bytearray(archive.read_bytes())
        body[len(body) // 2] ^= 1
        archive.write_bytes(bytes(body))
        completed = _run_phase(self.bundle, "manager")
        self.assertEqual(completed.returncode, 1)
        self.assertFalse((self.bundle / "manager.json").exists())
        self.assertEqual(self.registry.head(), registry_before)
        self.assertEqual(self._journal_head(), journal_before)

        # Restore and run the real chain; then truncate the compact
        # stream handed to Manager scoring.
        body[len(body) // 2] ^= 1
        archive.write_bytes(bytes(body))
        self._phase_ok("manager")
        self._phase_ok("replay")
        compact, receipt = self._compact_and_receipt()
        truncated = compact[: len(compact) // 2]
        with self.assertRaises((PodScoringError, PodScoringHistoryError)):
            self._score(truncated, receipt,
                        expected_head=self.journal_info["head"],
                        expected_registry_head=self.registry.head())
        self.assertEqual(self.registry.head(), registry_before)
        self.assertEqual(self._journal_head(), journal_before)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--phase"]:
        raise SystemExit(
            {"producer": _phase_producer, "manager": _phase_manager,
             "replay": _phase_replay}[sys.argv[2]](sys.argv[3]))
    unittest.main()

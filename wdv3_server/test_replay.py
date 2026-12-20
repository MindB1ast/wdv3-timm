"""Synthetic pod-inference archive replay: no torch, weights or originals.

The fixture archives are built from the published stage/view formulas with
invented score/geometry payloads (the stock filter functions produce the
archived results, exactly as the pod producer does).  The six profiles are
synthetic plumbing stand-ins with invented thresholds -- they are NOT the
pinned cohort A/C/E/G-fast/G/H; those operator definitions live in
``audit.cohort_search_replay`` and are checked operator-side.

Replay must bind the mandatory external archive receipt, verify the pins
independently, reproduce every archived result, replay policy-only
changes with zero model code loaded, and refuse inference-part changes
with an explicit missing-crops plan.  Model imports are forbidden and
accounted: any attempted import of the model stack fails the run.
"""
import builtins
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal
from .archive_stream import LIMIT, V2, PodRecords, Writer
from .contract import Plan, PROTOCOL, digest
from .inference import Inference
from .manifest import FORMATS, LIMITS, MIB, Original, schedule
from . import replay as replay_module
from .replay import MAX_LINE, MissingCrops, ReplayError, _ops, dictionary, replay, verify

LABELS_CSV = b"name,category\nbow,0\nlow,0\nribbon,0\nhero,4\nsafe,9\n"
VOCABULARY = hashlib.sha256(LABELS_CSV).hexdigest()
WD_WEIGHTS = hashlib.sha256(b"wd-weights").hexdigest()
DET_WEIGHTS = {"person": hashlib.sha256(b"person-weights").hexdigest(),
               "face": hashlib.sha256(b"face-weights").hexdigest()}


def _pin_hash(value):
    # manager.optimizer_contract.digest / artifact_store.canonical_bytes
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode()).hexdigest()


WD_IDENTITY = {"model_id": "vit", "compute": {"device": "cuda"},
               "files": {"weights": WD_WEIGHTS,
                         "selected_tags.csv": VOCABULARY},
               "weights_sha256": _pin_hash({"weights": WD_WEIGHTS})}
CATEGORIES = {"general": {"bow", "low", "ribbon"}, "character": {"hero"},
              "ratings": {"safe"}}
MODEL = {"model_id": "vit", "identity": WD_IDENTITY,
         "categories": {k: sorted(v) for k, v in CATEGORIES.items()},
         "labels_count": 5,
         "labels_sha256": hashlib.sha256(json.dumps(
             {k: sorted(v) for k, v in CATEGORIES.items()}, sort_keys=True,
             ensure_ascii=False, default=str).encode()).hexdigest()}

_FORBIDDEN_ROOTS = {"torch", "ultralytics", "timm", "transformers"}
_FORBIDDEN_MODULES = {"_wdv3_backend.Scripts.region_tagging",
                      "_wdv3_backend.Scripts.model"}
# Manager control stack: replay must never reach it from a clean pod.
_FORBIDDEN_PREFIXES = ("manager.pod_archive_check", "manager.pod_client",
                       "manager.pod_transport")


class _ImportGuard:
    """Account and forbid attempts to reach the model (and optionally the
    Manager control) stack."""

    def __init__(self, *, forbid_manager=False):
        self.attempts = []
        self._real = builtins.__import__
        self._forbid_manager = forbid_manager

    def __call__(self, name, globals=None, locals=None, fromlist=(), level=0):
        if name in _FORBIDDEN_MODULES or name.split(".", 1)[0] in _FORBIDDEN_ROOTS:
            self.attempts.append(name)
            raise AssertionError(f"forbidden import attempted: {name}")
        if self._forbid_manager and name.startswith(_FORBIDDEN_PREFIXES):
            self.attempts.append(name)
            raise AssertionError(f"forbidden import attempted: {name}")
        return self._real(name, globals, locals, fromlist, level)


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _encode(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode()


def _view(box, size, settings, rgb):
    # Independent copy of the accepted view formula (checker side).
    from types import SimpleNamespace as NS

    from Scripts.region_window import pixel_box, region_window

    window, bounds, target, pad = region_window(box, size, NS(**settings))
    a, b, c, d = bounds
    view = dict(settings, mode="bbox", padding_px=list(pad), crop_bbox=bounds,
                offset=[-window[0], -window[1]], transform_version=2,
                fingerprint="", window=window, target_size=list(target),
                destination_offset=[a - window[0], b - window[1]],
                fill_px=[a - window[0], b - window[1],
                         window[2] - c, window[3] - d])
    view["fingerprint"] = digest(
        [rgb, dict(image_size=size, bbox=pixel_box(box)), None, view])
    return view


def _profile(name, person, face, gen):
    def detector(det_name, enabled, padding, rules):
        return {"name": det_name, "kind": "yolo",
                "model_path": det_name + ".pt", "confidence": .3,
                "classes": [0], "enabled": enabled,
                "model_sha256": DET_WEIGHTS[det_name],
                "wd_view": {"padding_unit": "px", "padding_value": padding},
                "rules": rules}
    return {"schema_version": 1, "name": name,
            "tagger": {"model": "vit", "weights_sha256": WD_WEIGHTS,
                       "labels_sha256": VOCABULARY},
            "full": {"gen_threshold": gen, "char_threshold": .75},
            "detectors": [
                detector("person", person, 2,
                         {"region_gen_threshold": .15} if person else {}),
                detector("face", face, 1,
                         {"region_gen_threshold": .15, "allowed_tags": []}
                         if face else {})]}


def _det_identity(name):
    weights = DET_WEIGHTS[name]
    return {"model_id": name, "files": {"weights": weights},
            "weights_sha256": _pin_hash({"weights": weights})}


def _boxes(spec, name):
    """Frame spec boxes for one detector: None, one box, or a list."""
    box = spec["boxes"].get(name)
    if box is None:
        return None
    if box and type(box[0]) is list:
        return box
    return [box]


def build(plan, entries, profiles, frames):
    """Build a synthetic archive: (header, rows, tail, expected captions).

    Stage statuses follow the real producer: a fresh per-frame scratch
    store computes the first profile's stages, later profiles of the same
    frame reuse them.  Producer counters are derived from the built stages
    exactly the way the pod calculator counts (series weights shared).
    """
    from manager.optimizer_contract import digest as content_hash
    from manager.optimizer_contract import validate_profile
    from manager.optimizer_planner import policy_options
    from Scripts.artifact_store import computation_key
    from Scripts.configs import DetectorConfig
    from Scripts.optimizer_parity import frame_signature

    ops = _ops()
    region_scores = {
        "person": {"general": {"bow": .3, "low": .9, "ribbon": .2},
                   "character": {"hero": .6}, "ratings": {"safe": .5}},
        "face": {"general": {"bow": .95, "low": .2, "ribbon": .8},
                 "character": {"hero": .85}, "ratings": {"safe": .4}}}
    rows, facts_list, expected = [], [], {}

    for frame_index, (entry, spec) in enumerate(zip(entries, frames)):
        frame_seen = set()
        size, rgb = spec["size"], spec["rgb"]
        pixels = computation_key(
            "pixels", dict(size=size, mode="RGB", pixels=rgb,
                           decode="exif-rgb-white-alpha-v1"))
        facts = {"ref": entry.ref, "image_sha256": entry.image_sha256,
                 "size": entry.size, "width": size[0], "height": size[1],
                 "pixel_sha256": _sha(f"encoded-{frame_index}"),
                 "format": "PNG", "status": "verified"}
        facts_list.append(facts)

        def stage(kind, inputs, payload, model, source=None, parents=None):
            key = computation_key(kind, dict(inputs=inputs, dependencies=[],
                                             model=model))
            pub = {"run_id": _sha("run-" + key)[:32], "generation": 1,
                   "publication_id": _sha("pub-" + key)[:32]}
            artifact = content_hash(dict(schema_version=1, computation_key=key,
                                         stage=kind, **pub, dependencies=[],
                                         blobs={}, payload=payload))
            row = {"stage": kind, "computation_key": key,
                   "status": "reused" if key in frame_seen else "computed",
                   "artifact_id": artifact, "source": source,
                   "inputs": inputs, "publication": pub}
            frame_seen.add(key)
            if parents is not None:
                row["parents"] = parents
            return row

        full = {"general": {"bow": spec["bow"], "low": .01, "ribbon": .5},
                "character": {"hero": .75}, "ratings": {"safe": .94}}
        for j, raw_profile in enumerate(profiles):
            profile = validate_profile(deepcopy(raw_profile))
            enabled = [d for d in profile["detectors"] if d["enabled"]]
            detectors, settings, geometry = {}, [], []
            for d in enabled:
                name = d["name"]
                boxes = _boxes(spec, name)
                views = ([] if boxes is None
                         else [_view(b, size, d["wd_view"], rgb) for b in boxes])
                detectors[name] = [] if boxes is None else [dict(
                    region_id=i, class_id=0, confidence=.92, bbox=b,
                    view=v, **deepcopy(region_scores[name]))
                    for i, (b, v) in enumerate(zip(boxes, views))]
                settings.append(DetectorConfig(
                    name, "models/" + name + ".pt",
                    confidence=d["confidence"], classes=list(d["classes"]),
                    wd_view=dict(schema_version=1, **d["wd_view"]),
                    **deepcopy(d["rules"])).to_dict())
                geometry.append(
                    {"name": name, "model_path": "models/" + name + ".pt",
                     "confidence": d["confidence"],
                     "classes": list(d["classes"]), "device": "auto",
                     "download_missing": True,
                     "model_identity": _det_identity(name)})
            frame = {"image_id": _sha(json.dumps([rgb, size])),
                     "pixel_identity": pixels, "image_size": size,
                     "full_image": deepcopy(full), "detectors": detectors,
                     "source_settings": settings,
                     "geometry": {"yolo": geometry, "sam": [],
                                  "sam_model": None},
                     "image_index": 0}
            raw = {"model": deepcopy(MODEL), "frames": [frame]}
            result = ops.apply_filters(
                ops.Bundle.pack("evidence", deepcopy(raw)),
                policy_options(profile)).data()["frames"][0]
            stages = [stage("wd_full", {"pixels": pixels},
                            deepcopy(full), WD_IDENTITY)]
            geom_keys = {}
            for d in enabled:
                name = d["name"]
                boxes = _boxes(spec, name)
                payload_regions = [] if boxes is None else [
                    {"region_id": i, "class_id": 0, "confidence": .92,
                     "bbox": b} for i, b in enumerate(boxes)]
                row = stage("yolo_geometry",
                            {"pixels": pixels,
                             "geometry": {"confidence": d["confidence"],
                                          "classes": list(d["classes"]),
                                          "kind": "yolo"}},
                            {"regions": payload_regions},
                            _det_identity(name), source=name)
                geom_keys[name] = row["computation_key"]
                stages.append(row)
            # One wd_crop stage per unique window: regions sharing a
            # window share the computed stage and its payload, and the
            # stage carries one parent per consuming region, exactly as
            # the pod producer dedupes completed crops.
            crops = {}
            for d in enabled:
                name = d["name"]
                boxes = _boxes(spec, name)
                if boxes is None:
                    continue
                for i, b in enumerate(boxes):
                    view = _view(b, size, d["wd_view"], rgb)
                    crop_pixels = _sha(json.dumps([rgb, name, b]))
                    key = computation_key(
                        "wd_crop",
                        dict(inputs={"pixels": crop_pixels,
                                     "crop_policy": view["fingerprint"]},
                             dependencies=[], model=WD_IDENTITY))
                    if key in crops:
                        crops[key]["parents"].append(
                            {"geometry": geom_keys[name], "region": i})
                        continue
                    row = stage("wd_crop",
                                {"pixels": crop_pixels,
                                 "crop_policy": view["fingerprint"]},
                                deepcopy(region_scores[name]), WD_IDENTITY,
                                parents=[{"geometry": geom_keys[name],
                                          "region": i}])
                    crops[key] = row
                    stages.append(row)
            caption = ops.formatted_text(result)
            parity = frame_signature(result)
            expected[(frame_index, profile["name"])] = (caption, parity)
            rows.append(
                {"index": frame_index, "profile": j, "identity": facts,
                 "raw": raw, "result": result, "stages": stages,
                 "parity": parity, "rgb_sha256": rgb, "caption": caption})

    # Producer counters per profile, derived from the built stages the way
    # the pod calculator counts: one model image per *computed* WD stage and
    # one call per *computed* YOLO geometry (reused stages hit the frame's
    # scratch store), series WD weights shared after the first calculator,
    # detector weights cached in one shared dict (a load per new path).
    counters, loaded, wd_loaded = [], set(), False
    for j in range(len(profiles)):
        profile_rows = [row for row in rows if row["profile"] == j]
        computed_wd = computed_yolo = 0
        paths = set()
        for row in profile_rows:
            for stage_row in row["stages"]:
                kind = stage_row["stage"]
                if kind in ("wd_full", "wd_crop"):
                    computed_wd += stage_row["status"] == "computed"
                elif kind == "yolo_geometry":
                    computed_yolo += stage_row["status"] == "computed"
            for source in row["raw"]["frames"][0]["source_settings"]:
                paths.add(source["model_path"])
        counters.append({"wd_load": 0 if wd_loaded else 1,
                         "wd_inference": computed_wd,
                         "yolo_load": len(paths - loaded),
                         "yolo_inference": computed_yolo,
                         "sam_inference": 0})
        loaded |= paths
        wd_loaded = True

    header = {"schema": "pod-inference-jsonl-v1", "plan": asdict(plan),
              "entries": [asdict(e) for e in entries],
              "profiles": deepcopy(list(profiles))}
    tail = {"end": plan.sha256, "counters": counters}
    return header, rows, tail, expected


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            LowRamMonitor().preflight()
        except LowRamRefusal as error:
            # No retries: without the 768 MiB reserve the run is skipped.
            raise unittest.SkipTest(
                f"768 MiB reserve unavailable on this machine: {error.reason}"
            ) from None
        cls.guard = _ImportGuard(forbid_manager=True)
        cls.enterClassContext(patch.object(builtins, "__import__", cls.guard))
        # Stub the model stack as defense in depth; the honest accounting
        # is the import guard above, never a claim about a stub.
        cls.enterClassContext(patch.dict(sys.modules, {
            "_wdv3_backend.Scripts.region_tagging":
                SimpleNamespace(RegionTagger=None),
            "_wdv3_backend.Scripts.model":
                SimpleNamespace(load_yolo_model=None),
            "torch": None,
        }))
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.csv_path = cls.root / "selected_tags.csv"
        cls.csv_path.write_bytes(LABELS_CSV)
        cls.labels = dictionary(cls.csv_path, VOCABULARY)
        cls.entries = (
            Original("1" * 32, _sha("file-one"), 1234, "png", 10, 10),
            Original("2" * 32, _sha("file-two"), 2345, "png", 8, 12))
        cls.profiles = (_profile("synthetic-a", False, False, .15),
                        _profile("synthetic-c", True, False, .15),
                        _profile("synthetic-e", True, True, .15),
                        _profile("synthetic-g-fast", True, False, .45),
                        _profile("synthetic-g", True, True, .25),
                        _profile("synthetic-h", True, True, .85))
        cls.plan = Plan(PROTOCOL, "a" * 32, 1, "search", "search", "b" * 64,
                        tuple(e.commitment for e in cls.entries),
                        schedule(cls.entries), digest(list(cls.profiles)),
                        LIMITS, _sha("synthetic-versions"), VOCABULARY)
        cls.frames = (
            {"size": [10, 10], "rgb": _sha("pixels-one"), "bow": .8,
             "boxes": {"person": [1, 1, 8, 8], "face": [2, 2, 6, 6]}},
            {"size": [12, 8], "rgb": _sha("pixels-two"), "bow": .4,
             "boxes": {"person": [1, 1, 11, 7], "face": [3, 1, 9, 5]}})
        cls.header, cls.rows, cls.tail, cls.expected = build(
            cls.plan, cls.entries, cls.profiles, cls.frames)
        cls.archive = cls.bytes_of(cls.header, cls.rows, cls.tail)

    @staticmethod
    def bytes_of(header, rows, tail):
        return b"".join(_encode(x) for x in [header, *rows, tail])

    def receipt(self, data, plan=None):
        return {"schema": "pod-inference-jsonl-v1",
                "archive": (plan or self.plan).sha256,
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data)}

    def mutated(self, mutate):
        header, rows, tail = deepcopy(self.header), deepcopy(self.rows), deepcopy(self.tail)
        mutate(header, rows, tail)
        return self.bytes_of(header, rows, tail)

    def run_verify(self, data, **kwargs):
        return verify(io.BytesIO(data), self.plan, self.entries, self.profiles,
                      self.labels, receipt=self.receipt(data), **kwargs)

    def assert_no_model_imports(self):
        self.assertEqual(self.guard.attempts, [])

    @contextlib.contextmanager
    def pod_mode(self, tree, mounted=True):
        """The substituted linux-cuda-v1 profile, entirely in the sandbox.

        TMPDIR is declared exactly (/state), the scratch root is the
        substitutable STATE_ROOT constant, and the /state mount check is
        provided by the test tree (only the root itself reports as a
        mount; nested directories do not, as same_storage requires).
        Nothing outside the sandbox is read for cleanup decisions.
        """
        def mount_root(self_path):
            return mounted and self_path == tree

        with patch.dict(os.environ, {"TMPDIR": "/state"}), \
                patch.object(replay_module, "STATE_ROOT", tree), \
                patch.object(Path, "is_mount", autospec=True,
                             side_effect=mount_root):
            yield

    def make_state(self, name="state"):
        """A private substituted /state tree with the prepared export."""
        tree = self.root / name
        export = tree / self.plan.sha256 / "export"
        export.mkdir(parents=True, exist_ok=True, mode=0o700)
        (tree / "operator-marker").write_text("operator property")
        (export / "keep.txt").write_text("operator property")
        if os.name == "posix":
            for directory in (tree, export.parent, export):
                os.chmod(directory, 0o700)
        return tree, export

    def export_scratch(self, export):
        """Scratch directories strictly inside this test's own export."""
        return [p for p in export.iterdir()
                if p.name.startswith("wdv3-replay-")]

    def test_replay_never_imports_manager_control(self):
        # A real verify + replay must run without touching the Manager
        # control stack: caption/weights rules come from the clean
        # archive-semantics module, pins from operator records.
        self.run_verify(self.archive)
        results = list(replay(io.BytesIO(self.archive), self.plan,
                              self.entries, self.profiles, self.labels,
                              receipt=self.receipt(self.archive)))
        self.assertEqual(len(results), 12)
        control = ("manager.pod_archive_check", "manager.pod_client",
                   "manager.pod_transport")
        attempted = [a for a in self.guard.attempts
                     if a.startswith(control)]
        self.assertEqual(attempted, [])
        self.assertEqual(self.guard.attempts, [])

    def test_archive_verify_and_replay(self):
        from manager.optimizer_contract import profile_digest

        summary = self.run_verify(self.archive)
        self.assertEqual(summary["schema"], "pod-inference-jsonl-v1")
        self.assertEqual(summary["frames"], 2)
        self.assertEqual(summary["rows"], 12)
        self.assertEqual(summary["model_calls"], 0)
        results = list(replay(io.BytesIO(self.archive), self.plan,
                              self.entries, self.profiles, self.labels,
                              receipt=self.receipt(self.archive)))
        self.assertEqual(len(results), 12)
        for row in results:
            caption, parity = self.expected[(row["index"], row["profile"])]
            self.assertEqual(row["caption"], caption)
            self.assertEqual(row["parity"], parity)
            self.assertEqual(row["model_calls"], 0)
            self.assertTrue(row["filter_version"])
            self.assertEqual(row["weights_sha256"]["wd"], WD_WEIGHTS)
            if "person" in row["weights_sha256"]["detectors"]:
                self.assertEqual(row["weights_sha256"]["detectors"]["person"],
                                 DET_WEIGHTS["person"])
        digests = {r["profile"]: r["profile_digest"] for r in results}
        for profile in self.profiles:
            self.assertEqual(digests[profile["name"]], profile_digest(profile))
        self.assert_no_model_imports()

    def test_policy_only_variant_replays_from_scores(self):
        target = deepcopy(self.profiles[2])  # synthetic-e
        target["full"]["gen_threshold"] = .9
        target["detectors"][0]["rules"]["region_gen_threshold"] = .95
        target["detectors"][1]["rules"]["region_gen_threshold"] = .99
        results = list(replay(io.BytesIO(self.archive), self.plan,
                              self.entries, self.profiles, self.labels,
                              targets=[target],
                              receipt=self.receipt(self.archive)))
        self.assertEqual(len(results), 2)
        self.assertNotEqual(results[0]["caption"], self.expected[(0, "synthetic-e")][0])
        self.assertNotEqual(results[0]["parity"], self.expected[(0, "synthetic-e")][1])
        self.assert_no_model_imports()

    def test_policy_replay_binds_target_source_settings(self):
        target = deepcopy(self.profiles[2])  # synthetic-e
        target["detectors"][0]["rules"]["region_gen_threshold"] = .95
        results = list(replay(io.BytesIO(self.archive), self.plan,
                              self.entries, self.profiles, self.labels,
                              targets=[target],
                              receipt=self.receipt(self.archive)))
        for row in results:
            sources = row["result"]["settings"]["sources"]
            self.assertEqual(row["result"]["source_settings"], sources)
            person = next(s for s in sources if s["name"] == "person")
            self.assertEqual(person["region_gen_threshold"], .95)

    def test_padding_change_refused_with_crop_plan(self):
        target = deepcopy(self.profiles[2])  # synthetic-e
        target["detectors"][1]["wd_view"]["padding_value"] = 6
        with self.assertRaises(MissingCrops) as caught:
            replay(io.BytesIO(self.archive), self.plan, self.entries,
                   self.profiles, self.labels, targets=[target],
                   receipt=self.receipt(self.archive))
        entries = caught.exception.plan["entries"]
        self.assertEqual(caught.exception.plan["schema"],
                         "pod-replay-missing-v1")
        self.assertEqual(caught.exception.plan["model_calls"], 0)
        self.assertEqual(len(entries), 2)
        for item in entries:
            self.assertEqual(item["kind"], "wd_crop")
            self.assertEqual(item["source"], "face")
            self.assertEqual(item["target"], 0)
            self.assertNotIn(item["crop_policy"], item["existing_fingerprints"])
            self.assertEqual(len(item["geometry_key"]), 64)
        self.assert_no_model_imports()

    def test_padding_change_without_detections_replays(self):
        # Face detects nothing in either frame: a padding change owes no
        # crops, so no missing plan at all (never an empty one).
        faceless = [dict(spec, boxes={k: v for k, v in spec["boxes"].items()
                                      if k != "face"})
                    for spec in self.frames]
        header, rows, tail, expected = build(
            self.plan, self.entries, self.profiles, faceless)
        archive = self.bytes_of(header, rows, tail)
        target = deepcopy(self.profiles[2])  # synthetic-e
        target["detectors"][1]["wd_view"]["padding_value"] = 6
        results = list(replay(io.BytesIO(archive), self.plan, self.entries,
                              self.profiles, self.labels, targets=[target],
                              receipt=self.receipt(archive)))
        self.assertEqual(len(results), 2)
        for row in results:
            self.assertEqual(row["result"]["detectors"]["face"], [])
            face = next(s for s in row["result"]["source_settings"]
                        if s["name"] == "face")
            self.assertEqual(face["wd_view"]["padding_value"], 6)
        # A detector with regions only in one frame still owes its crops:
        # the plan lists exactly those frames and is never empty.
        mixed = [self.frames[0],
                 dict(self.frames[1],
                      boxes={k: v for k, v in self.frames[1]["boxes"].items()
                             if k != "face"})]
        header, rows, tail, expected = build(
            self.plan, self.entries, self.profiles, mixed)
        archive = self.bytes_of(header, rows, tail)
        with self.assertRaises(MissingCrops) as caught:
            list(replay(io.BytesIO(archive), self.plan, self.entries,
                        self.profiles, self.labels, targets=[target],
                        receipt=self.receipt(archive)))
        entries = caught.exception.plan["entries"]
        self.assertTrue(entries)
        self.assertEqual({item["index"] for item in entries}, {0})
        self.assertTrue(all(item["kind"] == "wd_crop" for item in entries))
        self.assert_no_model_imports()

    def test_shared_crop_window_single_computed_stage(self):
        # Two face regions share one window: the producer emits ONE
        # computed wd_crop stage with two parents; the status is checked
        # once, both regions bind the same payload, in v1 and through the
        # trusted v2 adapter.
        dup = [dict(self.frames[0], boxes=dict(
                   self.frames[0]["boxes"],
                   face=[[2, 2, 6, 6], [2, 2, 6, 6]])),
               self.frames[1]]
        header, rows, tail, expected = build(
            self.plan, self.entries, self.profiles, dup)
        archive = self.bytes_of(header, rows, tail)
        face_crop = next(s for s in rows[2]["stages"]
                         if s["stage"] == "wd_crop" and len(s["parents"]) == 2)
        self.assertEqual(face_crop["status"], "computed")
        self.assertEqual(self.run_verify(archive)["rows"], 12)
        results = list(replay(io.BytesIO(archive), self.plan, self.entries,
                              self.profiles, self.labels,
                              receipt=self.receipt(archive)))
        self.assertEqual(len(results), 12)
        for result in results:
            caption, parity = expected[(result["index"], result["profile"])]
            self.assertEqual(result["caption"], caption)
            self.assertEqual(result["parity"], parity)
        stream = io.StringIO()
        writer = Writer(stream, limit=LIMIT)
        writer.section("header", dict(header, schema=V2))
        for archive_row in rows:
            writer.row(archive_row)
        writer.section("end", tail)
        data2 = stream.getvalue().encode()
        path = self.root / "archive-shared.bin"
        path.write_bytes(data2)
        source = PodRecords(path, Inference(self.plan, self.entries,
                                            self.profiles),
                            hashlib.sha256(data2).hexdigest(), len(data2),
                            lambda size: None)
        receipt2 = {"schema": V2, "archive": self.plan.sha256,
                    "sha256": hashlib.sha256(data2).hexdigest(),
                    "size": len(data2)}
        self.assertEqual(verify(source, self.plan, self.entries,
                                self.profiles, self.labels,
                                receipt=receipt2)["rows"], 12)
        self.assertEqual(len(list(replay(source, self.plan, self.entries,
                                         self.profiles, self.labels,
                                         receipt=receipt2))), 12)
        self.assert_no_model_imports()

    def test_shared_crop_parent_binding_refused(self):
        # A computed crop stage bound to two DIFFERENT windows: the
        # further parent's fingerprint disagrees with the stage binding.
        header, rows, tail, _expected = build(
            self.plan, self.entries, self.profiles,
            [dict(self.frames[0], boxes=dict(self.frames[0]["boxes"],
                                             face=[[2, 2, 6, 6], [3, 1, 9, 5]])),
             self.frames[1]])
        crops = [s for s in rows[2]["stages"] if s["stage"] == "wd_crop"]
        self.assertEqual(len(crops), 3)   # person + two distinct windows
        crops[1]["parents"].append(dict(crops[2]["parents"][0]))
        rows[2]["stages"].remove(crops[2])
        with self.assertRaises(ReplayError) as caught:
            self.run_verify(self.bytes_of(header, rows, tail))
        self.assertIn("bind", str(caught.exception))
        # The same parent address consumed twice is refused as well.
        header, rows, tail, _e = build(
            self.plan, self.entries, self.profiles,
            [dict(self.frames[0], boxes=dict(self.frames[0]["boxes"],
                                             face=[[2, 2, 6, 6], [2, 2, 6, 6]])),
             self.frames[1]])
        face_crop = next(s for s in rows[2]["stages"]
                         if s["stage"] == "wd_crop" and len(s["parents"]) == 2)
        face_crop["parents"].append(dict(face_crop["parents"][0]))
        with self.assertRaises(ReplayError):
            self.run_verify(self.bytes_of(header, rows, tail))
        self.assert_no_model_imports()

    def test_replay_series_owns_and_closes_the_spool(self):
        # All ownership and cleanup-error behaviour is exercised inside
        # this test's own substituted /state tree; only the test's own
        # scratch paths are ever touched, and the operator's control
        # files must survive everything, including induced failures.
        tree, export = self.make_state()
        receipt = self.receipt(self.archive)

        def owned_series():
            with self.pod_mode(tree):
                return replay(io.BytesIO(self.archive), self.plan,
                              self.entries, self.profiles, self.labels,
                              receipt=receipt)

        def export_names():
            return sorted(p.name for p in export.iterdir())

        # Deterministic close() before the first next() leaves only the
        # operator's own file in the export.
        owned = owned_series()
        self.assertEqual(len(self.export_scratch(export)), 1)
        owned.close()
        self.assertEqual(export_names(), ["keep.txt"])
        with self.assertRaises(ReplayError):
            next(owned)
        # A replay-output factory failure on the first next() cleans up.
        with patch.object(replay_module, "_filter_version",
                          side_effect=RuntimeError("no version")):
            owned = owned_series()
            with self.assertRaises(RuntimeError):
                next(owned)
            owned.close()
        self.assertEqual(export_names(), ["keep.txt"])
        # Simultaneous filter-version and removal failures on the first
        # next(): the primary exception is kept and the cleanup failure
        # is chained as __cause__ with no back-cycle through __context__.
        with patch.object(replay_module, "_filter_version",
                          side_effect=RuntimeError("no version")), \
                patch.object(replay_module._Spool, "_remove_dir",
                             side_effect=OSError("disk")):
            owned = owned_series()
            with self.assertRaises(RuntimeError) as caught:
                next(owned)
            self.assertIs(type(caught.exception), RuntimeError)
            cleanup_error = caught.exception.__cause__
            self.assertIsInstance(cleanup_error, OSError)
            self.assertIsNot(cleanup_error, caught.exception)
            self.assertIsNot(cleanup_error.__context__, caught.exception)
            self.assertIsNot(cleanup_error.__cause__, caught.exception)
            self.assertIsNot(caught.exception.__context__, caught.exception)
            owned.close()
        leftover = self.export_scratch(export)
        self.assertEqual(len(leftover), 1)
        shutil.rmtree(leftover[0])
        self.assertEqual(export_names(), ["keep.txt"])
        # A refusal in the middle of the iteration behaves the same, with
        # both exception links verified.
        real_signature = replay_module._frame_signature
        seen = []

        def flaky(frame):
            seen.append(1)
            if len(seen) == 2:
                raise RuntimeError("boom mid-iteration")
            return real_signature(frame)

        owned = owned_series()
        with patch.object(replay_module, "_frame_signature",
                          side_effect=flaky), \
                patch.object(replay_module._Spool, "_remove_dir",
                             side_effect=OSError("disk")):
            with self.assertRaises(RuntimeError) as caught:
                list(owned)
            self.assertIs(type(caught.exception), RuntimeError)
            cleanup_error = caught.exception.__cause__
            self.assertIsInstance(cleanup_error, OSError)
            self.assertIsNot(cleanup_error, caught.exception)
            self.assertIsNot(cleanup_error.__context__, caught.exception)
            self.assertIsNot(cleanup_error.__cause__, caught.exception)
        # The induced removal failure left one disposable scratch inside
        # the test's own export; it is removed explicitly by path.
        leftover = self.export_scratch(export)
        self.assertEqual(len(leftover), 1)
        shutil.rmtree(leftover[0])
        self.assertEqual(export_names(), ["keep.txt"])
        # On a completed series the cleanup error surfaces itself.
        with patch.object(replay_module._Spool, "_remove_dir",
                          side_effect=OSError("disk")):
            owned = owned_series()
            with self.assertRaises(OSError):
                list(owned)
        leftover = self.export_scratch(export)
        self.assertEqual(len(leftover), 1)
        shutil.rmtree(leftover[0])
        # The operator's files inside the sandbox all survived.
        self.assertEqual(export_names(), ["keep.txt"])
        self.assertEqual((tree / "operator-marker").read_text(),
                         "operator property")
        self.assert_no_model_imports()

    def test_pod_state_disk_reserve_during_write(self):
        # The real spool volume is controlled against the declared disk
        # reserve during writing: the creation check uses the declared
        # expectation, then a periodic real-volume check refuses mid-run
        # without any per-token stat.
        from . import runtime as runtime_module

        tree, export = self.make_state()
        real_check = runtime_module.check_space
        calls = []

        def gate(directory, size):
            calls.append((str(directory), size))
            if Path(directory).name.startswith("wdv3-replay-"):
                # The periodic real-volume check targets the scratch.
                raise OSError(28, "ENOSPC")
            return real_check(directory, size)

        with self.pod_mode(tree), \
                patch.object(runtime_module, "check_space",
                             side_effect=gate), \
                patch.object(replay_module._Spool, "_DISK_CHECK_BYTES", 1):
            with self.assertRaises(OSError) as caught:
                list(replay(io.BytesIO(self.archive), self.plan,
                            self.entries, self.profiles, self.labels,
                            receipt=self.receipt(self.archive)))
        self.assertEqual(caught.exception.errno, 28)
        # Fact and cause of the ENOSPC: the creation check against the
        # declared export expectation passed, then the very first
        # reservation for the scratch (the periodic real-volume check)
        # refused; nothing was written into the reserve.
        self.assertEqual([Path(d).name.startswith("wdv3-replay-")
                          for d, _s in calls], [False, True], calls)
        self.assertEqual(calls[0], (str(export), len(self.archive)))
        self.assertGreaterEqual(calls[1][1], 8192)   # block + stream buffer
        self.assertEqual([p.name for p in export.iterdir()], ["keep.txt"])
        self.assert_no_model_imports()

    def test_pod_state_disk_reserve_final_flush(self):
        # The last short interval is covered by the check AFTER the final
        # flush: interval reservations during writing pass (size > 0),
        # and the pure-reserve check (size == 0) on the flushed scratch
        # is the only refusal, before anything is read back.
        from . import runtime as runtime_module

        tree, export = self.make_state()
        calls = []

        def gate(directory, size):
            calls.append((str(directory), size))
            if Path(directory).name.startswith("wdv3-replay-") and size == 0:
                raise OSError(28, "ENOSPC")

        with self.pod_mode(tree), \
                patch.object(runtime_module, "check_space", side_effect=gate), \
                patch.object(replay_module._Spool, "_DISK_CHECK_BYTES", 1 << 40):
            with self.assertRaises(OSError) as caught:
                list(replay(io.BytesIO(self.archive), self.plan,
                            self.entries, self.profiles, self.labels,
                            receipt=self.receipt(self.archive)))
        self.assertEqual(caught.exception.errno, 28)
        # Fact and cause: the writes and their interval reservations all
        # succeeded; the only refused call is the after-flush check with
        # the pure runtime reserve on the scratch.
        scratch_calls = [(d, s) for d, s in calls
                         if Path(d).name.startswith("wdv3-replay-")]
        self.assertTrue(scratch_calls, calls)
        self.assertTrue(all(size > 0 for _d, size in scratch_calls[:-1]),
                        scratch_calls)
        self.assertEqual(scratch_calls[-1][1], 0)
        self.assertEqual([p.name for p in export.iterdir()], ["keep.txt"])
        self.assert_no_model_imports()

    def test_spool_line_and_volume_limits_are_separate(self):
        # The line counter is per row: several rows may together exceed a
        # reduced line limit as long as each row fits; a single too-long
        # row is rejected.  (The old conflated counter refused the second
        # row of any series once the total crossed the limit.)
        def line_len(row):
            record = {"index": row["index"], "profile": row["profile"],
                      "raw": row["raw"], "stages": row["stages"],
                      "rgb_sha256": row["rgb_sha256"]}
            return len(json.dumps(
                record, ensure_ascii=False, allow_nan=False, sort_keys=True,
                separators=(",", ":")).encode()) + 1

        sizes = [line_len(row) for row in self.rows]
        with patch.object(replay_module._Spool, "_LINE_LIMIT",
                          max(sizes) + 8):
            results = list(replay(io.BytesIO(self.archive), self.plan,
                                  self.entries, self.profiles, self.labels,
                                  receipt=self.receipt(self.archive)))
            self.assertEqual(len(results), 12)
        with patch.object(replay_module._Spool, "_LINE_LIMIT",
                          min(sizes) - 8), \
                self.assertRaises(ReplayError) as caught:
            list(replay(io.BytesIO(self.archive), self.plan, self.entries,
                        self.profiles, self.labels,
                        receipt=self.receipt(self.archive)))
        self.assertIn("spool line too large", str(caught.exception))
        self.assert_no_model_imports()

    def test_frames_read_in_fixed_groups(self):
        # No line of the next frame is read or parsed before the
        # previous frame was yielded: at the first yield exactly one
        # frame's worth of lines (len(profiles)) has been read.  Both
        # spool passes (the missing-crops scan and the emit) are
        # observed, and the frames themselves are handed over unchanged.
        tree, export = self.make_state()
        reads = [0]
        observations = []
        real_read = replay_module._Spool._read_bounded_line

        def counting(self, stream, base):
            reads[0] += 1
            return real_read(self, stream, base)

        real_spool_frames = replay_module._spool_frames

        def instrumented(spool, spec):
            inner = real_spool_frames(spool, spec)
            reads[0] = 0   # per pass: one frame's worth of lines at the yield
            first = next(inner)
            # Separate observation at the moment of the first yield: the
            # frame itself is forwarded untouched.
            observations.append(reads[0])
            yield first
            yield from inner

        with self.pod_mode(tree), \
                patch.object(replay_module._Spool, "_read_bounded_line",
                             autospec=True, side_effect=counting), \
                patch.object(replay_module, "_spool_frames",
                             side_effect=instrumented):
            series = replay(io.BytesIO(self.archive), self.plan,
                            self.entries, self.profiles, self.labels,
                            receipt=self.receipt(self.archive))
            results = list(series)
        self.assertEqual(len(results), 12)
        # Both passes observed: each one had read exactly one frame's
        # worth of lines at its first yield.
        self.assertEqual(observations,
                         [len(self.profiles), len(self.profiles)])
        self.assert_no_model_imports()

    def test_spool_group_loss_duplication_and_order_refused(self):
        # The group count is exact: a lost whole group (clean EOF at a
        # group boundary), an extra group, a duplicated index and a
        # reordered group are all refused on the private sandbox spool.
        tree, export = self.make_state()

        def row(index, profile):
            return {"profile": profile, "raw": {}, "stages": [],
                    "rgb_sha256": "a" * 64}

        with self.pod_mode(tree):
            spool = replay_module._Spool(None, plan=self.plan,
                                         expected_size=1 << 20)
            try:
                for index in (0, 1):
                    for profile in range(6):
                        spool.put(index, row(index, profile))
                spool._stream.flush()
                lines = spool._path.read_bytes().splitlines(keepends=True)
                self.assertEqual(len(lines), 12)

                def rewrite(content):
                    spool._stream.close()
                    spool._stream = spool._path.open("wb")
                    spool._stream.write(content)
                    spool._stream.flush()

                with self.subTest(name="lost last group"):
                    rewrite(b"".join(lines[:6]))
                    with self.assertRaises(ReplayError):
                        list(spool.frames(6))
                with self.subTest(name="extra group"):
                    rewrite(b"".join(lines) + b"".join(lines[:6]))
                    with self.assertRaises(ReplayError):
                        list(spool.frames(6))
                with self.subTest(name="duplicated index"):
                    rewrite(b"".join(lines[:6] + [lines[0]] + lines[7:]))
                    with self.assertRaises(ReplayError):
                        list(spool.frames(6))
                with self.subTest(name="reordered groups"):
                    rewrite(b"".join(lines[6:] + lines[:6]))
                    with self.assertRaises(ReplayError):
                        list(spool.frames(6))
                with self.subTest(name="intact spool passes"):
                    rewrite(b"".join(lines))
                    frames = list(spool.frames(6))
                    self.assertEqual([f["index"] for f in frames], [0, 1])
            finally:
                spool.close()
        self.assert_no_model_imports()

    def test_disk_reservation_covers_oversized_block(self):
        # A block larger than the (reduced) interval is covered by its
        # own reservation.  Small tokens pass WITH the stream buffer;
        # the refusal comes only at the 4096-character block, whose
        # request is exactly the block plus the buffer; successful
        # writes preceded it.  A positive control with a fresh spool and
        # a sufficient budget accepts the same row.
        import io

        from . import runtime as runtime_module

        slack = io.DEFAULT_BUFFER_SIZE + 1024
        budget = 64 * MIB + slack         # total free bytes, reserve included
        calls = []

        def fake_check(directory, size, *, limit=slack):
            calls.append((str(directory), size))
            if size > limit:
                raise OSError(28, "ENOSPC")

        big_row = {"profile": 0, "raw": {"pad": "x" * 4096}, "stages": [],
                   "rgb_sha256": "a" * 64}
        refused_size = io.DEFAULT_BUFFER_SIZE + len(json.dumps('x' * 4096).encode())
        self.assertGreater(refused_size, slack)   # the block exceeds the slack
        with patch.object(runtime_module, "check_space",
                          side_effect=fake_check), \
                patch.object(replay_module._Spool, "_DISK_CHECK_BYTES", 1):
            spool = replay_module._Spool(None, expected_size=1 << 30)
            try:
                with self.assertRaises(OSError) as caught:
                    spool.put(0, big_row)
                self.assertEqual(caught.exception.errno, 28)
                # Progress before the refusal: at least one small token
                # was reserved (and written) successfully; the refused
                # request is exactly the 4096-character block plus the
                # stream buffer.
                self.assertGreaterEqual(len(calls), 2, calls)
                self.assertLessEqual(calls[0][1], slack)
                self.assertEqual(calls[-1][1], refused_size, calls)
            finally:
                spool.close()
            # Positive control: a fresh spool with a sufficient budget
            # accepts the very same row.
            calls.clear()
            control = replay_module._Spool(None, expected_size=1 << 30)
            try:
                with patch.object(runtime_module, "check_space",
                                  side_effect=lambda d, s: fake_check(
                                      d, s, limit=1 << 30)):
                    control.put(0, big_row)
                    frame, = list(control.frames(1))
                self.assertEqual(frame["rows"][0]["raw"]["pad"], "x" * 4096)
                self.assertTrue(all(size <= (1 << 30)
                                    for _d, size in calls))
            finally:
                control.close()
        self.assert_no_model_imports()

    def test_spool_multiblock_line_roundtrip(self):
        # A line larger than one bounded block (>64 KiB) is written and
        # read back in several blocks without loss.
        tree, export = self.make_state()
        big_row = {"profile": 0, "raw": {"pad": "x" * 100_000}, "stages": [],
                   "rgb_sha256": "a" * 64}
        with self.pod_mode(tree):
            spool = replay_module._Spool(None, plan=self.plan,
                                         expected_size=1 << 20)
            try:
                spool.put(0, big_row)
                frame, = list(spool.frames(1))
                self.assertEqual(len(frame["rows"]), 1)
                self.assertEqual(frame["rows"][0]["raw"]["pad"],
                                 "x" * 100_000)
            finally:
                spool.close()
        self.assert_no_model_imports()

    def test_spool_line_boundary_includes_line_feed(self):
        # Write and read enforce one and the same line count: a line of
        # exactly the limit, terminator included, round-trips; one byte
        # over is refused on write and refused again on read.
        tree, export = self.make_state()

        def line_len(row):
            record = {"index": row["index"], "profile": row["profile"],
                      "raw": row["raw"], "stages": row["stages"],
                      "rgb_sha256": row["rgb_sha256"]}
            return len(json.dumps(
                record, ensure_ascii=False, allow_nan=False, sort_keys=True,
                separators=(",", ":")).encode()) + 1

        def padded_row(pad):
            base_row = self.rows[0]
            return {"index": 0, "profile": 0,
                    "raw": dict(base_row["raw"], pad="x" * pad),
                    "stages": [], "rgb_sha256": "a" * 64}

        limit = max(line_len(row) for row in self.rows) + 8
        canonical = line_len(padded_row(0)) - 1
        exact = padded_row(limit - 1 - canonical)
        self.assertEqual(line_len(exact), limit)
        over = padded_row(limit - canonical)
        self.assertEqual(line_len(over), limit + 1)
        encoded_over = (json.dumps(
            {"index": 0, "profile": 0, "raw": dict(self.rows[0]["raw"], pad=over["raw"]["pad"]),
             "stages": [], "rgb_sha256": "a" * 64},
            ensure_ascii=False, allow_nan=False, sort_keys=True,
            separators=(",", ":")).encode() + b"\n")
        self.assertEqual(len(encoded_over), limit + 1)
        with self.pod_mode(tree), \
                patch.object(replay_module._Spool, "_LINE_LIMIT", limit):
            spool = replay_module._Spool(None, plan=self.plan, expected_size=8)
            try:
                spool.put(0, exact)   # exact equality, terminator included
                frame, = list(spool.frames(1))
                self.assertEqual(frame["rows"][0]["raw"]["pad"],
                                 exact["raw"]["pad"])
            finally:
                spool.close()
            over_spool = replay_module._Spool(None, plan=self.plan,
                                              expected_size=8)
            try:
                with self.assertRaises(ReplayError) as caught:
                    over_spool.put(0, over)
                self.assertIn("spool line too large", str(caught.exception))
                over_spool.close()
                # The same boundary on the read side, on a FRESH spool
                # (the refused put above may have left a partial line in
                # its own file): a line one byte over the limit written
                # into a clean file is damaged.
                read_spool = replay_module._Spool(None, plan=self.plan,
                                                  expected_size=8)
                try:
                    read_spool._stream.write(encoded_over)
                    read_spool._stream.flush()
                    read_spool.rows = 1   # the line counts as one group
                    with self.assertRaises(ReplayError):
                        list(read_spool.frames(1))
                finally:
                    read_spool.close()
            finally:
                over_spool.close()
        self.assert_no_model_imports()

    def test_disk_reservation_refuses_before_reserve_violation(self):
        # Free space just above the runtime reserve but below the next
        # interval requirement: the reservation refuses BEFORE any byte
        # eats into the reserve (the standalone spool has no creation
        # check, so the interval reservation is the only gate).
        import io

        from . import runtime as runtime_module

        budget = 64 * MIB + 1024      # total free bytes, reserve included
        calls = []

        def fake_check(directory, size):
            calls.append((str(directory), size))
            if size + 64 * MIB > budget:
                raise OSError(28, "ENOSPC")

        with patch.object(runtime_module, "check_space",
                          side_effect=fake_check), \
                patch.object(replay_module._Spool, "_DISK_CHECK_BYTES",
                             4 * MIB):
            with self.assertRaises(OSError) as caught:
                list(replay(io.BytesIO(self.archive), self.plan,
                            self.entries, self.profiles, self.labels,
                            receipt=self.receipt(self.archive)))
        self.assertEqual(caught.exception.errno, 28)
        # The first reservation already asked for the whole remaining
        # declared size (the next interval is capped to it) plus the
        # stream buffer, on top of the reserve.
        self.assertEqual(len(calls), 1, calls)
        self.assertEqual(calls[0][1], len(self.archive) + io.DEFAULT_BUFFER_SIZE)
        self.assert_no_model_imports()

    def test_replay_memory_accounts_held_frames(self):
        # Built from the known serialized line lengths: each line alone
        # stays under the limit, but the accumulated buffer, the retained
        # rows of the frame and the previously yielded frame together
        # appear exactly at the FIRST line of the second frame.
        def line_len(row):
            record = {"index": row["index"], "profile": row["profile"],
                      "raw": row["raw"], "stages": row["stages"],
                      "rgb_sha256": row["rgb_sha256"]}
            return len(json.dumps(
                record, ensure_ascii=False, allow_nan=False, sort_keys=True,
                separators=(",", ":")).encode()) + 1

        sizes = [line_len(row) for row in self.rows]   # archive order
        self.assertLess(max(sizes), 65536)   # one bounded block per line
        parse = [size * 24 for size in sizes]
        block = [size * 2 for size in sizes]
        # The expected scan-phase charge sequence from the known lengths:
        # per row one block charge and one parse charge, each carrying
        # the retention already accumulated inside its frame.  The held
        # term of the previous frame is deliberately absent: its
        # appearance is exactly what this test proves.
        expected = []
        retained = 0
        for i in range(6):
            expected += [block[i] + retained, parse[i] + retained]
            retained += parse[i]
        held = retained                     # frame 1's retained bytes
        for i in range(6, 12):
            expected += [block[i], parse[i]]

        reads = [0]
        real_read = replay_module._Spool._read_bounded_line

        def counting(self, stream, base):
            reads[0] += 1
            return real_read(self, stream, base)

        seen = []

        def gate(delta):
            if reads[0] == 0:
                return   # the verify/write phases are not under test
            seen.append(delta)
            k = len(seen) - 1
            if k < len(expected) and delta == expected[k]:
                return
            # The only allowed deviation is the held term of the first
            # line of the second frame.
            self.assertEqual(k, 12)
            self.assertEqual(delta, expected[12] + held)
            raise MemoryError("held accounting reached frame 2 line 1")

        with patch.object(replay_module._Spool, "_read_bounded_line",
                          autospec=True, side_effect=counting), \
                self.assertRaises(MemoryError):
            list(replay(io.BytesIO(self.archive), self.plan, self.entries,
                        self.profiles, self.labels, memory=gate,
                        receipt=self.receipt(self.archive)))
        # The refusal is at the first line of the second frame: six lines
        # of frame 1 plus that one line were read (line number 13), and
        # the charge carries exactly the held term.
        self.assertEqual(reads[0], 7)
        self.assertEqual(len(seen), 13)
        self.assertEqual(seen[12], expected[12] + held)
        self.assert_no_model_imports()

    def test_pod_state_scratch(self):
        # linux-cuda-v1: TMPDIR=/state (read-only rootfs) — the spool
        # must live inside the prepared /state/<plan>/export, the whole
        # private chain is verified (including the /state mount), and no
        # fallback exists anywhere else.
        from . import runtime as runtime_module

        tree, export = self.make_state()
        receipt = self.receipt(self.archive)

        def replay_in_state():
            return replay(io.BytesIO(self.archive), self.plan,
                          self.entries, self.profiles, self.labels,
                          receipt=receipt)

        with self.subTest(name="profile off outside the image"):
            # Without the exact TMPDIR=/state declaration, even a temp
            # boundary named state runs the standalone profile: no
            # prepared export is required.
            with patch.dict(os.environ, {"TMPDIR": str(tree)}), \
                    patch.object(replay_module.tempfile, "gettempdir",
                                 return_value=str(tree)), \
                    patch.object(replay_module, "STATE_ROOT", tree):
                results = list(replay_in_state())
            self.assertEqual(len(results), 12)
            self.assertEqual(len(self.export_scratch(export)), 0)
        with self.subTest(name="missing root"):
            absent = self.root / "absent-state"
            with self.pod_mode(absent), self.assertRaises(ReplayError) as caught:
                replay_in_state()
            self.assertIn("missing or unsafe", str(caught.exception))
        with self.subTest(name="missing workspace"):
            (export / "keep.txt").unlink()
            export.rmdir()
            with self.pod_mode(tree), self.assertRaises(ReplayError) as caught:
                replay_in_state()
            self.assertIn("missing or unsafe", str(caught.exception))
            export.mkdir(mode=0o700)
            if os.name == "posix":
                os.chmod(export, 0o700)
            (export / "keep.txt").write_text("operator property")
        with self.subTest(name="unsafe workspace"):
            (export / "keep.txt").unlink()
            export.rmdir()
            export.write_text("not a directory")
            with self.pod_mode(tree), self.assertRaises(ReplayError):
                replay_in_state()
            export.unlink()
            export.mkdir(mode=0o700)
            if os.name == "posix":
                os.chmod(export, 0o700)
            (export / "keep.txt").write_text("operator property")
        with self.subTest(name="state root not mounted"):
            with self.pod_mode(tree, mounted=False), \
                    self.assertRaises(ReplayError) as caught:
                replay_in_state()
            self.assertIn("mounted private volume", str(caught.exception))
        with self.subTest(name="workspace off the state volume"):
            with self.pod_mode(tree), patch.object(
                    runtime_module, "same_storage",
                    side_effect=ValueError("cross-device")), \
                    self.assertRaises((ReplayError, ValueError)):
                replay_in_state()
        with self.subTest(name="space reserve"):
            with self.pod_mode(tree), patch.object(
                    runtime_module, "check_space",
                    side_effect=OSError("ENOSPC")), \
                    self.assertRaises((ReplayError, OSError)):
                replay_in_state()
        if os.name == "posix":
            with self.subTest(name="symlink workspace"):
                # Isolated scenario: its own tree, the shared export with
                # its operator file is never dismantled.
                symlink_tree, symlink_export = self.make_state("state-link")
                (symlink_export / "keep.txt").unlink()
                symlink_export.rmdir()
                symlink_export.symlink_to(symlink_tree)
                try:
                    with self.pod_mode(symlink_tree), \
                            self.assertRaises(ReplayError) as caught:
                        replay_in_state()
                    self.assertIn("missing or unsafe", str(caught.exception))
                finally:
                    symlink_export.unlink()
                    shutil.rmtree(symlink_tree)
            with self.subTest(name="chain privacy"):
                os.chmod(export, 0o755)
                try:
                    with self.pod_mode(tree), self.assertRaises(ReplayError):
                        replay_in_state()
                finally:
                    os.chmod(export, 0o700)
        with self.subTest(name="cached other temp dir does not escape"):
            decoy = self.root / "decoy-temp"
            decoy.mkdir()
            with self.pod_mode(tree), \
                    patch.object(replay_module.tempfile, "gettempdir",
                                 return_value=str(decoy)):
                series = replay_in_state()
                self.assertEqual(len(self.export_scratch(export)), 1)
                self.assertEqual(len(list(series)), 12)
            self.assertEqual(list(decoy.iterdir()), [])
            self.assertEqual(self.export_scratch(export), [])
            self.assertEqual([p.name for p in export.iterdir()], ["keep.txt"])
        with self.subTest(name="unavailable volume does not escape"):
            with self.pod_mode(tree), \
                    patch.object(replay_module.tempfile, "mkdtemp",
                                 side_effect=OSError(28, "ENOSPC")), \
                    self.assertRaises((ReplayError, OSError)):
                replay_in_state()
            # No scratch escaped to the platform temp: the export holds
            # only the operator's file and the sandbox tree is unchanged.
            self.assertEqual([p.name for p in export.iterdir()], ["keep.txt"])
        with self.subTest(name="prepared workspace"):
            with self.pod_mode(tree):
                series = replay_in_state()
                self.assertEqual(len(self.export_scratch(export)), 1)
                results = list(series)
                self.assertEqual(len(results), 12)
            self.assertEqual(self.export_scratch(export), [])
            self.assertTrue(export.is_dir())   # the export is never removed
            self.assertEqual([p.name for p in export.iterdir()], ["keep.txt"])
        # The operator's files inside the sandbox all survived.
        self.assertEqual((tree / "operator-marker").read_text(),
                         "operator property")
        self.assert_no_model_imports()

    def test_detector_params_change_plan(self):
        target = deepcopy(self.profiles[1])  # synthetic-c
        target["detectors"][0]["confidence"] = .9
        with self.assertRaises(MissingCrops) as caught:
            replay(io.BytesIO(self.archive), self.plan, self.entries,
                   self.profiles, self.labels, targets=[target],
                   receipt=self.receipt(self.archive))
        entries = caught.exception.plan["entries"]
        self.assertEqual(len(entries), 2)
        for item in entries:
            self.assertEqual(item["kind"], "yolo_geometry")
            self.assertEqual(item["reason"], "detector_params_changed")
            self.assertEqual(len(item["computation_key"]), 64)
        self.assert_no_model_imports()

    def test_unsupported_detector_plan(self):
        target = deepcopy(self.profiles[1])
        target["detectors"].append(
            {"name": "object", "kind": "yolo", "model_path": "object.pt",
             "confidence": .3, "classes": [0], "enabled": True})
        with self.assertRaises(MissingCrops) as caught:
            replay(io.BytesIO(self.archive), self.plan, self.entries,
                   self.profiles, self.labels, targets=[target],
                   receipt=self.receipt(self.archive))
        entries = caught.exception.plan["entries"]
        self.assertTrue(entries)
        self.assertTrue(all(e["kind"] == "unsupported_detector" for e in entries))
        self.assert_no_model_imports()

    def test_real_weights_are_the_pin_never_a_wildcard(self):
        # A declared pin that differs from the real archived weights
        # refuses with a plan that cannot even name a computation key.
        target = deepcopy(self.profiles[2])  # synthetic-e
        target["detectors"][1]["model_sha256"] = "f" * 64
        with self.assertRaises(MissingCrops) as caught:
            replay(io.BytesIO(self.archive), self.plan, self.entries,
                   self.profiles, self.labels, targets=[target],
                   receipt=self.receipt(self.archive))
        for item in caught.exception.plan["entries"]:
            self.assertEqual(item["kind"], "yolo_geometry")
            self.assertIsNone(item["computation_key"])
        # A missing pin resolves to the real archived weights and is
        # reported with the replay output; it matches nothing else.
        target = deepcopy(self.profiles[2])
        target["detectors"][1]["model_sha256"] = None
        results = list(replay(io.BytesIO(self.archive), self.plan,
                              self.entries, self.profiles, self.labels,
                              targets=[target],
                              receipt=self.receipt(self.archive)))
        self.assertEqual(len(results), 2)
        for row in results:
            self.assertEqual(row["weights_sha256"]["detectors"]["face"],
                             DET_WEIGHTS["face"])
        self.assert_no_model_imports()

    def test_corruptions_refused(self):
        cases = {
            "header": lambda h, r, t: h["profiles"][0].update(name="X"),
            "order": lambda h, r, t: r.__setitem__(slice(1, 3), [r[2], r[1]]),
            "score_range": lambda h, r, t: r[0]["raw"]["frames"][0][
                "full_image"]["general"].update(bow=1.5),
            "dictionary": lambda h, r, t: r[0]["raw"]["frames"][0][
                "full_image"]["general"].pop("low"),
            "stage_artifact": lambda h, r, t: r[0]["stages"][0].update(
                artifact_id=("0" if r[0]["stages"][0]["artifact_id"][0] != "0"
                             else "1") + r[0]["stages"][0]["artifact_id"][1:]),
            "stage_status": lambda h, r, t: r[0]["stages"][0].update(status="reused"),
            "parents": lambda h, r, t: next(
                s for s in r[2]["stages"] if s["stage"] == "wd_crop")["parents"].pop(),
            "caption": lambda h, r, t: r[0].update(caption=r[0]["caption"] + " x"),
            "result": lambda h, r, t: r[0]["result"]["merged_tags"]["general"].update(bow=.123),
            "raster": lambda h, r, t: r[0]["raw"]["frames"][0].update(image_png="AAAA"),
            "view": lambda h, r, t: r[2]["raw"]["frames"][0]["detectors"]["face"][0][
                "view"]["padding_px"].__setitem__(0, 99),
            "image_id": lambda h, r, t: r[0]["raw"]["frames"][0].update(
                image_id="0" * 64),
            "weights_pin": lambda h, r, t: r[0]["raw"]["model"]["identity"].update(
                weights_sha256="0" * 64),
            "labels_sha256": lambda h, r, t: r[0]["raw"]["model"].update(
                labels_sha256="0" * 64),
            "settings_sources": lambda h, r, t: r[2]["result"]["settings"].update(
                sources=[]),
            "decision_log": lambda h, r, t: r[0]["result"]["decisions"].pop(),
            "second_wd_model": lambda h, r, t: r[2]["raw"]["model"].update(note="x"),
        }
        for name, mutate in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(ReplayError):
                    self.run_verify(self.mutated(mutate))
        with self.subTest(name="truncated"):
            lines = self.archive.splitlines(keepends=True)
            with self.assertRaises(ReplayError):
                self.run_verify(b"".join(lines[:-1]))
        self.assert_no_model_imports()

    def test_null_records_are_not_eof(self):
        lines = self.archive.splitlines(keepends=True)
        # A null line where a row belongs is an invalid record, not the
        # end of the archive.
        with self.subTest(name="null row"):
            with self.assertRaises(ReplayError):
                self.run_verify(b"".join(lines[:1] + [b"null\n"] + lines[2:]))
        # A null line after the tail is an extra record, never a silent
        # clean end.
        with self.subTest(name="null after tail"):
            with self.assertRaises(ReplayError):
                self.run_verify(self.archive + b"null\n{}\n")
        with self.subTest(name="object after tail"):
            with self.assertRaises(ReplayError):
                self.run_verify(self.archive + b"{}\n")
        self.assert_no_model_imports()

    def test_receipt_is_mandatory_and_bound(self):
        with self.assertRaises(TypeError):
            verify(io.BytesIO(self.archive), self.plan, self.entries,
                   self.profiles, self.labels)
        # The correct receipt verifies; every malformed binding refuses.
        summary = self.run_verify(self.archive)
        self.assertEqual(summary["rows"], 12)
        receipt = self.receipt(self.archive)
        for bad in (dict(receipt, sha256="0" * 64),
                    dict(receipt, size=1),
                    dict(receipt, archive="0" * 64),
                    dict(receipt, schema="pod-inference-jsonl-v9"),
                    {"sha256": receipt["sha256"]}):
            with self.subTest(receipt=sorted(bad)):
                with self.assertRaises(ReplayError):
                    verify(io.BytesIO(self.archive), self.plan, self.entries,
                           self.profiles, self.labels, receipt=bad)
        self.assert_no_model_imports()

    def test_counters_reconciled_with_stages(self):
        # The standard fixture already embodies the warm-path reality the
        # resident review required: the first detector profile loads one of
        # its two detector files (Person), the next one loads the other
        # (Face) — one load out of two per profile, accepted.
        self.assertEqual(self.tail["counters"][1]["yolo_load"], 1)
        self.assertEqual(self.tail["counters"][2]["yolo_load"], 1)
        self.assertEqual(self.tail["counters"][1]["wd_inference"],
                         self.tail["counters"][2]["wd_inference"])
        summary = self.run_verify(self.archive)
        self.assertEqual(summary["rows"], 12)

        def counters(mutate):
            def apply(_h, _r, t):
                mutate(t["counters"])
            return self.mutated(apply)
        with self.subTest(name="wd_inference"):
            with self.assertRaises(ReplayError):
                self.run_verify(counters(
                    lambda cs: cs[0].update(wd_inference=cs[0]["wd_inference"] + 1)))
        with self.subTest(name="yolo_inference"):
            with self.assertRaises(ReplayError):
                self.run_verify(counters(
                    lambda cs: cs[1].update(yolo_inference=cs[1]["yolo_inference"] - 1)))
        with self.subTest(name="sam_inference"):
            with self.assertRaises(ReplayError):
                self.run_verify(counters(lambda cs: cs[0].update(sam_inference=1)))
        with self.subTest(name="negative"):
            with self.assertRaises(ReplayError):
                self.run_verify(counters(
                    lambda cs: cs[0].update(wd_inference=-1)))
        with self.subTest(name="wd_load_without_computed_wd"):
            with self.assertRaises(ReplayError):
                self.run_verify(counters(
                    lambda cs: cs[3].update(wd_load=1)))
        with self.subTest(name="yolo_load_over_computed_calls"):
            with self.assertRaises(ReplayError):
                self.run_verify(counters(
                    lambda cs: cs[0].update(yolo_load=1)))
        with self.subTest(name="yolo_load_over_own_files"):
            with self.assertRaises(ReplayError):
                self.run_verify(counters(
                    lambda cs: cs[1].update(yolo_load=3)))
        with self.subTest(name="keys"):
            with self.assertRaises(ReplayError):
                self.run_verify(counters(lambda cs: cs[0].pop("wd_inference")))
        with self.subTest(name="type"):
            with self.assertRaises(ReplayError):
                self.run_verify(counters(
                    lambda cs: cs[0].update(wd_inference=float(cs[0]["wd_inference"]))))
        with self.subTest(name="extra_key"):
            with self.assertRaises(ReplayError):
                self.run_verify(counters(lambda cs: cs[0].update(extra=0)))
        with self.subTest(name="counters_swapped_between_profiles"):
            with self.assertRaises(ReplayError):
                self.run_verify(counters(
                    lambda cs: cs.__setitem__(slice(1, 4),
                                              [cs[3], cs[2], cs[1]])))
        self.assert_no_model_imports()

    def test_pins(self):
        with self.assertRaises(ReplayError):
            self.run_verify(self.mutated(
                lambda h, r, t: h["plan"].update(versions_sha256="0" * 64)))
        labels = deepcopy(self.labels)
        labels["general"] = set(labels["general"]) | {"extra"}
        with self.assertRaises(ReplayError):
            verify(io.BytesIO(self.archive), self.plan, self.entries,
                   self.profiles, labels, receipt=self.receipt(self.archive))
        with self.assertRaises(ReplayError):
            dictionary(self.csv_path, "0" * 64)
        self.assert_no_model_imports()

    def test_prepared_identity_and_path_and_memory(self):
        prepared = {}
        for i, (entry, spec) in enumerate(zip(self.entries, self.frames)):
            prepared[entry.ref] = {
                "ref": entry.ref, "image_sha256": entry.image_sha256,
                "size": entry.size, "width": spec["size"][0],
                "height": spec["size"][1],
                "pixel_sha256": _sha(f"encoded-{i}"),
                "format": FORMATS[entry.ext], "status": "verified"}
        summary = self.run_verify(self.archive, prepared=prepared)
        self.assertEqual(summary["frames"], 2)
        bad = deepcopy(prepared)
        bad[self.entries[0].ref] = dict(bad[self.entries[0].ref], width=99)
        with self.assertRaises(ReplayError):
            self.run_verify(self.archive, prepared=bad)
        path = self.root / "archive.jsonl"
        path.write_bytes(self.archive)
        charges = []
        summary = verify(path, self.plan, self.entries, self.profiles,
                         self.labels, memory=charges.append,
                         receipt=self.receipt(self.archive))
        self.assertEqual(summary["rows"], 12)
        self.assertTrue(charges)
        self.assertLessEqual(max(charges), 64 * 1024 * 1024 * 24)
        self.assert_no_model_imports()

    def test_spool_is_private_and_removed(self):
        # Folded into test_replay_memory_charges_with_spool and the
        # in-tree ownership test; the system temp is never globbed.
        summary = self.run_verify(self.archive)
        self.assertEqual(summary["rows"], 12)
        results = list(replay(io.BytesIO(self.archive), self.plan,
                              self.entries, self.profiles, self.labels,
                              receipt=self.receipt(self.archive)))
        self.assertEqual(len(results), 12)
        self.assert_no_model_imports()

    def test_replay_memory_charges_with_spool(self):
        # P2: the memory accounting runs through the actual replay pass
        # with the spool (write and read side), not only through verify.
        charges = []
        results = list(replay(io.BytesIO(self.archive), self.plan,
                              self.entries, self.profiles, self.labels,
                              memory=charges.append,
                              receipt=self.receipt(self.archive)))
        self.assertEqual(len(results), 12)
        self.assertTrue(charges)
        self.assertLessEqual(max(charges), 2 * MAX_LINE + 64 * MIB)
        self.assert_no_model_imports()

    def test_v2_podrecords_adapter(self):
        # Full two-frame archive through the trusted adapter: the writer's
        # own framing, aggregated tail counters, receipt binding and
        # replay output must all agree with the v1 pass.
        stream = io.StringIO()
        writer = Writer(stream, limit=LIMIT)
        writer.section("header", dict(self.header, schema=V2))
        for row in self.rows:
            writer.row(row)
        writer.section("end", self.tail)
        data2 = stream.getvalue().encode()
        path = self.root / "archive-v2.bin"
        path.write_bytes(data2)
        spec2 = Inference(self.plan, self.entries, self.profiles)
        source = PodRecords(path, spec2, hashlib.sha256(data2).hexdigest(),
                            len(data2), lambda size: None)
        receipt = {"schema": V2, "archive": self.plan.sha256,
                   "sha256": hashlib.sha256(data2).hexdigest(),
                   "size": len(data2)}
        summary = verify(source, self.plan, self.entries, self.profiles,
                         self.labels, receipt=receipt)
        self.assertEqual(summary["schema"], V2)
        self.assertEqual(summary["rows"], 12)
        results = list(replay(source, self.plan, self.entries,
                              self.profiles, self.labels, receipt=receipt))
        self.assertEqual(len(results), 12)
        for row in results:
            caption, parity = self.expected[(row["index"], row["profile"])]
            self.assertEqual(row["caption"], caption)
            self.assertEqual(row["parity"], parity)
        # The receipt must bind the adapter's own transport pins.
        with self.assertRaises(ReplayError):
            verify(source, self.plan, self.entries, self.profiles,
                   self.labels, receipt=dict(receipt, size=receipt["size"] - 1))
        # An object that merely carries records() is not the trusted seam.
        class Untrusted:
            schema = V2

            def records(self):
                return iter([])

        with self.assertRaises(ReplayError):
            verify(Untrusted(), self.plan, self.entries, self.profiles,
                   self.labels, receipt=receipt)
        self.assert_no_model_imports()

    def test_nonseekable_stream_refused(self):
        class NonSeekable(io.BytesIO):
            def seekable(self):
                return False

        with self.assertRaises(ReplayError):
            verify(NonSeekable(self.archive), self.plan, self.entries,
                   self.profiles, self.labels,
                   receipt=self.receipt(self.archive))
        self.assert_no_model_imports()


if __name__ == "__main__":
    unittest.main()

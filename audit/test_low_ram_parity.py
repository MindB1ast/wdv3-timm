"""Light parity and failure checks for add-low-ram-stage-scheduling 4.2.

No heavy weights or real datasets are used: a tiny local timm model is the
real WD loader fixture, SAM uses the existing deterministic fake JSONL worker,
and process-isolation checks use deterministic hooks in this module as the
test worker.  The real planner, ArtifactStore, SeriesRunner, monitor/worker
protocol, Python legacy frame path and staged_cpu path stay intact.
"""

from copy import deepcopy
from dataclasses import asdict, replace
import base64
import io
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Scripts import workflow_api as api
from Scripts.artifact_store import ArtifactStore
from Scripts.configs import ScriptOptions
from Scripts.detection import load_detectors_config
from Scripts.inference_plan import file_digest, RESOURCE_FIELDS
from Scripts.low_ram_monitor import LowRamLimits
from Scripts.sam_config import RegionViewConfig


def write_tiny_wd(root, *, repo="animetimm/fixture.dbv4-tiny",
                  tags=("bright", "dark", "ribbon"), seed=20261218):
    """Create a reproducible real tiny timm local-dir bundle."""
    import timm
    import torch
    from safetensors.torch import save_file

    folder = root / "models" / "taggers" / Path(*repo.split("/"))
    folder.mkdir(parents=True, exist_ok=True)
    total = len(tags) + 1
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = timm.create_model("mobilenetv3_small_050", pretrained=False,
                                  num_classes=total).eval()
    config = {
        "architecture": "mobilenetv3_small_050",
        "num_classes": total,
        "num_features": getattr(model, "num_features", None),
        "global_pool": "avg",
        "pretrained_cfg": {
            "custom_load": False, "input_size": [3, 32, 32],
            "fixed_input_size": False, "interpolation": "bicubic",
            "crop_pct": 1.0, "crop_mode": "center",
            "mean": [0.5] * 3, "std": [0.5] * 3, "num_classes": total,
            "pool_size": None, "first_conv": None, "classifier": None,
        },
    }
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file({key: value.contiguous() for key, value in model.state_dict().items()},
              folder / "model.safetensors")
    (folder / "selected_tags.csv").write_text(
        "name,category\n" + "".join(f"{tag},0\n" for tag in tags) + "safe,9\n",
        encoding="utf-8")
    (folder / "preprocess.json").write_text(json.dumps({"test": [
        {"type": "resize", "size": [32, 32]}, {"type": "maybe_to_tensor"},
        {"type": "normalize", "mean": [0.5] * 3, "std": [0.5] * 3},
    ]}), encoding="utf-8")
    return folder


def write_sam_folder(root, name="ok"):
    folder = root / "sam" / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.safetensors").write_bytes(b"fixture SAM: fake worker only")
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "processor_config.json").write_text("{}", encoding="utf-8")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    return folder


def load_tiny_model(folder):
    import timm
    from safetensors.torch import load_file

    model = timm.create_model(f"local-dir:{folder}", pretrained=False).eval()
    model.load_state_dict(load_file(folder / "model.safetensors"))
    return model


def tiny_wd_spec(folder, repo="animetimm/fixture.dbv4-tiny"):
    names = ("model.safetensors", "config.json", "selected_tags.csv", "preprocess.json")
    files = {name: str(folder / name) for name in names}
    files["weights"] = files.pop("model.safetensors")
    return {"model_id": repo, "local_path": str(folder),
            "compute": {"device": "cpu"}, "files": files}


def write_images(directory, specs):
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, color, size, patch in specs:
        path = directory / name
        with Image.new("RGB", size, color) as image:
            image.paste(patch[0], patch[1])
            image.save(path)
        paths.append(path)
    return paths


def fake_worker_factory():
    from Scripts.sam3_adapter import SamWorker

    def factory(python, config, timeout=300.0, **kwargs):
        kwargs["worker_path"] = Path(__file__).with_name("fake_sam_worker.py").resolve()
        return SamWorker(python, config, timeout=timeout, **kwargs)
    return factory


def fake_sam_worker_class():
    from Scripts.sam3_adapter import SamWorker

    class FixtureSamWorker(SamWorker):
        def __init__(self, python, config, timeout=300.0, **kwargs):
            kwargs["worker_path"] = Path(__file__).with_name("fake_sam_worker.py").resolve()
            super().__init__(python, config, timeout=timeout, **kwargs)
    return FixtureSamWorker


def yolo_hook(image, source):
    width, height = image.size
    return {"regions": [{"bbox": [1, 1, width - 1, height - 1],
                         "class_id": 0, "confidence": 0.9}]}


def strip_store_refs(value, *, ignore=("mask_blob",)):
    if isinstance(value, dict):
        return {k: strip_store_refs(v, ignore=ignore) for k, v in value.items()
                if k not in ignore}
    if isinstance(value, list):
        return [strip_store_refs(v, ignore=ignore) for v in value]
    return value


def max_numeric_diff(left, right, *, path="", ignore=("mask_blob",)):
    """Compare structures with absolute tolerance for every numeric leaf."""
    if isinstance(left, dict) and isinstance(right, dict):
        if path.endswith("settings.options"):
            left = {k: v for k, v in left.items() if k not in RESOURCE_FIELDS}
            right = {k: v for k, v in right.items() if k not in RESOURCE_FIELDS}
        left_keys = set(left) - set(ignore)
        right_keys = set(right) - set(ignore)
        if left_keys != right_keys:
            raise AssertionError(f"{path}: keys differ {sorted(left_keys ^ right_keys)}")
        maximum, count = 0.0, 0
        for key in sorted(left_keys):
            m, c = max_numeric_diff(left[key], right[key], path=f"{path}/{key}",
                                    ignore=ignore)
            maximum, count = max(maximum, m), count + c
        return maximum, count
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            raise AssertionError(f"{path}: list length differs {len(left)} != {len(right)}")
        maximum, count = 0.0, 0
        for index, (a, b) in enumerate(zip(left, right)):
            m, c = max_numeric_diff(a, b, path=f"{path}[{index}]", ignore=ignore)
            maximum, count = max(maximum, m), count + c
        return maximum, count
    if isinstance(left, (int, float)) and isinstance(right, (int, float)) \
            and not isinstance(left, bool) and not isinstance(right, bool):
        return abs(float(left) - float(right)), 1
    if left != right:
        raise AssertionError(f"{path}: {left!r} != {right!r}")
    return 0.0, 0


def assert_close(left, right, tolerance=1e-5, *, path="root"):
    maximum, count = max_numeric_diff(left, right, path=path)
    if maximum > tolerance:
        raise AssertionError(f"{path}: max diff {maximum:g} exceeds {tolerance:g}")
    return maximum, count


# ---------------------------------------------------------------------------
# Lightweight worker module entry used by ProcessGroupRunner in failure tests.
# ---------------------------------------------------------------------------

def _worker_hooks(log_path):
    def emit(name, **data):
        if not log_path:
            return
        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event=name, **data), sort_keys=True) + "\n")
            stream.flush()

    def yolo(image, source):
        emit("yolo", source=source["name"], size=list(image.size))
        width, height = image.size
        return {"regions": [{"bbox": [1, 1, width - 1, height - 1],
                             "class_id": 0, "confidence": 0.9}]}

    def wd(images):
        emit("wd", count=len(images))
        rows = []
        for image in images:
            pixel = image.resize((1, 1)).getpixel((0, 0))
            parity = sum(pixel) % 2
            rows.append({
                "general": {"bright": 0.8 if parity == 0 else 0.2,
                            "dark": 0.2 if parity == 0 else 0.8,
                            "ribbon": 0.4},
                "character": {}, "ratings": {"safe": 0.9},
            })
        return rows

    return {"yolo": yolo, "wd": wd}


def _worker_main(request_path):
    from dataclasses import replace

    from Scripts import sam3_adapter, stage_worker
    from Scripts.artifact_store import canonical_bytes

    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    log_path = os.environ.get("WDV3_PARITY_EVENT_LOG")
    hooks = _worker_hooks(log_path)

    class FixtureSamWorker(sam3_adapter.SamWorker):
        def __init__(self, python, config, timeout=300.0, **kwargs):
            if os.environ.get("WDV3_PARITY_SAM_FAIL") == "1":
                config = replace(config, checkpoint=str(
                    Path(config.checkpoint).parent / "native_oom"))
            kwargs["worker_path"] = str(
                Path(__file__).with_name("fake_sam_worker.py").resolve())
            super().__init__(python, config, timeout=timeout, **kwargs)

    with patch.object(sam3_adapter, "SamWorker", FixtureSamWorker):
        report = stage_worker.run_request(request, hooks=hooks)
    sys.stdout.write(canonical_bytes(report).decode("utf-8") + "\n")
    sys.stdout.flush()
    if report.get("complete") and report.get("ok", True) and not report.get("failure"):
        return 0
    return 3 if report.get("failure") == "disk_full" else 2


class ParityFixture(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir="temp")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.dataset = self.root / "dataset"
        self.image_paths = write_images(
            self.dataset, [
                ("frame-a.png", "red", (24, 18), ("white", (3, 3, 12, 11))),
                ("frame-b.png", "blue", (24, 18), ("black", (8, 5, 17, 14))),
            ])
        self.frames = [
            {"id": path.name, "relative_path": path.name,
             "image_sha256": file_digest(path)} for path in self.image_paths
        ]
        self.repo = "animetimm/fixture.dbv4-tiny"
        self.wd_folder = write_tiny_wd(self.root, repo=self.repo,
                                       tags=("bright", "dark", "ribbon"))
        self.sam_folder = write_sam_folder(self.root)
        self.detectors_file = self.root / "detectors.json"
        self.detectors_file.write_text(json.dumps([
            {"name": "body", "model_path": "body.pt", "confidence": 0.3,
             "classes": [0], "only_from_source": ["bright"],
             "add_tags_to_region": {"body_mark": 0.8},
             "remove_tags_from_region": []}
        ]), encoding="utf-8")
        (self.root / "body.pt").write_bytes(b"fixture YOLO: hook only")
        self.sam_config = self.root / "sam.json"
        self.sam_config.write_text(json.dumps({
            "schema_version": 1,
            "model": {"checkpoint": str(self.sam_folder), "backend": "transformers"},
            "sources": [
                {"source_id": "eyes", "name": "sam_eyes", "prompt": "eye",
                 "view_mode": "mask", "remove_tags_from_full": ["dark"],
                 "add_tags_to_region": {"eye_mark": 0.9}},
                {"source_id": "none", "name": "empty", "prompt": "nothing"},
            ],
        }), encoding="utf-8")
        self.options = ScriptOptions(
            self.dataset, model=self.repo,
            model_folder=self.root / "models" / "taggers",
            sam_config=self.sam_config, sam_python=sys.executable,
            sam_batch_size=2, region_batch_size=2,
            regions_output_dir=self.root / "runs_legacy",
            detectors_config=self.detectors_file, yolo_model_dir=self.root,
            recursive=True, save_txt=False, output_file=None,
            schedule="staged_cpu", low_memory_mode=True, cache_mode="reuse",
            cache_dataset_root=self.dataset, reserve_mib=0,
            tree_limit_mib=4000, poll_seconds=0.05,
        )


class FrameStagedParityTests(ParityFixture):
    def test_frame_vs_staged_cold_separate_stores_scores_tags_geometry_owners_masks(self):
        from Scripts.low_ram_batch import build_staged_inference
        from Scripts.persistent_evidence import load_evidence

        built = build_staged_inference(self.options)
        inference = built["inference"]
        frame_store = ArtifactStore(self.dataset, self.root / "frame-store")
        staged_store = ArtifactStore(self.dataset, self.root / "staged-store")
        FixtureSamWorker = fake_sam_worker_class()
        runtime = api.runtime_module()
        results = {}
        final_filtered = {}
        with patch("Scripts.sam3_adapter.SamWorker", FixtureSamWorker):
            for label, schedule, store in (
                ("frame", "frame", frame_store),
                ("staged_cpu", "staged_cpu", staged_store),
            ):
                options = dict(built["options"], schedule=schedule,
                               low_memory_mode=True)
                runner = runtime.SeriesRunner(
                    store,
                    {"default": {"inference": inference, "options": options}},
                    hooks={"yolo": yolo_hook},
                    options={"schedule": schedule, "low_memory_mode": True,
                             "region_batch_size": 2},
                )
                result = runner.run(self.frames, mode="reuse", assemble=True)
                self.assertTrue(result["complete"], result["issues"])
                self.assertEqual(result["issues"], [])
                results[label] = (store, result)
                filters = __import__(runtime.__package__ + ".comfy_evidence",
                                     fromlist=["apply_filters"])
                filtered = []
                frame_payloads = []
                for frame in self.frames:
                    ref = result["evidence"][frame["id"]]["default"]
                    self.assertTrue(ref)
                    bundle = load_evidence(store, ref)
                    frame_payloads.append(deepcopy(bundle.data()["frames"][0]))
                    filtered.append(filters.apply_filters(
                        bundle, options).data()["frames"][0])
                final_filtered[label] = filtered
                # Keep frames for the following assertions.
                results[label] = (store, result, frame_payloads)

        frame_store_run, frame_result, frame_payloads = results["frame"]
        staged_store_run, staged_result, staged_payloads = results["staged_cpu"]
        self.assertEqual(frame_result["counters"], staged_result["counters"])
        self.assertEqual(
            [(group["loader"], len(group["keys"])) for group in frame_result["groups"]],
            [(group["loader"], len(group["keys"])) for group in staged_result["groups"]])
        self.assertEqual([g["loader"] for g in frame_result["groups"]],
                         ["yolo", "sam", "wd"])
        self.assertEqual(frame_result["counters"]["yolo_inference"], 2)
        self.assertEqual(frame_result["counters"]["sam_inference"], 4)
        self.assertEqual(frame_result["counters"]["wd_inference"], 6)

        maximum_diff = 0.0
        numeric_count = 0
        for frame_payload, staged_payload in zip(frame_payloads, staged_payloads):
            # Raw scores in full image and regions (tolerance <= 1e-5).
            diff, count = assert_close(frame_payload["full_image"],
                                       staged_payload["full_image"],
                                       tolerance=1e-5, path="full_image")
            maximum_diff, numeric_count = max(maximum_diff, diff), numeric_count + count
            diff, count = assert_close(frame_payload["detectors"],
                                       staged_payload["detectors"],
                                       tolerance=1e-5, path="detectors")
            maximum_diff, numeric_count = max(maximum_diff, diff), numeric_count + count
            # Geometry/view/tags/owners/masks outside raw score leaves.
            assert_close(strip_store_refs(frame_payload["detectors"]),
                         strip_store_refs(staged_payload["detectors"]),
                         tolerance=1e-5, path="detectors.structure")
            self.assertEqual(frame_payload["image_size"], staged_payload["image_size"])
            self.assertEqual(base64.b64decode(frame_payload["image_png"]),
                             base64.b64decode(staged_payload["image_png"]))
            self.assertEqual(frame_payload["source_settings"],
                             staged_payload["source_settings"])
            for source, rows in frame_payload["detectors"].items():
                staged_rows = staged_payload["detectors"][source]
                self.assertEqual(len(rows), len(staged_rows))
                for row, staged_row in zip(rows, staged_rows):
                    if "mask_png" in row:
                        self.assertEqual(row["mask_sha256"], staged_row["mask_sha256"])
                        self.assertEqual(base64.b64decode(row["mask_png"]),
                                         base64.b64decode(staged_row["mask_png"]))
                        self.assertEqual(row["view"], staged_row["view"])
                    if source == "empty":
                        self.assertEqual(rows, [])
                    if source == "body":
                        self.assertIn("bbox", row)
                        self.assertEqual(row["view"], staged_row["view"])
            for key in ("full_image", "detectors", "merged_tags", "decisions",
                        "source_settings"):
                assert_close(strip_store_refs(final_filtered["frame"][0][key]),
                             strip_store_refs(final_filtered["staged_cpu"][0][key]),
                             tolerance=1e-5, path=f"filtered.{key}")
            assert_close(
                {k: v for k, v in final_filtered["frame"][0]["settings"].items()
                 if k != "options"},
                {k: v for k, v in final_filtered["staged_cpu"][0]["settings"].items()
                 if k != "options"},
                tolerance=1e-5, path="filtered.settings")
            assert_close(final_filtered["frame"][0]["settings"]["options"],
                         final_filtered["staged_cpu"][0]["settings"]["options"],
                         tolerance=1e-5, path="filtered.settings.options")

        # Owner binding and rule effects are identical on both schedules.
        for label in ("frame", "staged_cpu"):
            filtered = final_filtered[label][0]
            merged = filtered["merged_tags"]
            self.assertEqual(merged["provenance"]["bright"]["source"], "body:0")
            self.assertEqual(merged["provenance"]["body_mark"]["source"], "manual_rule")
            self.assertEqual(merged["provenance"]["body_mark"]["region_source"], "body:0")
            self.assertEqual(merged["provenance"]["eye_mark"]["source"], "manual_rule")
            self.assertEqual(merged["provenance"]["eye_mark"]["region_source"],
                             "sam_eyes:0")
            self.assertAlmostEqual(merged["general"]["body_mark"], 0.8)
            self.assertAlmostEqual(merged["general"]["eye_mark"], 0.9)
            bright = [d for d in filtered["decisions"]
                      if d["tag"] == "bright" and d["category"] == "general"]
            self.assertTrue(any(d["source"] == "full" and d["status"] == "rejected"
                                and d["reason"] == "owned_by_other_sources"
                                for d in bright), bright)
            self.assertTrue(any(d["source"] == "body" and d["status"] == "accepted"
                                and d["reason"] == "merged" for d in bright), bright)
            dark_full = [d for d in filtered["decisions"]
                         if d["tag"] == "dark" and d["source"] == "full"]
            self.assertTrue(dark_full and all(
                d["status"] == "rejected" and d["reason"] == "remove_from_full"
                for d in dark_full), dark_full)
            self.assertEqual(filtered["detectors"]["empty"], [])
            self.assertTrue(filtered["detectors"]["sam_eyes"])
        self.assertLessEqual(maximum_diff, 1e-5)

    def test_frame_vs_staged_legacy_sam_export_parity(self):
        from Scripts import tagger_resources
        from Scripts.main import _BatchResources, BatchTagging
        from Scripts.region_export import load_region_record, saved_region_input
        from Scripts.region_tagging import RegionTagger, retag_saved_region
        from Scripts.tagger_resources import load_tagger_metadata

        labels, transform, _ = load_tagger_metadata(
            self.repo, self.root / "models" / "taggers", allow_download=False,
            local_path=self.wd_folder)
        legacy_model = load_tiny_model(self.wd_folder)
        detectors = load_detectors_config(self.detectors_file)
        import torch

        class FakeYolo:
            def to(self, _):
                return self

            def __call__(self, image, **kwargs):
                width, height = image.size
                box = type("Box", (), {
                    "xyxy": torch.tensor([[1.0, 1.0, float(width - 1),
                                           float(height - 1)]])})()
                return [type("Result", (), {"boxes": [box]})()]

        resources = lambda *a, **k: _BatchResources(
            legacy_model, transform, labels, list(load_detectors_config(
                self.detectors_file)), {d.model_path: FakeYolo() for d in detectors})
        factory = fake_worker_factory()
        with patch("Scripts.main._load_batch_resources", resources), \
             patch("Scripts.sam_pipeline.SamWorker", factory), \
             patch("sys.stdout", new_callable=io.StringIO):
            legacy_detailed, legacy_merged = BatchTagging(replace(
                self.options, schedule="frame",
                regions_output_dir=self.root / "runs_legacy"))

        # The legacy frame run has no persistent store; the staged run gets a
        # cold store inside the dataset directory.  Image paths stay identical
        # so the exported records can be compared field-for-field.
        self.assertFalse((self.dataset / ".wdv3").exists())
        staged_options = replace(
            self.options, regions_output_dir=self.root / "runs_staged")
        runtime = api.runtime_module()
        FixtureSamWorker = fake_sam_worker_class()

        def in_process(runner, request):
            return runtime.run_group_request(
                request, store=runner.store, hooks={"yolo": yolo_hook})

        with patch("Scripts.sam3_adapter.SamWorker", FixtureSamWorker), \
             patch.object(runtime.SeriesRunner, "_run_group", in_process), \
             patch.object(tagger_resources, "load_tagger",
                          side_effect=AssertionError("staged used legacy load_tagger")), \
             patch.object(tagger_resources, "load_network",
                          side_effect=AssertionError("staged used copying load_network")), \
             patch("sys.stdout", new_callable=io.StringIO):
            staged_detailed, staged_merged = BatchTagging(staged_options)
        self.assertTrue((self.dataset / ".wdv3").exists())
        self.assertEqual(len(legacy_detailed), len(staged_detailed))
        self.assertEqual(len(staged_detailed), 2)
        legacy_by_id = {row["image_id"]: row for row in legacy_detailed}
        staged_by_id = {row["image_id"]: row for row in staged_detailed}
        self.assertEqual(set(legacy_by_id), set(staged_by_id))
        legacy_merged = {row["image_path"]: row for row in legacy_merged}
        staged_merged = {row["image_path"]: row for row in staged_merged}
        tagger = RegionTagger(legacy_model, transform, labels, torch.device("cpu"))
        for image_id, legacy in legacy_by_id.items():
            staged = staged_by_id[image_id]
            assert_close(
                {k: v for k, v in legacy.items()
                 if k not in ("export_root", "tagging_fingerprint")},
                {k: v for k, v in staged.items()
                 if k not in ("export_root", "tagging_fingerprint")},
                tolerance=1e-5, path=f"detail {image_id}")
            assert_close(legacy_merged[legacy["image_path"]],
                         staged_merged[staged["image_path"]],
                         tolerance=1e-5, path=f"merged {image_id}")
            self.assertEqual(len(legacy["tagging_fingerprint"]), 64)
            self.assertEqual(len(staged["tagging_fingerprint"]), 64)
            self.assertEqual(staged["detectors"]["body"][0]["provenance"]["body_mark"],
                             {"source": "manual_rule", "assigned_score": 0.8})
            self.assertEqual(
                staged_merged[staged["image_path"]]["merged_tags"]["provenance"]
                ["bright"]["source"], "body:0")
            self.assertEqual(
                staged_merged[staged["image_path"]]["merged_tags"]["provenance"]
                ["eye_mark"]["region_source"], "sam_eyes:0")
            legacy_export = Path(legacy["export_root"])
            staged_export = Path(staged["export_root"])
            legacy_record = load_region_record(legacy_export, image_id)
            staged_record = load_region_record(staged_export, image_id)
            assert_close(
                {k: v for k, v in legacy_record["detailed"].items()
                 if k not in ("export_root", "tagging_fingerprint")},
                {k: v for k, v in staged_record["detailed"].items()
                 if k not in ("export_root", "tagging_fingerprint")},
                tolerance=1e-5, path=f"record.detailed {image_id}")
            assert_close(legacy_record["orientation"], staged_record["orientation"])
            assert_close(legacy_record["merged"], staged_record["merged"],
                         tolerance=1e-5, path=f"record.merged {image_id}")
            self.assertEqual(legacy_record["canonical_sha256"],
                             staged_record["canonical_sha256"])
            self.assertEqual(
                (legacy_export / legacy["canonical_path"]).read_bytes(),
                (staged_export / staged["canonical_path"]).read_bytes())
            for name, rows in legacy_record["detailed"]["detectors"].items():
                for region, staged_region in zip(
                        rows, staged_record["detailed"]["detectors"][name]):
                    if "mask_path" in region["geometry"]:
                        self.assertEqual(
                            (legacy_export / region["geometry"]["mask_path"]).read_bytes(),
                            (staged_export / staged_region["geometry"]["mask_path"]).read_bytes())
            region = staged_record["detailed"]["detectors"]["sam_eyes"][0]
            crop, meta = saved_region_input(staged_export, image_id, "sam_eyes",
                                            0, RegionViewConfig("mask"))
            with crop:
                self.assertEqual(meta["fingerprint"], region["view"]["fingerprint"])
            retagged = retag_saved_region(
                staged_export, image_id, "sam_eyes", 0,
                RegionViewConfig("bbox", "px", 2), tagger)
            self.assertEqual(retagged["geometry"], region["geometry"])
            manifest = json.loads((staged_export / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["sources"],
                             json.loads((legacy_export / "manifest.json").read_text())
                             ["sources"])


class FailureAndSelectiveCropTests(ParityFixture):
    def setUp(self):
        super().setUp()
        # Two frames are enough for failure/resume and selective crop checks.
        self.failure_dataset = self.root / "failure-frames"
        self.image_paths = write_images(self.failure_dataset, [
            ("frame-1.png", "red", (12, 10), ("white", (2, 2, 6, 5))),
            ("frame-2.png", "green", (12, 10), ("black", (4, 3, 9, 7))),
        ])
        self.frames = [
            {"id": path.name, "relative_path": path.name,
             "image_sha256": file_digest(path)} for path in self.image_paths
        ]
        self.store = ArtifactStore(self.failure_dataset, self.root / "failure-store")

    def failure_runner(self, log_path, *, fail, limits=None):
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["WDV3_PARITY_EVENT_LOG"] = str(log_path)
        env["WDV3_PARITY_SAM_FAIL"] = "1" if fail else "0"
        return api.runtime_module().SeriesRunner(
            self.store,
            {"default": {
                "inference": self.failure_inference(),
                "options": {"schedule": "staged_cpu", "low_memory_mode": True,
                            "general_threshold": 0.35, "character_threshold": 0.75,
                            "region_batch_size": 2}}},
            python=sys.executable, worker_module="audit.test_low_ram_parity",
            cwd=str(ROOT), env=env, timeout=30,
            limits=limits or LowRamLimits(reserve_mib=0, tree_limit_mib=2048,
                                          poll_seconds=0.02),
            temp_root=str(self.root))

    def failure_inference(self):
        return {
            "schema_version": 1,
            "wd": {"identity": {"weights_sha256": "wd-parity-v1"}},
            "sources": [
                {"kind": "yolo", "name": "body", "confidence": 0.3, "classes": [0],
                 "model": {"identity": {"weights_sha256": "yolo-parity-v1"}}},
                {"kind": "sam", "name": "ornament", "source_id": "ornament",
                 "prompt": "ornament", "confidence": 0.5, "mask_threshold": 0.5,
                 "min_mask_area_px": 1, "max_regions": 4, "view_mode": "bbox",
                 "padding_unit": "px", "padding_px": 0,
                 "background_rgb": [255, 255, 255], "rules": {},
                 "model": {"identity": {"weights_sha256": "sam-parity-v1"},
                           "settings": {"checkpoint": str(self.sam_folder),
                                        "device": "cpu", "backend": "transformers",
                                        "allow_download": False, "model_id": None,
                                        "revision": None},
                           "compute": {"device": "cpu"}}},
            ],
        }

    @staticmethod
    def read_events(path):
        if not Path(path).exists():
            return []
        return [json.loads(line) for line in Path(path).read_text(
            encoding="utf-8").splitlines() if line.strip()]

    def test_yolo_succeeds_sam_failure_diagnostic_and_resume_without_yolo_repeat(self):
        from Scripts.persistent_evidence import load_evidence

        first_log = self.root / "events-first.jsonl"
        runner = self.failure_runner(first_log, fail=True)
        plan = runner.plan(self.frames, mode="reuse")
        self.assertEqual([group["loader"] for group in plan["groups"]],
                         ["yolo", "sam", "wd"])
        yolo_keys = [a["computation_key"] for a in plan["actions"]
                     if a["stage"] == "yolo_geometry"]
        sam_keys = [a["computation_key"] for a in plan["actions"]
                    if a["stage"] == "sam_geometry"]
        self.assertEqual(len(yolo_keys), 2)
        self.assertEqual(len(sam_keys), 2)
        failed = runner.run(self.frames, mode="reuse", assemble=True)
        self.assertFalse(failed["complete"])
        self.assertTrue(failed["issues"])
        self.assertEqual([group["loader"] for group in failed["groups"]],
                         ["yolo", "sam"])
        yolo_report = failed["groups"][0]["report"]
        self.assertTrue(yolo_report["complete"], yolo_report)
        sam_group = failed["groups"][1]
        sam_report = sam_group["report"]
        self.assertFalse(sam_report["complete"])
        self.assertFalse(sam_report["ok"])
        self.assertEqual(sam_report["status"], "failed")
        self.assertTrue(sam_report.get("failure"))
        self.assertTrue(sam_report.get("diagnosis"))
        failed_actions = [row for row in sam_report["actions"]
                          if row.get("status") == "failed"]
        self.assertEqual(len(failed_actions), 2)
        self.assertTrue(all(row["reason"] == "SamWorkerError" for row in failed_actions))
        self.assertTrue(any("memory allocation" in row["detail"].lower()
                            or "out of memory" in row["detail"].lower()
                            for row in failed_actions), failed_actions)
        issue = next(issue for issue in failed["issues"]
                     if issue.get("group_id") == sam_group["group_id"])
        self.assertIn("failure", issue)
        self.assertTrue(issue["actions"])
        self.assertTrue(any("memory allocation" in row["detail"].lower()
                            or "out of memory" in row["detail"].lower()
                            for row in issue["actions"]), issue)
        # The failure is not persisted as an empty SAM detector/geometry.
        for key in sam_keys:
            self.assertEqual(self.store.lookup(key)["status"], "missing")
        self.assertTrue(all(row is None for frame in failed["evidence"].values()
                            for row in frame.values()))
        yolo_refs = {key: self.store.lookup(key)["artifact_id"] for key in yolo_keys}
        for key in yolo_keys:
            hit = self.store.lookup(key)
            self.assertEqual(hit["status"], "reused")
            payload = self.store.load(hit["artifact_id"])["payload"]
            self.assertEqual(len(payload["regions"]), 1)
        events = self.read_events(first_log)
        self.assertEqual(sum(row["event"] == "yolo" for row in events), 2)
        self.assertEqual(sum(row["event"] == "sam" for row in events), 0)
        self.assertFalse(any(event["event"] == "wd" for event in events))

        resume_log = self.root / "events-resume.jsonl"
        resumed = self.failure_runner(resume_log, fail=False)
        resumed_plan = resumed.plan(self.frames, mode="reuse")
        self.assertEqual([group["loader"] for group in resumed_plan["groups"]],
                         ["sam", "wd"])
        self.assertTrue(all(action["status"] == "reused" for action in
                            resumed_plan["actions"] if action["stage"] == "yolo_geometry"))
        complete = resumed.run(self.frames, mode="reuse", assemble=True)
        self.assertTrue(complete["complete"], complete["issues"])
        self.assertEqual(complete["issues"], [])
        self.assertEqual([group["loader"] for group in complete["groups"]],
                         ["sam", "wd"])
        self.assertEqual(complete["counters"]["yolo_inference"], 0)
        self.assertEqual(complete["counters"]["sam_inference"], 2)
        self.assertEqual(complete["counters"]["wd_inference"], 6)
        resume_events = self.read_events(resume_log)
        self.assertFalse(any(event["event"] == "yolo" for event in resume_events))
        self.assertTrue(any(event["event"] == "wd" for event in resume_events))
        for key in yolo_keys:
            self.assertEqual(self.store.lookup(key)["artifact_id"], yolo_refs[key])
        for key in sam_keys:
            hit = self.store.lookup(key)
            self.assertEqual(hit["status"], "reused")
            payload = self.store.load(hit["artifact_id"])["payload"]
            self.assertEqual(len(payload["regions"]), 1)
            self.assertTrue(payload["regions"][0]["mask_blob"])
        for frame in self.frames:
            ref = complete["evidence"][frame["id"]]["default"]
            self.assertTrue(ref)
            data = load_evidence(self.store, ref).data()["frames"][0]
            self.assertIn("ornament", data["detectors"])
            self.assertEqual(len(data["detectors"]["body"]), 1)
            self.assertEqual(len(data["detectors"]["ornament"]), 1)

    def test_new_crop_is_recomputed_selectively_without_repeating_full_or_geometry(self):
        calls = {"wd": 0, "wd_images": 0, "yolo": 0}

        def wd(images):
            calls["wd"] += 1
            calls["wd_images"] += len(images)
            rows = []
            for image in images:
                pixel = image.resize((1, 1)).getpixel((0, 0))
                parity = sum(pixel) % 2
                rows.append({
                    "general": {"bright": 0.8 if parity == 0 else 0.2,
                                "dark": 0.2 if parity == 0 else 0.8,
                                "ribbon": 0.4},
                    "character": {}, "ratings": {"safe": 0.9},
                })
            return rows

        def yolo(image, source):
            calls["yolo"] += 1
            return yolo_hook(image, source)

        inference = {
            "schema_version": 1,
            "wd": {"identity": {"weights_sha256": "wd-parity-v1"}},
            "sources": [{"kind": "yolo", "name": "body", "confidence": 0.3,
                         "classes": [0], "rules": {},
                         "model": {"identity": {"weights_sha256": "yolo-parity-v1"}}}],
        }
        options = {"schedule": "staged_cpu", "low_memory_mode": True,
                   "general_threshold": 0.35, "character_threshold": 0.75,
                   "region_batch_size": 2}
        runner = api.runtime_module().SeriesRunner(
            self.store, {"base": {"inference": inference, "options": options}},
            hooks={"wd": wd, "yolo": yolo})
        first = runner.run(self.frames, mode="reuse", assemble=True)
        self.assertTrue(first["complete"], first["issues"])
        self.assertEqual(calls, {"wd": 4, "wd_images": 4, "yolo": 2})
        base_actions = {action["stage"]: [] for action in first["plan"]["actions"]}
        for action in first["plan"]["actions"]:
            base_actions[action["stage"]].append(action)
        old_crop_keys = {action["computation_key"] for action in base_actions["wd_crop"]}
        old_crop_refs = {key: self.store.lookup(key)["artifact_id"]
                         for key in old_crop_keys}
        full_refs = {action["computation_key"]: action["artifact_id"]
                     for action in base_actions["wd_full"]}
        yolo_refs = {action["computation_key"]: action["artifact_id"]
                     for action in base_actions["yolo_geometry"]}
        self.assertEqual(len(old_crop_keys), 2)

        new_inference = deepcopy(inference)
        new_inference["sources"][0]["rules"] = {"wd_view": {
            "schema_version": 1, "edge_policy": "redistribute",
            "padding_unit": "px", "padding_value": 2,
            "background_rgb": [255, 255, 255]}}
        calls.update(wd=0, wd_images=0, yolo=0)
        changed = api.runtime_module().SeriesRunner(
            self.store, {"padded": {"inference": new_inference, "options": options}},
            hooks={"wd": wd, "yolo": yolo})
        plan = changed.plan(self.frames, mode="reuse")
        self.assertEqual([group["loader"] for group in plan["groups"]], ["wd"])
        new_crop_keys = {action["computation_key"] for action in plan["actions"]
                         if action["stage"] == "wd_crop"}
        self.assertEqual(len(new_crop_keys), 2)
        self.assertTrue(new_crop_keys.isdisjoint(old_crop_keys))
        self.assertTrue(all(action["status"] == "reused" for action in plan["actions"]
                            if action["stage"] in ("yolo_geometry", "wd_full")))
        self.assertEqual(set(plan["groups"][0]["keys"]), new_crop_keys)
        second = changed.run(self.frames, mode="reuse", assemble=True)
        self.assertTrue(second["complete"], second["issues"])
        self.assertEqual(calls, {"wd": 2, "wd_images": 2, "yolo": 0})
        self.assertEqual(second["counters"]["yolo_inference"], 0)
        self.assertEqual(second["counters"]["wd_inference"], 2)
        self.assertEqual([group["loader"] for group in second["groups"]], ["wd"])
        self.assertEqual(set(second["groups"][0]["keys"]), new_crop_keys)
        for key, artifact_id in {**old_crop_refs, **full_refs, **yolo_refs}.items():
            self.assertEqual(self.store.lookup(key)["artifact_id"], artifact_id)
        from Scripts.persistent_evidence import load_evidence

        for key in new_crop_keys:
            self.assertEqual(self.store.lookup(key)["status"], "reused")
        for frame in self.frames:
            first_frame = load_evidence(
                self.store, first["evidence"][frame["id"]]["base"]
            ).data()["frames"][0]
            second_frame = load_evidence(
                self.store, second["evidence"][frame["id"]]["padded"]
            ).data()["frames"][0]
            old_view = first_frame["detectors"]["body"][0]["view"]
            new_view = second_frame["detectors"]["body"][0]["view"]
            self.assertEqual(new_view["edge_policy"], "redistribute")
            self.assertEqual(new_view["padding_value"], 2)
            self.assertNotEqual(old_view["fingerprint"], new_view["fingerprint"])
            self.assertNotEqual(old_view["crop_bbox"], new_view["crop_bbox"])
        # A repeated run of the new crop is a zero-call cache hit.
        calls.update(wd=0, wd_images=0, yolo=0)
        cached = changed.run(self.frames, mode="reuse", assemble=True)
        self.assertTrue(cached["complete"], cached["issues"])
        self.assertEqual(calls, {"wd": 0, "wd_images": 0, "yolo": 0})
        self.assertEqual(cached["groups"], [])


if __name__ == "__main__":
    if len(sys.argv) >= 2 and Path(sys.argv[1]).name == "request.json":
        raise SystemExit(_worker_main(sys.argv[1]))
    unittest.main()

"""Acceptance tests for task 3.1: real low-RAM worker loader, SAM export, queue."""

from dataclasses import replace
import inspect
import io
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from audit.test_optimizer_data import png
from manager import optimizer_data as data
from manager.catalog import Catalog
from manager.optimizer_queue import LocalWorker, OptimizerQueue
from manager.optimizer_store import OptimizerStore
from Scripts import workflow_api as api
from Scripts.artifact_store import ArtifactStore
from Scripts.configs import ScriptOptions
from Scripts.inference_plan import file_digest


def write_tiny_wd(root, *, repo="animetimm/fixture.dbv4-tiny", tags=("bright", "dark")):
    """Create a real tiny timm local-dir bundle without downloading weights."""
    import timm
    from safetensors.torch import save_file

    folder = root / "models" / "taggers" / Path(*repo.split("/"))
    folder.mkdir(parents=True, exist_ok=True)
    total = len(tags) + 1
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


def tiny_wd_files(folder):
    names = ("model.safetensors", "config.json", "selected_tags.csv", "preprocess.json")
    files = {name: str(folder / name) for name in names}
    files["weights"] = files.pop("model.safetensors")
    return files


def write_tiny_sam_folder(root):
    folder = root / "sam" / "ok"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.safetensors").write_bytes(b"fixture SAM weights: fake worker only")
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "processor_config.json").write_text("{}", encoding="utf-8")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    return folder


def load_legacy_tiny_model(folder):
    import timm
    from safetensors.torch import load_file

    model = timm.create_model(f"local-dir:{folder}", pretrained=False).eval()
    model.load_state_dict(load_file(folder / "model.safetensors"))
    return model


class RealLowRamWorkerLoaderTests(unittest.TestCase):
    """Exercise real _wd_scores/load_tagger paths through a real group request."""

    def setUp(self):
        self.temp = TemporaryDirectory(dir="temp")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()
        for name, color in (("frame-1.png", "white"), ("frame-2.png", "black")):
            with Image.new("RGB", (12, 10), color) as image:
                image.save(self.dataset / name)
        self.repo = "animetimm/fixture.dbv4-tiny"
        self.folder = write_tiny_wd(self.root, repo=self.repo)
        self.inference = {
            "schema_version": 1,
            "wd": {"model_id": self.repo, "local_path": str(self.folder),
                   "compute": {"device": "cpu"}, "files": tiny_wd_files(self.folder)},
            "sources": [],
        }
        self.frames = [
            {"id": name, "relative_path": name,
             "image_sha256": file_digest(self.dataset / name)}
            for name in ("frame-1.png", "frame-2.png")
        ]

    def run_series(self, store, options, *, runner_options=None):
        runtime = api.runtime_module()
        requests = []
        runner = runtime.SeriesRunner(
            store,
            {"default": {"inference": self.inference, "options": options}},
            options=runner_options,
            group_runner=lambda request: (
                requests.append(request),
                runtime.run_group_request(request, store=store, hooks=None))[1],
        )
        result = runner.run(self.frames, mode="reuse", assemble=True)
        return result, requests

    def full_scores(self, store, result):
        from Scripts.persistent_evidence import load_evidence

        scores = {}
        for frame in self.frames:
            ref = result["evidence"][frame["id"]]["default"]
            scores[frame["id"]] = load_evidence(store, ref).data()["frames"][0]["full_image"]
        return scores

    def test_staged_group_uses_explicit_low_ram_loader_and_never_copies(self):
        store = ArtifactStore(self.dataset, self.root / "staged-store")
        from Scripts import tagger_resources

        real_low = tagger_resources.load_tagger_low_ram
        calls = []

        def spy_low(*args, **kwargs):
            calls.append((args, kwargs))
            return real_low(*args, **kwargs)

        with patch.object(tagger_resources, "load_tagger",
                          side_effect=AssertionError("legacy copying load_tagger used")), \
             patch.object(tagger_resources, "load_network",
                          side_effect=AssertionError("legacy copying load_network used")), \
             patch.object(tagger_resources, "load_tagger_low_ram", side_effect=spy_low):
            result, requests = self.run_series(store, {
                "schedule": "staged_cpu", "low_memory_mode": True,
                "general_threshold": 0.35, "character_threshold": 0.75,
                "region_batch_size": 2,
            })
        self.assertTrue(result["complete"], result["issues"])
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["options"]["schedule"], "staged_cpu")
        self.assertEqual(len(calls), 1)
        self.assertNotIn("backend", calls[0][1])
        self.assertEqual(result["counters"]["wd_load"], 1)
        self.assertEqual(result["counters"]["wd_inference"], 2)
        staged_scores = self.full_scores(store, result)
        for row in staged_scores.values():
            self.assertEqual(set(row["general"]), {"bright", "dark"})
            self.assertEqual(set(row["ratings"]), {"safe"})
            self.assertEqual(row["character"], {})

        # Full cache: no group request and no loader call at all.
        with patch.object(tagger_resources, "load_tagger_low_ram",
                          side_effect=AssertionError("loader called on full cache")), \
             patch.object(tagger_resources, "load_tagger",
                          side_effect=AssertionError("legacy loader called on full cache")):
            cached, cached_requests = self.run_series(store, {
                "schedule": "staged_cpu", "low_memory_mode": True,
                "general_threshold": 0.35, "character_threshold": 0.75,
            })
        self.assertTrue(cached["complete"], cached["issues"])
        self.assertEqual(cached_requests, [])
        self.assertEqual(self.full_scores(store, cached), staged_scores)

        # A fresh store with schedule=frame still uses the legacy loader and
        # gives matching scores on the same tiny model.
        frame_store = ArtifactStore(self.dataset, self.root / "frame-store")
        real_legacy = tagger_resources.load_tagger
        legacy_calls = []

        def spy_legacy(*args, **kwargs):
            legacy_calls.append((args, kwargs))
            return real_legacy(*args, **kwargs)

        with patch.object(tagger_resources, "load_tagger", side_effect=spy_legacy), \
             patch.object(tagger_resources, "load_tagger_low_ram",
                          side_effect=AssertionError("low-RAM loader used for frame schedule")):
            frame_result, frame_requests = self.run_series(frame_store, {
                "schedule": "frame", "general_threshold": 0.35,
                "character_threshold": 0.75, "region_batch_size": 2,
            })
        self.assertTrue(frame_result["complete"], frame_result["issues"])
        self.assertEqual(frame_requests[0]["options"].get("schedule", "frame"), "frame")
        self.assertEqual(len(legacy_calls), 1)
        self.assertEqual(frame_result["counters"]["wd_load"], 1)
        frame_scores = self.full_scores(frame_store, frame_result)
        for frame_id in staged_scores:
            for category in ("general", "character", "ratings"):
                self.assertEqual(set(staged_scores[frame_id][category]),
                                 set(frame_scores[frame_id][category]))
                for tag, value in staged_scores[frame_id][category].items():
                    self.assertAlmostEqual(value, frame_scores[frame_id][category][tag],
                                           places=6)

    def test_load_tagger_low_ram_refuses_missing_backend_without_client_override(self):
        from Scripts import tagger_resources

        self.assertNotIn("backend",
                         inspect.signature(tagger_resources.load_tagger_low_ram).parameters)

        def old_reader(filename, device="cpu"):
            raise AssertionError("load_file must not be called without backend support")

        with patch.object(tagger_resources.safetensors.torch, "load_file", new=old_reader), \
             patch.object(tagger_resources, "load_weight_state",
                          side_effect=AssertionError("weights must not be read")), \
             patch.object(tagger_resources.timm, "create_model",
                          side_effect=AssertionError("meta model must not be created")):
            with self.assertRaisesRegex(RuntimeError, "lacks the explicit"):
                tagger_resources.load_tagger_low_ram(
                    self.repo, self.root / "models" / "taggers",
                    allow_download=False, local_path=self.folder)


class StagedSamExportTests(unittest.TestCase):
    """Python BatchTagging with sam_config and staged_cpu writes a legacy-compatible export."""

    def setUp(self):
        self.temp = TemporaryDirectory(dir="temp")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / "dataset"
        self.images = self.dataset / "images"
        self.images.mkdir(parents=True)
        for directory, color, size in (("a", "white", (12, 8)), ("b", "black", (7, 11))):
            folder = self.images / directory
            folder.mkdir()
            with Image.new("RGB", size, color) as image:
                image.save(folder / "same.png")
            (folder / "same.txt").write_text("reference", encoding="utf-8")
        self.repo = "animetimm/fixture.dbv4-tiny"
        self.folder = write_tiny_wd(self.root, repo=self.repo, tags=("bright", "dark"))
        self.sam_folder = write_tiny_sam_folder(self.root)
        self.sam_config = self.root / "sam.json"
        self.sam_config.write_text(json.dumps({
            "schema_version": 1,
            "model": {"checkpoint": str(self.sam_folder), "backend": "transformers"},
            "sources": [
                {"source_id": "eyes", "name": "sam_eyes", "prompt": "eye",
                 "view_mode": "mask"},
                {"source_id": "none", "name": "empty", "prompt": "nothing",
                 "remove_tags_from_full": ["bright"]},
            ],
        }), encoding="utf-8")
        self.options = ScriptOptions(
            self.images, model=self.repo,
            model_folder=self.root / "models" / "taggers",
            sam_config=self.sam_config, sam_python=sys.executable, sam_batch_size=2,
            region_batch_size=2, regions_output_dir=self.root / "runs_legacy",
            detectors_config=self.root / "missing.json", recursive=True, save_txt=False,
            output_file=None, schedule="staged_cpu", low_memory_mode=True,
            cache_mode="reuse", cache_dataset_root=self.dataset, reserve_mib=0,
            tree_limit_mib=4000, poll_seconds=0.05,
        )
        from Scripts.tagger_resources import load_tagger_metadata

        self.labels, self.transform, _ = load_tagger_metadata(
            self.repo, self.root / "models" / "taggers", allow_download=False,
            local_path=self.folder)
        self.legacy_model = load_legacy_tiny_model(self.folder)

    def fake_worker(self, python, config, timeout=300.0, **kwargs):
        from Scripts.sam3_adapter import SamWorker

        kwargs["worker_path"] = Path(__file__).with_name("fake_sam_worker.py").resolve()
        return SamWorker(python, config, timeout=timeout, **kwargs)

    def legacy_batch(self):
        from Scripts.main import _BatchResources, BatchTagging

        def resources(*args, **kwargs):
            return _BatchResources(self.legacy_model, self.transform, self.labels, [], {})

        with patch("Scripts.main._load_batch_resources", resources), \
             patch("Scripts.sam_pipeline.SamWorker", self.fake_worker), \
             patch("sys.stdout", new_callable=io.StringIO):
            return BatchTagging(replace(self.options, schedule="frame"))

    def staged_batch(self, output_dir):
        from Scripts.main import BatchTagging
        from Scripts.sam3_adapter import SamWorker
        from Scripts import tagger_resources

        class FakeAwareWorker(SamWorker):
            def __init__(self, python, config, timeout=300.0, **kwargs):
                kwargs["worker_path"] = Path(__file__).with_name(
                    "fake_sam_worker.py").resolve()
                super().__init__(python, config, timeout=timeout, **kwargs)

        runtime = api.runtime_module()

        def run_in_process(runner, request):
            return runtime.run_group_request(request, store=runner.store, hooks=runner.hooks)

        options = replace(self.options, regions_output_dir=output_dir)
        with patch("Scripts.sam3_adapter.SamWorker", FakeAwareWorker), \
             patch.object(runtime.SeriesRunner, "_run_group", run_in_process), \
             patch.object(tagger_resources, "load_tagger",
                          side_effect=AssertionError("legacy copying load_tagger used")), \
             patch.object(tagger_resources, "load_network",
                          side_effect=AssertionError("legacy copying load_network used")), \
             patch("sys.stdout", new_callable=io.StringIO):
            return BatchTagging(options)

    def test_batchtagging_staged_sam_export_matches_legacy_record_masks_and_retag(self):
        import torch

        from Scripts.region_export import load_region_record, saved_region_input
        from Scripts.region_tagging import RegionTagger, retag_saved_region
        from Scripts.sam_config import RegionViewConfig

        legacy_detailed, legacy_merged = self.legacy_batch()
        legacy_by_id = {row["image_id"]: row for row in legacy_detailed}
        legacy_merged_by_path = {row["image_path"]: row for row in legacy_merged}
        staged_detailed, staged_merged = self.staged_batch(self.root / "runs_staged")
        self.assertEqual(len(staged_detailed), 2)
        staged_by_id = {row["image_id"]: row for row in staged_detailed}
        self.assertEqual(set(staged_by_id), set(legacy_by_id))
        staged_merged_by_path = {row["image_path"]: row for row in staged_merged}

        tagger = RegionTagger(self.legacy_model, self.transform, self.labels,
                              torch.device("cpu"))
        for image_id, legacy in legacy_by_id.items():
            staged = staged_by_id[image_id]
            self.assertEqual(
                {k: v for k, v in staged.items()
                 if k not in ("export_root", "tagging_fingerprint")},
                {k: v for k, v in legacy.items()
                 if k not in ("export_root", "tagging_fingerprint")})
            self.assertEqual(len(staged["tagging_fingerprint"]), 64)
            self.assertEqual(staged_merged_by_path[staged["image_path"]],
                             legacy_merged_by_path[legacy["image_path"]])
            staged_export = Path(staged["export_root"])
            legacy_export = Path(legacy["export_root"])
            staged_record = load_region_record(staged_export, image_id)
            legacy_record = load_region_record(legacy_export, image_id)
            self.assertEqual(
                {k: v for k, v in staged_record["detailed"].items()
                 if k not in ("export_root", "tagging_fingerprint")},
                {k: v for k, v in legacy_record["detailed"].items()
                 if k not in ("export_root", "tagging_fingerprint")})
            self.assertEqual(staged_record["orientation"], legacy_record["orientation"])
            self.assertEqual(staged_record["canonical_sha256"],
                             legacy_record["canonical_sha256"])
            self.assertEqual(staged_record["merged"], legacy_record["merged"])
            self.assertIn("sam_batch_metrics", staged_record["diagnostics"])
            self.assertEqual(
                (staged_export / staged["canonical_path"]).read_bytes(),
                (legacy_export / legacy["canonical_path"]).read_bytes())
            for name, rows in staged_record["detailed"]["detectors"].items():
                for region, legacy_region in zip(
                        rows, legacy_record["detailed"]["detectors"][name]):
                    if "mask_path" in region["geometry"]:
                        self.assertEqual(
                            (staged_export / region["geometry"]["mask_path"]).read_bytes(),
                            (legacy_export / legacy_region["geometry"]["mask_path"]).read_bytes())
            region = staged_record["detailed"]["detectors"]["sam_eyes"][0]
            view = RegionViewConfig("mask")
            staged_crop, staged_meta = saved_region_input(
                staged_export, image_id, "sam_eyes", 0, view)
            legacy_crop, legacy_meta = saved_region_input(
                legacy_export, image_id, "sam_eyes", 0, view)
            with staged_crop, legacy_crop:
                self.assertEqual(staged_meta, legacy_meta)
                self.assertEqual(staged_crop.tobytes(), legacy_crop.tobytes())
            self.assertEqual(staged_meta["fingerprint"], region["view"]["fingerprint"])
            original_mask = (staged_export / region["geometry"]["mask_path"]).read_bytes()
            retagged = retag_saved_region(
                staged_export, image_id, "sam_eyes", 0,
                RegionViewConfig("bbox", "px", 2), tagger)
            self.assertEqual(retagged["geometry"], region["geometry"])
            self.assertNotEqual(retagged["view"]["fingerprint"],
                                region["view"]["fingerprint"])
            self.assertEqual(
                (staged_export / region["geometry"]["mask_path"]).read_bytes(),
                original_mask)

        manifest = json.loads(
            (Path(staged_detailed[0]["export_root"]) / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(set(manifest["images"]), set(staged_by_id))
        self.assertFalse(list(
            (Path(staged_detailed[0]["export_root"]) / ".staging").iterdir()))

        moved = self.root / "moved_export"
        shutil.copytree(staged_detailed[0]["export_root"], moved)
        copied = load_region_record(moved, staged_detailed[0]["image_id"])
        self.assertEqual(copied["detailed"]["image_id"], staged_detailed[0]["image_id"])
        input_texts = [path.read_text() for path in self.images.rglob("*.txt")]
        self.assertEqual(input_texts, ["reference", "reference"])

        # The export is derived from persisted evidence and is stable on a full
        # cache; no SAM worker or model loader may run again.
        cached_detailed, cached_merged = self.staged_batch(
            self.root / "runs_staged_cached")
        cached_by_id = {row["image_id"]: row for row in cached_detailed}
        for image_id, row in staged_by_id.items():
            self.assertEqual(cached_by_id[image_id]["tagging_fingerprint"],
                             row["tagging_fingerprint"])
            self.assertEqual(cached_by_id[image_id]["detectors"], row["detectors"])
        self.assertEqual({row["image_path"]: row for row in cached_merged},
                         {row["image_path"]: row for row in staged_merged})


class OptimizerQueueStagedAdvanceTests(unittest.TestCase):
    """Real OptimizerQueue.advance checks for staged_cpu candidates."""

    def setUp(self):
        self.temp = TemporaryDirectory(dir="temp")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / "search"
        self.dataset.mkdir()
        self.catalog = Catalog(self.root / "manager")
        self.store = OptimizerStore(self.catalog)
        self.data = data.OptimizerData(self.catalog)
        with self.catalog.open(True) as db:
            db.executemany(
                "INSERT INTO optimizer_verified_pixels(image,pixel) VALUES(?,?)", [
                    (image, data.image_identity(png(color))["pixel_sha256"])
                    for color, image in enumerate(
                        sorted(data.REVEALED_PILOT_IMAGE_SHA256))])
        queued = []
        for color in (33, 34, 35, 36):
            raw = png(color)
            name = f"queue-frame-{color}.png"
            (self.dataset / name).write_bytes(raw)
            queued.append(dict(id=name,
                               image_sha256=data.image_identity(raw)["image_sha256"],
                               label_status="none"))
        self.split = self.data.seal_split(
            dict(schema_version=1, frames=queued),
            load_image=lambda frame: (self.dataset / frame).read_bytes())
        with self.catalog.open() as db:
            self.search = data.search_snapshot(db, self.split)
        self.search_ids = {frame["id"] for frame in self.search["frames"]}
        self.assertEqual(len(self.search_ids), 2)
        self.wd = write_tiny_wd(self.root, repo="animetimm/fixture.dbv4-tiny",
                                tags=("bright", "dark"))

    def change(self, value):
        return [{"op": "set_full_threshold", "category": "general", "value": value}]

    def run_record(self, **budget):
        from audit.test_optimizer_store import plan, versions

        payload = plan()
        payload["profile"]["tagger"] = {"model": "vit"}
        for detector in payload["profile"]["detectors"]:
            detector["enabled"] = False
        payload["snapshot"] = self.search
        payload["budget"].update(
            dict(max_candidates=4, max_attempts=4, max_seconds=200, max_cost=0))
        payload["budget"].update(budget)
        return self.store.create_run(
            payload, split_id=self.split, versions=versions())["id"]

    def staged_worker(self, **overrides):
        settings = dict(
            python=sys.executable, dataset_root=self.dataset,
            store_path=self.root / "artifacts", wd_models={"vit": self.wd},
            attempt_seconds=45, schedule="staged_cpu", low_memory_mode=True,
            reserve_mib=0, tree_limit_mib=4608, poll_seconds=0.1)
        settings.update(overrides)
        return LocalWorker(**settings)

    @staticmethod
    def write_receipt(directory, *, seconds=0.01):
        from Scripts.artifact_store import atomic_write
        from manager.optimizer_contract import canonical, digest

        request = json.loads((Path(directory) / "request.json").read_bytes())
        receipt = dict(
            schema_version=1, attempt=request["attempt"],
            request_digest=digest(request), complete=True, reason=None,
            detail=None, cost=0.0, seconds=seconds,
            report={"schema_version": 1, "schedule": "staged_cpu",
                    "complete": True, "issues": [],
                    "costs": {"model_calls": {}, "geometry_attempts": {}}})
        atomic_write(Path(directory) / "receipt.json",
                     canonical(receipt).encode("utf-8"))
        return 0

    @staticmethod
    def receipt(directory):
        return json.loads((Path(directory) / "receipt.json").read_bytes())

    def test_advance_real_staged_series_cache_recovery_and_usage(self):
        run = self.run_record()
        queue = OptimizerQueue(self.store, self.staged_worker())
        queue.enqueue(run, [self.change(0.41), self.change(0.42)])
        token_attempts = []
        real_launch = queue.worker.launch
        crashed = {"done": False}

        def launch(directory):
            token_attempts.append(Path(directory).name)
            code = real_launch(directory)
            if not crashed["done"]:
                crashed["done"] = True
                raise KeyboardInterrupt("simulated manager interruption after receipt")
            return code

        with patch.object(queue.worker, "launch", side_effect=launch):
            with self.assertRaises(KeyboardInterrupt):
                queue.advance(run)
            self.assertEqual(len(token_attempts), 1)
            self.assertTrue((queue.root / token_attempts[0] / "receipt.json").is_file())
            reconciled = queue.reconcile(run)
            self.assertEqual(reconciled["items"][0]["state"], "completed")
            self.assertEqual(reconciled["usage"]["attempts"], 1)
            self.assertGreater(reconciled["usage"]["seconds"], 0)
            first_seconds = reconciled["usage"]["seconds"]
            result = queue.advance(run)
        self.assertEqual(len(token_attempts), 2)
        self.assertTrue(result["complete"], result)
        self.assertEqual(result["reason"], "complete")
        self.assertEqual([row["state"] for row in result["items"]],
                         ["completed", "completed"])
        self.assertEqual(result["usage"]["attempts"], 2)
        self.assertEqual(result["usage"]["reserved_seconds"], 0)
        self.assertGreater(result["usage"]["seconds"], first_seconds)
        self.assertEqual(len(result["history"]), 2)
        self.assertEqual([row["state"] for row in result["history"]],
                         ["completed", "completed"])

        first_attempt = result["items"][0]["attempt"]
        second_attempt = result["items"][1]["attempt"]
        first_receipt = self.receipt(queue.root / first_attempt)
        second_receipt = self.receipt(queue.root / second_attempt)
        self.assertIsNone(first_receipt["reason"])
        self.assertIsNone(second_receipt["reason"])
        first_report = first_receipt["report"]
        second_report = second_receipt["report"]
        self.assertEqual(first_report["schedule"], "staged_cpu")
        self.assertEqual(second_report["schedule"], "staged_cpu")
        self.assertEqual(first_report["costs"]["model_calls"]["wd_load"], 1)
        self.assertEqual(first_report["costs"]["model_calls"]["wd_inference"], 2)
        self.assertEqual(second_report["costs"]["model_calls"],
                         {key: 0 for key in first_report["costs"]["model_calls"]})
        self.assertEqual(second_report["series"]["groups"], [])
        self.assertEqual(set(first_report["frames"]), self.search_ids)
        self.assertEqual(set(second_report["frames"]), self.search_ids)
        self.assertEqual(result["items"][1]["summary"]["model_calls"]["wd_inference"], 0)

        # Interruption before any receipt is fenced/reconciled and retried once;
        # completed stage artifacts from the series remain reusable and are not
        # charged twice.
        run_later = self.run_record()
        queue.enqueue(run_later, [self.change(0.43)])
        started_dir = {"path": None}

        def interrupted(directory):
            from Scripts.artifact_store import atomic_write

            started_dir["path"] = Path(directory)
            atomic_write(Path(directory) / "started", b"2147483647")
            return 124

        with patch.object(queue.worker, "launch", side_effect=interrupted):
            unknown = queue.advance(run_later)
        self.assertEqual(unknown["reason"], "needs_reconciliation")
        self.assertEqual(unknown["items"][0]["attempt_status"], "unknown")
        recovered = queue.reconcile(run_later)
        self.assertEqual(recovered["items"][0]["state"], "pending")
        self.assertEqual(recovered["history"][-1]["state"], "stopped")
        self.assertTrue((started_dir["path"] / "cancelled").is_file())
        calls_done = []

        def complete_cached(directory):
            request = json.loads((Path(directory) / "request.json").read_bytes())
            self.assertEqual(request["settings"]["schedule"], "staged_cpu")
            calls_done.append(Path(directory).name)
            return self.write_receipt(directory, seconds=0.02)

        with patch.object(queue.worker, "launch", side_effect=complete_cached):
            finished = queue.advance(run_later)
        self.assertTrue(finished["complete"], finished)
        self.assertEqual(len(calls_done), 1)
        self.assertEqual(finished["usage"]["attempts"], 2)
        self.assertEqual([row["state"] for row in finished["history"]],
                         ["stopped", "completed"])
        self.assertEqual(finished["items"][0]["summary"]["model_calls"], {})

    def test_advance_staged_budget_and_closed_selection(self):
        run_budget = self.run_record(max_attempts=1)
        queue = OptimizerQueue(self.store, self.staged_worker())
        queue.enqueue(run_budget, [self.change(0.46), self.change(0.47)])
        requests = []

        def fake_receipt(directory):
            request = json.loads((Path(directory) / "request.json").read_bytes())
            requests.append(request)
            return self.write_receipt(directory)

        with patch.object(queue.worker, "launch", side_effect=fake_receipt) as launch:
            budget_result = queue.advance(run_budget)
        self.assertEqual(budget_result["reason"], "attempt_budget")
        launch.assert_called_once()
        self.assertEqual(budget_result["usage"]["attempts"], 1)
        self.assertEqual(len(budget_result["history"]), 1)
        self.assertEqual(budget_result["items"][0]["state"], "completed")
        self.assertEqual(budget_result["items"][1]["state"], "pending")
        self.assertEqual(requests[0]["settings"]["schedule"], "staged_cpu")
        self.assertEqual(requests[0]["settings"]["reserve_mib"], 0)

        limited = self.run_record(max_candidates=1)
        with self.assertRaises(ValueError):
            queue.enqueue(limited, [self.change(0.48), self.change(0.49)])

        # Closed selection is rejected at enqueue and reveal after enqueue
        # blocks both queue advance and the staged worker's own recheck.
        run = self.run_record()
        with self.catalog.open() as db:
            closed = db.execute(
                "SELECT ref FROM optimizer_split_frames WHERE part='closed'"
            ).fetchone()["ref"]
        with self.assertRaises(data.AccessDenied):
            queue.enqueue(run, [[{"op": "set_sam_query", "detector": "ribbon_sam",
                                  "prompt": closed}]])
        queue.enqueue(run, [self.change(0.52)])
        reason, request = queue._prepare(run)
        self.assertEqual(reason, "dispatch")
        from Scripts import optimizer_queue_worker as worker_module
        from manager.optimizer_contract import digest

        token = self.search["frames"][0]["pixel_sha256"]
        self.data.reveal_identities([("pixel", token)], source="fixture",
                                    reason="reveal after reservation")
        fresh_store = Path(queue.worker.settings["store_path"])
        if fresh_store.exists():
            shutil.rmtree(fresh_store)
        with self.assertRaises(data.AccessDenied):
            worker_module._execute(request, digest(request))
        self.assertFalse(fresh_store.exists())
        with patch.object(queue.worker, "launch") as launch:
            blocked = queue.advance(run)
            launch.assert_not_called()
        self.assertEqual(blocked["reason"], "search_input_unavailable")
        self.assertTrue(blocked["paused"])
        self.assertNotIn(closed, str(blocked))


if __name__ == "__main__":
    unittest.main()

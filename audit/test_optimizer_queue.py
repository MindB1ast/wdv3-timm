import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

from audit.test_optimizer_data import png
from audit.test_optimizer_store import plan, versions
from manager import optimizer_data as data
from manager.catalog import Catalog
from manager.optimizer_contract import canonical, digest
from manager.optimizer_queue import LocalWorker, OptimizerQueue
from manager.optimizer_store import OptimizerStore
from Scripts.artifact_store import ArtifactStore, atomic_write, sha256


def change(value):
    return [{"op": "set_full_threshold", "category": "general", "value": value}]


def receipt(directory, seconds=0.25):
    request = json.loads((directory / "request.json").read_bytes())
    atomic_write(directory / "receipt.json", canonical(dict(
        schema_version=1, attempt=request["attempt"], request_digest=digest(request),
        seconds=seconds, cost=0, complete=True, reason=None,
        report={"issues": [], "costs": {"model_calls": {"wd_inference": 1}}},
    )).encode("utf-8"))
    return 0


class OptimizerQueueTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()
        self.catalog = Catalog(self.root / "manager")
        self.store = OptimizerStore(self.catalog)
        self.data = data.OptimizerData(self.catalog)
        # A purely synthetic registry fixture, shared by both Python processes.
        with self.catalog.open(True) as db:
            db.executemany("INSERT INTO optimizer_verified_pixels(image,pixel) VALUES(?,?)", [
                (image, data.image_identity(png(color))["pixel_sha256"])
                for color, image in enumerate(sorted(data.REVEALED_PILOT_IMAGE_SHA256))
            ])
        frames = []
        for color in (8, 9):
            name, raw = f"fixture-{color}.png", png(color)
            (self.dataset / name).write_bytes(raw)
            frames.append(dict(id=name, image_sha256=sha256(raw), label_status="none"))
        self.split = self.data.seal_split(
            dict(schema_version=1, frames=frames),
            load_image=lambda name: (self.dataset / name).read_bytes())
        with self.catalog.open() as db:
            self.search = data.search_snapshot(db, self.split)
        self.wd = self.root / "wd"
        self.worker = self.make_worker(1)
        self.queue = OptimizerQueue(self.store, self.worker)

    def make_worker(self, seconds):
        return LocalWorker(sys.executable, dataset_root=self.dataset, store_path=self.root / "artifacts",
                           wd_models={"vit": self.wd}, attempt_seconds=seconds, mode="reuse_only")

    def run_record(self, **budget):
        payload = plan()
        payload["profile"]["tagger"] = {"model": "vit"}
        for detector in payload["profile"]["detectors"]:
            detector["enabled"] = False
        payload["snapshot"] = self.search
        payload["budget"].update(dict(max_candidates=4, max_attempts=4, max_seconds=100, max_cost=0))
        payload["budget"].update(budget)
        return self.store.create_run(payload, split_id=self.split, versions=versions())["id"]

    def test_stop_and_competing_coordinator_resume_after_restart(self):
        run = self.run_record()
        self.queue.enqueue(run, [change(0.41), change(0.41), change(0.42)])
        started, release = Event(), Event()
        outputs = []

        def finish(directory):
            started.set()
            if not release.wait(5):
                raise RuntimeError("Test dispatch did not receive release")
            return receipt(directory)

        other = OptimizerQueue(self.store, self.worker)
        with patch.object(self.worker, "launch", side_effect=finish) as launch:
            thread = Thread(target=lambda: outputs.append(self.queue.advance(run)))
            thread.start()
            try:
                self.assertTrue(started.wait(5))
                self.assertEqual(other.advance(run)["reason"], "busy")
                self.assertTrue(other.stop(run)["paused"])
            finally:
                release.set()
                thread.join(10)
            self.assertFalse(thread.is_alive())
            launch.assert_called_once()
        self.assertEqual(outputs[0]["reason"], "paused")
        self.assertEqual(outputs[0]["next_position"], 1)
        other.resume(run)
        with patch.object(self.worker, "launch", side_effect=receipt) as launch:
            result = other.advance(run)
            launch.assert_called_once()
        self.assertTrue(result["complete"])
        self.assertEqual(result["usage"], dict(attempts=2, seconds=0.5, reserved_seconds=0, cost=0))
        self.assertEqual(len(result["items"]), 2)

    def test_receipt_survives_manager_failure_and_completed_repeat_is_reused(self):
        run = self.run_record()
        self.queue.enqueue(run, [change(0.43), change(0.44)])

        def crash(directory):
            receipt(directory)
            raise KeyboardInterrupt

        with patch.object(self.worker, "launch", side_effect=crash):
            with self.assertRaises(KeyboardInterrupt):
                self.queue.advance(run)
        first = self.store.attempts(run)[0]
        self.assertEqual(first["status"], "running")
        other = OptimizerQueue(self.store, self.worker)
        self.assertEqual(other.reconcile(run)["items"][0]["state"], "completed")
        self.assertEqual(len(self.store.artifacts(first["id"])), 1)
        with patch.object(self.worker, "launch", side_effect=receipt) as launch:
            self.assertTrue(other.advance(run)["complete"])
            launch.assert_called_once()
        same = self.run_record()
        other.enqueue(same, [change(0.43)])
        with patch.object(self.worker, "launch") as launch:
            result = other.advance(same)
            launch.assert_not_called()
        self.assertEqual(result["items"][0]["state"], "reused")
        self.assertEqual(result["usage"]["attempts"], 0)

    def test_unknown_attempt_is_fenced_before_retry_and_charged(self):
        run = self.run_record()
        self.queue.enqueue(run, [change(0.45)])

        def interrupted(directory):
            atomic_write(directory / "started", b"2147483647")
            return 124

        with patch.object(self.worker, "launch", side_effect=interrupted):
            first = self.queue.advance(run)
        self.assertEqual(first["reason"], "needs_reconciliation")
        self.assertEqual(first["items"][0]["attempt_status"], "unknown")
        self.assertEqual(first["usage"]["reserved_seconds"], 1)
        recovered = self.queue.reconcile(run)
        token = first["items"][0]["attempt"]
        self.assertTrue((self.queue.root / token / "cancelled").is_file())
        self.assertEqual(recovered["usage"]["seconds"], 1)
        self.assertEqual(recovered["items"][0]["state"], "pending")
        with patch.object(self.worker, "launch", side_effect=receipt) as launch:
            result = self.queue.advance(run)
            launch.assert_called_once()
        self.assertTrue(result["complete"])
        self.assertEqual(result["usage"]["seconds"], 1.25)
        self.assertEqual([row["state"] for row in result["history"]], ["stopped", "completed"])

    def test_budget_refuses_reservations_before_dispatch(self):
        candidates = [change(0.46), change(0.47)]
        for limit, reason in (({"max_attempts": 1}, "attempt_budget"),
                              ({"max_seconds": 1.1}, "time_budget")):
            with self.subTest(limit=limit):
                run = self.run_record(**limit)
                # Use distinct candidates so prior completions cannot satisfy this run.
                values = [change(c[0]["value"] + 0.1) for c in candidates] if "max_seconds" in limit else candidates
                self.queue.enqueue(run, values)
                with patch.object(self.worker, "launch", side_effect=receipt) as launch:
                    result = self.queue.advance(run)
                    launch.assert_called_once()
                self.assertEqual(result["reason"], reason)
                self.assertEqual(result["usage"]["attempts"], 1)
                self.assertEqual(len(self.store.attempts(run)), 1)
        run = self.run_record(max_candidates=1)
        with self.assertRaises(ValueError):
            self.queue.enqueue(run, candidates)

    def test_closed_selection_and_reveal_after_enqueue_block_dispatch(self):
        run = self.run_record()
        with self.catalog.open() as db:
            closed = db.execute("SELECT ref FROM optimizer_split_frames WHERE part='closed'").fetchone()["ref"]
        with self.assertRaises(data.AccessDenied):
            self.queue.enqueue(run, [[{"op": "set_sam_query", "detector": "ribbon_sam", "prompt": closed}]])
        self.queue.enqueue(run, [change(0.48)])
        token = self.search["frames"][0]["pixel_sha256"]
        self.data.reveal_identities([("pixel", token)], source="fixture", reason="reveal after enqueue")
        with patch.object(self.worker, "launch") as launch:
            result = self.queue.advance(run)
            launch.assert_not_called()
        self.assertEqual(result["reason"], "search_input_unavailable")
        self.assertTrue(result["paused"])
        self.assertNotIn(closed, str(result))
        with self.assertRaises(data.AccessDenied):
            self.queue.resume(run)

    def test_subprocess_rechecks_bytes_at_dispatch_and_resume(self):
        worker = self.make_worker(30)
        queue = OptimizerQueue(self.store, worker)
        run = self.run_record()
        queue.enqueue(run, [change(0.49)])
        path = self.dataset / self.search["frames"][0]["id"]
        original = path.read_bytes()
        path.write_bytes(png(200))
        result = queue.advance(run)
        self.assertEqual(result["reason"], "search_input_unavailable")
        self.assertTrue(result["paused"])
        self.assertFalse(Path(worker.settings["store_path"]).exists())
        queue.resume(run)
        path.write_bytes(png(201))
        result = queue.advance(run)
        self.assertEqual(result["reason"], "search_input_unavailable")
        self.assertEqual(len(result["history"]), 2)
        self.assertFalse(Path(worker.settings["store_path"]).exists())
        path.write_bytes(original)

    def test_worker_rechecks_reveal_after_dispatch_reservation(self):
        worker = self.make_worker(30)
        queue = OptimizerQueue(self.store, worker)
        run = self.run_record()
        queue.enqueue(run, [change(0.52)])
        launch = worker.launch

        def reveal_before_worker(directory):
            token = self.search["frames"][0]["pixel_sha256"]
            self.data.reveal_identities([("pixel", token)], source="fixture", reason="reveal before worker")
            return launch(directory)

        with patch.object(worker, "launch", side_effect=reveal_before_worker):
            result = queue.advance(run)
        self.assertEqual(result["reason"], "search_input_unavailable")
        self.assertTrue(result["paused"])
        self.assertFalse(Path(worker.settings["store_path"]).exists())

    def test_worker_deadline_and_late_starter_fence(self):
        limit = 8
        worker = self.make_worker(limit)
        queue = OptimizerQueue(self.store, worker)
        run = self.run_record(max_seconds=limit)
        queue.enqueue(run, [change(0.53)])
        main = ("import sys,time; from Scripts import optimizer_queue_worker as w; "
                "w._execute=lambda *args: time.sleep(60); w.main(sys.argv[1])")
        launch = worker.launch
        with patch.object(worker, "launch", side_effect=lambda directory: subprocess.run(
            [sys.executable, "-c", main, str(directory)], start_new_session=True,
            timeout=20, check=False,
        ).returncode):
            overdue = queue.advance(run)
        self.assertEqual(overdue["reason"], "needs_reconciliation")
        token = overdue["items"][0]["attempt"]
        exhausted = queue.advance(run)
        self.assertEqual(exhausted["reason"], "time_budget")
        self.assertEqual(exhausted["usage"]["seconds"], limit)
        directory = queue.root / token
        self.assertTrue((directory / "cancelled").exists())
        launch(directory)
        self.assertFalse((directory / "receipt.json").exists())

    def test_real_candidate_executor_reuses_evidence_in_separate_python(self):
        from Scripts.optimizer_executor import CandidateExecutor

        self.wd.mkdir()
        (self.wd / "model.safetensors").write_bytes(b"fixture file: not a neural network")
        (self.wd / "selected_tags.csv").write_text("name,category\nbow,0\n")
        (self.wd / "config.json").write_text(json.dumps({
            "num_classes": 1, "pretrained_cfg": {"input_size": [3, 32, 32],
            "mean": [0.5] * 3, "std": [0.5] * 3, "interpolation": "bilinear"},
        }))
        worker = self.make_worker(30)
        queue = OptimizerQueue(self.store, worker)
        run = self.run_record()
        store = ArtifactStore(self.dataset, worker.settings["store_path"])
        executor = CandidateExecutor(
            store, wd_models={"vit": self.wd},
            hooks={"wd": lambda images: [dict(general={"bow": 0.8}, character={}, ratings={}) for _ in images]})
        profile = self.store.profile(self.store.run(run)["profile_id"])["profile"]
        self.assertTrue(executor.run(profile, self.search["frames"])["complete"])
        queue.enqueue(run, [change(0.51)])
        result = queue.advance(run)
        item = result["items"][0]
        artifact = self.store.artifacts(item["attempt"])[0]
        receipt_data = Path(artifact["path"]).read_bytes()
        self.assertTrue(result["complete"], receipt_data)
        self.assertEqual(item["state"], "completed", result)
        self.assertEqual(item["summary"]["model_calls"]["wd_inference"], 0)
        self.assertEqual(sha256(receipt_data), artifact["sha256"])
        self.assertEqual(set(json.loads(receipt_data)["report"]["frames"]),
                         {f["id"] for f in self.search["frames"]})

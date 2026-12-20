import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

from audit.test_optimizer_queue import change, receipt
from audit.test_optimizer_store import plan
from audit.test_remote_import import Fixture
from manager.catalog import Catalog
from manager.optimizer_contract import canonical, digest
from manager.optimizer_queue import LocalWorker, OptimizerQueue
from manager.optimizer_store import OptimizerStore
from Scripts.optimizer_executor import CandidateExecutor
from Scripts.optimizer_queue_worker import _execute
from Scripts.persistent_evidence import load_evidence


class Replay(Fixture):
    def setUp(self):
        super().setUp()
        self.settings = dict(self.job["settings"])
        self.settings.pop("dataset_root")
        self.frames = self.search["frames"]
        self.profile = self.plan["profiles"]["E"]
        self.enterContext(patch.dict(sys.modules, {
            "_wdv3_backend.Scripts.region_tagging": SimpleNamespace(RegionTagger=None)}))

    def executor(self, pin=None):
        def fail(*args):
            raise AssertionError("unexpected loader")
        return CandidateExecutor(self.store, remote_snapshot=pin, **self.settings,
                                 hooks={"wd": fail, "yolo": fail})

    def test_pins_not_latest_and_series(self):
        pin = self.populate()
        key = next(k for k, s in self.session.expected.items() if s["stage"] == "wd_full")
        self.store.publish(self.store.claim(key, refresh=True), "wd_full",
                           dict(self.scores, general={"bow": .01}))
        with patch("Scripts.inference_plan.package_version", return_value="local-only"):
            self.assertFalse(self.executor().plan(self.profile, self.frames, mode="reuse_only")["ready"])
            replay = self.executor(pin)
            for mode in ("reuse", "refresh"):
                with self.assertRaises(ValueError):
                    replay.run_series({"A": self.profile}, self.frames, mode=mode)
            with self.assertRaises(ValueError):
                replay.run(self.profile, self.frames)
            report = replay.run(self.profile, self.frames, mode="reuse_only")
            self.assertTrue(report["complete"], report["issues"])
            for result in report["frames"].values():
                data = load_evidence(self.store, result["evidence_ref"]).data()
                self.assertEqual(data["model"]["identity"], self.session.producer["full"])
                self.assertEqual(data["frames"][0]["full_image"]["general"]["bow"], .75)
                self.assertEqual(result["geometry"]["yolo"][0]["model_identity"]["compute"]["device"], "cuda")
            series = replay.run_series(self.plan["profiles"], self.frames, mode="reuse_only")
            self.assertTrue(series["complete"], series["issues"])
            self.assertFalse(any(series["costs"]["model_calls"].values()))
            self.assertEqual(sum(len(r["frames"]) for r in series["results"].values()), 24)

    def test_partial_and_changed_filter(self):
        empty = self.session.snapshot()
        self.populate()
        replay = self.executor(empty)
        report = replay.run(self.profile, self.frames, mode="reuse_only")
        self.assertFalse(report["complete"])
        self.assertFalse(any(report["costs"]["model_calls"].values()))
        (self.base/"config.json").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Stale"):
            replay.plan(self.profile, self.frames, mode="reuse_only")

    def test_first_frame_assembly_is_counted_once_and_blocks_replay(self):
        from Scripts.optimizer_executor import _CandidateCalculator
        replay = self.executor(self.populate())
        original = _CandidateCalculator.compute_image
        calls = []

        def instrument(calc, *args, **kwargs):
            self.assertEqual(kwargs["mode"], "reuse_only")
            self.assertIs(calc.hooks["wd"], replay.hooks["wd"])
            if not calls:
                calc.counters["wd_inference"] += 1
            calls.append(1)
            return original(calc, *args, **kwargs)

        with patch.object(_CandidateCalculator, "compute_image", instrument):
            result = replay.run_series({"X": self.profile, "Y": self.profile}, self.frames, mode="reuse_only")
        self.assertEqual(len(calls), len(self.frames))
        self.assertEqual(result["costs"]["model_calls"]["wd_inference"], 1)
        self.assertEqual(result["results"]["X"]["costs"]["model_calls"]["wd_inference"], 1)
        self.assertEqual(result["results"]["Y"]["costs"]["model_calls"]["wd_inference"], 0)
        self.assertFalse(result["results"]["X"]["complete"])
        self.assertFalse(result["complete"])

    def test_blob_alone_cannot_authorize_import(self):
        from Scripts.artifact_store import canonical_bytes
        data = json.loads(self.store.get_blob(self.populate()))
        for forged in (dict(data, approval="0"*64),
                       dict(data, origins=dict.fromkeys(data["origins"], "a"*64))):
            with self.assertRaisesRegex(ValueError, "import receipt"):
                self.executor(self.store.put_blob(canonical_bytes(forged)))

    def queue(self):
        pin = self.populate()
        self.worker = LocalWorker(sys.executable, **self.job["settings"], store_path=self.store.root,
                                  verify_versions=True, remote_snapshot=pin,
                                  mode="reuse_only", attempt_seconds=30)
        self.catalog = Catalog(self.job["catalog"])
        self.db = OptimizerStore(self.catalog)
        self.queue_service = OptimizerQueue(self.db, self.worker)
        self.versions = self.worker.current_versions()
        return pin

    def enqueue(self):
        request = dict(plan(), profile=self.profile, snapshot=self.search)
        request["bounds"]["detectors"] = ["person", "face"]
        request["hypothesis"]["targets"]["detectors"] = ["person"]
        request["hypothesis"]["changes"] = change(.41)
        request["budget"].update(max_seconds=100, max_candidates=4, max_attempts=4, max_cost=0)
        run = self.db.create_run(request, split_id=self.job["split"], versions=self.versions)["id"]
        self.queue_service.enqueue(run, [change(.41)])
        return run

    def test_manager_blocks_stale_repeat_before_reserving(self):
        pin = self.queue()
        first = self.enqueue()

        def execute(directory):
            request = json.loads((directory / "request.json").read_bytes())
            report = _execute(request, digest(request))
            self.assertTrue(report["complete"], report["issues"])
            self.assertFalse(any(report["costs"]["model_calls"].values()))
            body = dict(schema_version=1, attempt=request["attempt"], request_digest=digest(request),
                        seconds=.1, cost=0, complete=True, reason=None, report=report)
            (directory/"receipt.json").write_bytes(canonical(body).encode())
            return 0

        with patch.object(self.worker, "launch", side_effect=execute):
            self.assertTrue(self.queue_service.advance(first)["complete"])
        second = self.enqueue()
        with patch.object(self.worker, "launch", side_effect=AssertionError):
            self.assertEqual(self.queue_service.advance(second)["items"][0]["state"], "reused")
        file = next(self.queue_service.root.glob("*/receipt.json"))
        raw = file.read_bytes()
        forged = json.loads(raw)
        forged["report"]["frames"].popitem()
        file.write_bytes(canonical(forged).encode())
        self.assertEqual(self.queue_service.advance(self.enqueue())["reason"], "search_input_unavailable")
        file.write_bytes(raw)
        third = self.enqueue()
        self.store.blob_path(pin).unlink()
        with patch("manager.optimizer_store.repeat", side_effect=AssertionError):
            result = self.queue_service.advance(third)
        self.assertEqual(result["reason"], "search_input_unavailable")
        self.assertEqual(result["usage"]["attempts"], 0)

    def test_manager_rechecks_after_receipt(self):
        self.queue()
        run = self.enqueue()

        def changed(directory):
            (self.base/"config.json").write_bytes(b"changed")
            return receipt(directory)

        with patch.object(self.worker, "launch", side_effect=changed):
            result = self.queue_service.advance(run)
        self.assertEqual(result["reason"], "search_input_unavailable")
        self.assertFalse(result["complete"])

    def test_manager_rejects_complete_with_valid_request_digest(self):
        self.queue()
        run = self.enqueue()
        with patch.object(self.worker, "launch", side_effect=receipt):
            result = self.queue_service.advance(run)
        self.assertEqual(result["reason"], "search_input_unavailable")
        self.assertFalse(result["complete"])

    def test_manager_rejects_modified_success(self):
        self.queue()
        for field in ("profile", "frames", "evidence", "calls"):
            def forge(directory):
                request = json.loads((directory/"request.json").read_bytes())
                report = _execute(request, digest(request))
                self.assertTrue(report["complete"])
                if field == "profile":
                    report["plan"]["profile_digest"] = "0"*64
                elif field == "frames":
                    report["frames"].popitem()
                elif field == "evidence":
                    a, b = list(report["frames"].values())[:2]
                    a["evidence_ref"] = b["evidence_ref"]
                else:
                    report["costs"]["model_calls"]["wd_load"] = 1
                body = dict(schema_version=1, attempt=request["attempt"], request_digest=digest(request),
                            seconds=.1, cost=0, complete=True, reason=None, report=report)
                (directory/"receipt.json").write_bytes(canonical(body).encode())
                return 0

            with self.subTest(field=field), patch.object(self.worker, "launch", side_effect=forge) as launch:
                status = self.queue_service.advance(self.enqueue())
                launch.assert_called_once()
                self.assertEqual(status["reason"], "search_input_unavailable")
                self.assertFalse(status["complete"])

"""Synthetic model hooks, real spawn/Manager/psutil and V2 admission."""
import json
import subprocess
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from audit import pod_stage_memory as audit


def _blocked_worker():
    """Run inside the private Job; the marker is never part of a CLI report."""
    child = subprocess.Popen([sys.executable, "-B", "-c", "import time; time.sleep(60)"])
    Path(sys.argv[2]).write_text(json.dumps(audit._identity(audit.psutil.Process(child.pid))))
    if sys.argv[1] == "leak":
        print(json.dumps(dict(synthetic=True, outcome="passed")), flush=True)
    elif sys.argv[1] == "recv":
        # A readable prefix does not guarantee that recv can finish.
        pipe = Mock()
        pipe.poll.return_value = True
        pipe.recv.side_effect = child.wait
        audit._receive(pipe, time.monotonic() + 1)
    else:
        with patch.object(audit, "_validate", side_effect=lambda *_: child.wait()):
            audit._validate(None, None)


@unittest.skipUnless(sys.platform == "win32", "Windows Job Object audit")
class StageMemoryTest(unittest.TestCase):
    def test_spawn_and_every_interstage_boundary(self):
        report = audit.run()
        self.assertEqual(report["outcome"], "passed", report)
        self.assertEqual(report["cleanup"], "confirmed")
        self.assertTrue(report["synthetic"])
        self.assertFalse(report["real_device_verified"])
        reserve = 768 << 20
        self.assertEqual(report["reserve_bytes"], reserve)
        phases = report["phases"]
        transitions = ["yolo_2", "full", "wd_crop_1", "wd_crop_2"]
        for phase in ["before_spawn", "ready", "yolo_1", *transitions, "manager_validation"]:
            sample = phases[phase]
            self.assertGreater(sample["samples"], 0)
            self.assertGreater(sample["manager_at_peak_bytes"], 0)
            self.assertEqual(sample["server_tree_at_peak_bytes"] == 0, phase == "before_spawn")
            self.assertEqual(sample["combined_peak_bytes"],
                             sample["manager_at_peak_bytes"] + sample["server_tree_at_peak_bytes"])
        self.assertEqual(report["combined_peak_bytes"],
                         max(p["combined_peak_bytes"] for p in phases.values()))
        self.assertEqual(report["min_available_bytes"],
                         min(p["min_available_bytes"] for p in phases.values()))
        self.assertGreaterEqual(report["min_available_bytes"], reserve)

        baseline, exact, *short = report["boundary_cases"]
        sequence = ["yolo", "yolo", "wd", "wd", "wd"]
        self.assertEqual(baseline["case"], "real_available")
        self.assertEqual(exact["case"], "exact")
        costs = baseline["last_before_forward_bytes"]
        self.assertEqual(list(costs), transitions)
        self.assertGreater(costs["yolo_2"], 0)
        self.assertEqual(costs["yolo_2"], costs["full"])
        self.assertGreater(costs["wd_crop_1"], costs["full"])
        self.assertEqual(costs["wd_crop_1"], costs["wd_crop_2"])
        for case in (baseline, exact):
            self.assertEqual(case["forwards"], sequence)
            self.assertIsNone(case["refused_before"])
            self.assertIsNone(case["refused_estimate_bytes"])
            self.assertEqual(case["last_before_forward_bytes"], costs)
            self.assertEqual(list(case["checks"]), transitions)
        for stage, history in baseline["checks"].items():
            self.assertEqual(costs[stage], history[-1]["estimate_bytes"])
            self.assertTrue(all(check["simulated_bytes"] is None for check in history))
            self.assertEqual(exact["checks"][stage], [
                dict(estimate_bytes=row["estimate_bytes"], simulated_bytes=reserve + row["estimate_bytes"])
                for row in history])
        self.assertEqual([case["case"] for case in short], transitions)
        for index, case in enumerate(short, 1):
            stage = case["case"]
            with self.subTest(stage=stage):
                self.assertEqual(case["refused_before"], stage)
                self.assertEqual(case["forwards"], sequence[:index])
                previous = transitions[:index - 1]
                self.assertEqual(case["last_before_forward_bytes"], {k: costs[k] for k in previous})
                self.assertEqual(list(case["checks"]), transitions[:index])
                for k in previous:
                    self.assertEqual(case["checks"][k], exact["checks"][k])
                first = baseline["checks"][stage][0]["estimate_bytes"]
                self.assertEqual(case["refused_estimate_bytes"], first)
                self.assertEqual(case["checks"][stage], [
                    dict(estimate_bytes=first, simulated_bytes=reserve + first - 1)])

    def test_external_deadline_and_unexpected_survivor(self):
        for mode in ("recv", "validate", "leak"):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                marker = Path(tmp) / "child"
                command = [sys.executable, "-B", "-c",
                           "from audit.test_pod_stage_memory import _blocked_worker; _blocked_worker()",
                           mode, str(marker)]
                start = time.monotonic()
                report = audit._supervise(command, start + 5)
                self.assertLess(time.monotonic() - start, 5 + audit.CLEANUP + 2)
                pid, created = json.loads(marker.read_text())
                try:
                    survivor = audit.psutil.Process(pid)
                except audit.psutil.NoSuchProcess:
                    pass
                else:
                    if survivor.create_time() == created and survivor.is_running():
                        survivor.kill()
                        survivor.wait(3)
                        self.fail("Job descendant survived cleanup")
                self.assertEqual(report["cleanup"], "confirmed", report)
                self.assertEqual(report["outcome"], "unexpected_descendant" if mode == "leak"
                                 else "timeout")

    def test_unconfirmed_job_exit_is_unknown(self):
        with patch("manager.pod_local._WindowsJob") as job, \
                patch.object(audit, "_arm_job"), \
                patch.object(subprocess, "Popen") as launch, \
                patch.object(audit, "_stop", return_value=False):
            launch.return_value.wait.return_value = 0
            job.return_value.active.return_value = 1
            report = audit._supervise([], time.monotonic() + 1)
        self.assertEqual((report["outcome"], report["cleanup"]), ("unknown", "unknown"))

    def test_zero_rss_fails_closed(self):
        samples = audit.Samples()
        with patch.object(samples.manager, "memory_info", return_value=Mock(rss=0)):
            with self.assertRaises(ValueError):
                samples.take("before_spawn")
        self.assertFalse(samples.phases)

    def test_deadline_and_invalid_timeouts(self):
        for value in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                audit.run(value)
        pipe = Mock()
        pipe.poll.return_value = False
        with self.assertRaises(TimeoutError):
            audit._receive(pipe, audit.time.monotonic() + 1)
        pipe.recv.assert_not_called()

    def test_wrong_server_birth_rejected_before_sampling(self):
        samples = audit.Samples()
        pid, birth = samples.identity
        with self.assertRaises(ValueError):
            samples.take("ready", (pid, birth + 1))
        self.assertEqual(samples.phases, {})

    def test_missing_telemetry_and_low_startup_budget_never_spawn(self):
        process = audit.multiprocessing.get_context("spawn").Process
        with patch.object(process, "start") as start:
            with patch.object(audit.Samples, "take", side_effect=audit.psutil.AccessDenied()):
                self.assertEqual(audit._measure(audit.time.monotonic() + 1)["outcome"], "error")
            with patch.object(audit.Samples, "take", return_value=audit.RESERVE + audit.STARTUP - 1):
                self.assertEqual(audit._measure(audit.time.monotonic() + 1)["outcome"], "low_memory")
            start.assert_not_called()

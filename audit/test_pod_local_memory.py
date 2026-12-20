"""Synthetic telemetry and smoke cases only; no server or model required."""
import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

from audit import pod_local_memory as memory


def process(pid, ppid, rss):
    proc = Mock(pid=pid)
    proc.ppid.return_value = ppid
    proc.create_time.return_value = 10
    proc.memory_info.return_value = SimpleNamespace(rss=rss)
    proc.is_running.return_value = True
    proc.children.return_value = []
    return proc


class LocalMemoryTest(unittest.TestCase):
    def setUp(self):
        self.parent = process(1, 0, 100)
        self.enterContext(patch.object(memory.psutil, "Process", return_value=self.parent))
        self.ram = SimpleNamespace(available=memory.RESERVE + memory.BUFFER)
        self.enterContext(patch.object(memory.psutil, "virtual_memory", return_value=self.ram))

    def test_simultaneous_peak_and_recursive_tree(self):
        obs = memory.Observation()
        obs.sample()
        self.parent.memory_info.return_value.rss = 30
        self.parent.children.return_value = [process(2, 1, 40), process(3, 2, 50)]
        obs.ready(1, 3, 10)
        self.parent.children.assert_called_with(recursive=True)
        report = obs.report("inference", "passed", 1)
        self.assertEqual(report["peak_rss_bytes"], dict(parent=100, descendants=90, combined=120))
        self.assertEqual(report["sample_error_breakdown"], [])
        self.assertFalse(report["observation_complete"])
        obs.inference(1)
        self.assertTrue(obs.report("inference", "passed", 1)["observation_complete"])
        self.assertFalse(obs.report("startup", "passed", 1)["observation_complete"])
        self.parent.children.return_value = [process(4, 1, 50)]
        obs.ready(2, 4, 10)
        self.assertTrue(obs.report("startup", "passed", 1)["observation_complete"])

    def test_supervisor_and_reused_pid_cannot_cover_missing_server(self):
        obs = memory.Observation()
        self.parent.children.return_value = [process(2, 1, 40)]
        obs.ready(1, 3, 10)
        self.parent.children.return_value = [process(4, 1, 40), process(5, 4, 50)]
        obs.ready(2, 5, 11)
        report = obs.report("startup", "passed", 1)
        self.assertEqual(report["observed_direct_children"], 2)
        self.assertEqual(report["sampled_server_generations"], [])
        self.assertFalse(report["observation_complete"])

    def test_running_sample_requires_same_server_as_ready(self):
        obs = memory.Observation()
        server = process(3, 2, 50)
        self.parent.children.return_value = [process(2, 1, 40), server]
        obs.ready(1, 3, 10)
        server.create_time.return_value = 11
        obs.inference(1)
        report = obs.report("inference", "passed", 1)
        self.assertEqual(report["sampled_server_generations"], [1])
        self.assertEqual(report["inference_samples"], 0)
        self.assertFalse(report["observation_complete"])

    def test_lost_process_does_not_hide_low_available(self):
        child = process(2, 1, 40)
        self.parent.children.return_value = [child]
        obs = memory.Observation()
        obs.sample()
        self.assertFalse(obs.report("inference", "passed", 1)["buffer_breached"])
        child.memory_info.side_effect = memory.psutil.NoSuchProcess(2)
        self.ram.available = memory.RESERVE
        obs.sample()
        report = obs.report("inference", "passed", 1)
        self.assertTrue(report["buffer_breached"])
        self.assertFalse(report["reserve_breached"])
        self.assertFalse(report["observation_complete"])
        self.ram.available -= 1
        obs.sample()
        self.ram.available += memory.BUFFER * 2
        obs.sample()
        self.assertTrue(obs.report("inference", "passed", 1)["reserve_breached"])

    def test_errors_are_counted_without_process_details_even_after_recovery(self):
        obs = memory.Observation()
        child = process(987654, 1, 40)
        self.parent.children.return_value = [child]
        obs.ready(1, child.pid, 10)
        obs.inference(1)
        self.assertTrue(obs.report("inference", "passed", 1)["observation_complete"])

        child.memory_info.side_effect = memory.psutil.NoSuchProcess(child.pid, name="private")
        obs.sample()
        obs.sample()
        child.memory_info.side_effect = None
        child.is_running.return_value = False
        obs.sample()
        child.is_running.return_value = True
        child.create_time.side_effect = memory.psutil.AccessDenied(child.pid, name="private")
        obs.inference(1)
        child.create_time.side_effect = None
        self.parent.children.side_effect = RuntimeError("private 987654")
        obs.sample("final")
        self.parent.children.side_effect = None
        obs.sample()

        report = obs.report("inference", "passed", 1)
        self.assertFalse(report["observation_complete"])
        self.assertEqual(report["sample_errors"], 5)
        self.assertCountEqual(report["sample_error_breakdown"], [
            dict(phase="periodic", stage="descendant_rss", reason="process_gone", count=2),
            dict(phase="periodic", stage="liveness", reason="process_gone", count=1),
            dict(phase="inference", stage="identity", reason="access_denied", count=1),
            dict(phase="final", stage="enumerate_descendants", reason="other", count=1),
        ])
        self.assertNotIn("987654", json.dumps(report))
        self.assertNotIn("private", json.dumps(report))

    def test_preflight_access_error_refuses_smoke(self):
        class Fake(unittest.TestCase):
            def test_start_restart_and_close(self):
                self.fail("unavailable telemetry must block startup")

        with patch.object(memory.psutil, "virtual_memory", side_effect=PermissionError("private")):
            code, report = self.invoke(Fake)
        self.assertEqual((code, report["outcome"]), (1, "telemetry_error"))
        self.assertEqual(report["sample_error_breakdown"], [
            dict(phase="preflight", stage="available", reason="access_denied", count=1)
        ])
        self.assertFalse(report["observation_complete"])

    def invoke(self, case, mode="startup"):
        workspace = SimpleNamespace(ram=100)
        smoke = SimpleNamespace(LocalSmokeTest=case, STARTUP_WORKSPACE=workspace)
        output = io.StringIO()
        with patch("audit.test_pod_local_smoke", smoke, create=True), redirect_stdout(output):
            code = memory.main([mode, "--externally-monitored"])
        return code, json.loads(output.getvalue())

    def test_selection_and_admission_at_buffered_boundary(self):
        calls = []

        class Fake(unittest.TestCase):
            full_workspace = SimpleNamespace(ram=200)

            def test_start_restart_and_close(self):
                calls.append("startup")

            def test_full_vit(self):
                calls.append("inference")

        self.ram.available += 99
        code, report = self.invoke(Fake)
        self.assertEqual(report["outcome"], "refused_low_memory")
        self.assertEqual(calls, [])
        self.ram.available += 1
        code, report = self.invoke(Fake, "inference")
        self.assertEqual(report["outcome"], "refused_low_memory")
        self.assertEqual(calls, [])
        self.ram.available += 100
        code, report = self.invoke(Fake, "inference")
        self.assertEqual(calls, ["inference"])
        self.assertEqual(report["outcome"], "passed")
        self.assertFalse(report["observation_complete"])  # no descendants
        self.assertNotEqual(code, 0)

    def test_skip_and_failure_are_not_success(self):
        class Fake(unittest.TestCase):
            @unittest.skip("disabled")
            def test_full_vit(self):
                pass

            def test_start_restart_and_close(self):
                print("private diagnostic")
                self.fail("private diagnostic")

        code, report = self.invoke(Fake, "inference")
        self.assertEqual((code, report["outcome"]), (77, "skipped"))
        self.assertIsNone(report["min_available_bytes"])
        self.ram.available += 100
        code, report = self.invoke(Fake)
        self.assertEqual((code, report["outcome"]), (1, "failed"))
        self.assertNotIn("private diagnostic", str(report))

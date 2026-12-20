"""Fixtures and light real-process checks for Scripts/low_ram_monitor.py."""

import json
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from Scripts.low_ram_monitor import (
    LowRamLimits,
    LowRamMonitor,
    LowRamRefusal,
    MIB,
    TelemetryUnavailable,
    _metric_values,
)

SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]


class FakeTelemetry:
    def __init__(self, *, available=1000 * MIB, rss=1 * MIB, private=1 * MIB):
        self.lock = threading.Lock()
        self.available = available
        self.rss = rss
        self.private = private
        self.fail_available = None
        self.fail_tree = None
        self.gone = False
        self.available_calls = 0
        self.tree_calls = 0

    def configure(self, **values):
        with self.lock:
            for key, value in values.items():
                setattr(self, key, value)

    def available_bytes(self):
        with self.lock:
            self.available_calls += 1
            if self.fail_available is not None:
                raise self.fail_available
            return self.available

    def tree_sample(self, root_pid):
        with self.lock:
            self.tree_calls += 1
            if self.fail_tree is not None:
                raise self.fail_tree
            if self.gone:
                return None
            return {"rss_bytes": self.rss, "private_bytes": self.private}


def pid_alive(pid):
    import psutil

    try:
        process = psutil.Process(pid)
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


class MonitorTestBase(unittest.TestCase):
    def assertPidGone(self, pid, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not pid_alive(pid):
                return
            time.sleep(0.02)
        self.fail(f"process {pid} is still alive")

    def fast_limits(self, **kwargs):
        values = dict(reserve_mib=10, tree_limit_mib=100, poll_seconds=0.01)
        values.update(kwargs)
        return LowRamLimits(**values)


class LimitsAndPreflightTests(MonitorTestBase):
    def test_limits_units_validation_and_platform_defaults(self):
        limits = LowRamLimits()
        self.assertEqual((limits.reserve_mib, limits.tree_limit_mib), (768, 4608))
        self.assertEqual(limits.reserve_bytes, 768 * MIB)
        self.assertEqual(limits.tree_limit_bytes, 4608 * MIB)
        self.assertEqual(LowRamLimits(reserve_mib=0).reserve_bytes, 0)
        for arguments in (
            dict(reserve_mib=-1),
            dict(reserve_mib=True),
            dict(tree_limit_mib=0),
            dict(tree_limit_mib=1.5),
            dict(poll_seconds=0),
            dict(poll_seconds=float("nan")),
            dict(poll_seconds=True),
            dict(tree_metric="uss"),
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    LowRamLimits(**arguments)
        fake = FakeTelemetry()
        self.assertEqual(
            LowRamMonitor(platform="win32", telemetry=fake).limit_metric, "private"
        )
        self.assertEqual(LowRamMonitor(platform="linux", telemetry=fake).limit_metric, "rss")
        self.assertEqual(
            LowRamMonitor(
                LowRamLimits(tree_metric="rss"), platform="win32", telemetry=fake
            ).limit_metric,
            "rss",
        )
        with self.assertRaises(ValueError):
            LowRamMonitor(platform="darwin", telemetry=fake)

    def test_metric_values_separate_private_and_rss_with_fixtures(self):
        windows_info = SimpleNamespace(rss=120, private=340)
        self.assertEqual(
            _metric_values("win32", windows_info),
            {"rss_bytes": 120, "private_bytes": 340},
        )
        linux_info = SimpleNamespace(rss=560)
        self.assertEqual(
            _metric_values("linux", linux_info, SimpleNamespace(uss=78)),
            {"rss_bytes": 560, "private_bytes": 78},
        )
        self.assertEqual(
            _metric_values("linux", linux_info, None),
            {"rss_bytes": 560, "private_bytes": None},
        )
        self.assertEqual(
            _metric_values("linux", linux_info, object()),
            {"rss_bytes": 560, "private_bytes": None},
        )
        for platform, info in (
            ("win32", SimpleNamespace(rss=1, private=None)),
            ("win32", SimpleNamespace(rss=1)),
            ("linux", SimpleNamespace(rss=None)),
            ("linux", SimpleNamespace(rss=-1)),
        ):
            with self.subTest(platform=platform, info=info):
                with self.assertRaises(TelemetryUnavailable):
                    _metric_values(platform, info)

    def test_refuses_before_start_on_reserve_and_unavailable_telemetry(self):
        for platform in ("win32", "linux"):
            with self.subTest(platform=platform, case="reserve"):
                with TemporaryDirectory() as temp:
                    marker = Path(temp) / "started.txt"
                    fake = FakeTelemetry(available=5 * MIB)
                    monitor = LowRamMonitor(
                        LowRamLimits(reserve_mib=10, tree_limit_mib=100, poll_seconds=0.01),
                        platform=platform,
                        telemetry=fake,
                    )
                    with self.assertRaises(LowRamRefusal) as caught:
                        monitor.start(
                            [sys.executable, "-c", "from pathlib import Path; import sys; "
                             "Path(sys.argv[1]).write_text('x')", str(marker)]
                        )
                    error = caught.exception
                    self.assertEqual(error.reason, "reserve_below_minimum")
                    self.assertIn(str(5 * MIB), error.diagnosis)
                    report = monitor.report()
                    self.assertEqual(error.report["status"], "refused")
                    self.assertEqual(report["status"], "refused")
                    self.assertFalse(report["started"])
                    self.assertIsNone(report["pid"])
                    self.assertIsNone(report["returncode"])
                    self.assertEqual(report["stop_reason"], "reserve_below_minimum")
                    self.assertEqual(report["preflight"]["available_bytes"], 5 * MIB)
                    self.assertFalse(report["preflight"]["ok"])
                    self.assertFalse(marker.exists())
                    self.assertEqual(fake.tree_calls, 0)

            with self.subTest(platform=platform, case="telemetry"):
                with TemporaryDirectory() as temp:
                    marker = Path(temp) / "started.txt"
                    fake = FakeTelemetry()
                    fake.fail_available = TelemetryUnavailable("no memory counter")
                    monitor = LowRamMonitor(
                        LowRamLimits(reserve_mib=10, tree_limit_mib=100, poll_seconds=0.01),
                        platform=platform,
                        telemetry=fake,
                    )
                    with self.assertRaises(LowRamRefusal) as caught:
                        monitor.start(
                            [sys.executable, "-c", "from pathlib import Path; import sys; "
                             "Path(sys.argv[1]).write_text('x')", str(marker)]
                        )
                    self.assertEqual(caught.exception.reason, "telemetry_unavailable")
                    report = monitor.report()
                    self.assertEqual(report["status"], "refused")
                    self.assertIsNone(report["preflight"]["available_bytes"])
                    self.assertFalse(marker.exists())
                    self.assertEqual(fake.tree_calls, 0)


class RuntimeFixtureTests(MonitorTestBase):
    def test_windows_fixture_limits_private_and_records_rss_separately(self):
        fake = FakeTelemetry(rss=200 * MIB, private=10 * MIB)
        monitor = LowRamMonitor(
            self.fast_limits(tree_metric=None), platform="win32", telemetry=fake
        )
        report = monitor.run(
            [sys.executable, "-c", "import time; time.sleep(0.25)"], timeout=5
        )
        self.assertEqual(report["status"], "completed", report)
        self.assertEqual(report["returncode"], 0)
        self.assertIsNone(report["stop_reason"])
        self.assertEqual(report["limits"]["tree_metric"], "private")
        self.assertEqual(report["overall"]["peak_rss_bytes"], 200 * MIB)
        self.assertEqual(report["overall"]["peak_private_bytes"], 10 * MIB)
        self.assertGreater(report["overall"]["peak_rss_bytes"], report["limits"]["tree_limit_bytes"])

        fake = FakeTelemetry(rss=5 * MIB, private=101 * MIB)
        monitor = LowRamMonitor(self.fast_limits(), platform="win32", telemetry=fake)
        report = monitor.run(SLEEP, timeout=5)
        self.assertEqual(report["status"], "stopped", report)
        self.assertEqual(report["stop_reason"], "private_limit_exceeded")
        self.assertIn(str(101 * MIB), report["diagnosis"])
        self.assertNotEqual(report["returncode"], 0)

    def test_linux_fixture_limits_rss_and_tracks_optional_uss(self):
        fake = FakeTelemetry(rss=10 * MIB, private=900 * MIB)
        monitor = LowRamMonitor(
            self.fast_limits(tree_metric=None), platform="linux", telemetry=fake
        )
        report = monitor.run(
            [sys.executable, "-c", "import time; time.sleep(0.2)"], timeout=5
        )
        self.assertEqual(report["status"], "completed", report)
        self.assertIsNone(report["stop_reason"])
        self.assertEqual(report["limits"]["tree_metric"], "rss")
        self.assertEqual(report["overall"]["peak_private_bytes"], 900 * MIB)
        self.assertGreater(report["overall"]["peak_rss_bytes"], 0)

        fake = FakeTelemetry(rss=5 * MIB, private=None)
        monitor = LowRamMonitor(self.fast_limits(), platform="linux", telemetry=fake)
        report = monitor.run(
            [sys.executable, "-c", "import time; time.sleep(0.15)"], timeout=5
        )
        self.assertEqual(report["status"], "completed", report)
        self.assertIsNone(report["overall"]["peak_private_bytes"])
        self.assertGreater(report["samples"], 0)

        fake = FakeTelemetry(rss=5 * MIB, private=None)
        fake.configure(rss=None)
        monitor = LowRamMonitor(self.fast_limits(), platform="linux", telemetry=fake)
        report = monitor.run(SLEEP, timeout=5)
        self.assertEqual(report["status"], "stopped", report)
        self.assertEqual(report["stop_reason"], "telemetry_unavailable")

        fake = FakeTelemetry(rss=101 * MIB, private=5 * MIB)
        monitor = LowRamMonitor(self.fast_limits(), platform="linux", telemetry=fake)
        report = monitor.run(SLEEP, timeout=5)
        self.assertEqual(report["status"], "stopped", report)
        self.assertEqual(report["stop_reason"], "rss_limit_exceeded")

    def test_windows_fixture_missing_private_is_unavailable_telemetry(self):
        fake = FakeTelemetry(rss=5 * MIB, private=None)
        monitor = LowRamMonitor(self.fast_limits(), platform="win32", telemetry=fake)
        report = monitor.run(SLEEP, timeout=5)
        self.assertEqual(report["status"], "stopped", report)
        self.assertEqual(report["stop_reason"], "telemetry_unavailable")
        self.assertIn("private", report["diagnosis"])

    def test_reserve_and_telemetry_failures_during_run_stop_tree(self):
        fake = FakeTelemetry()
        monitor = LowRamMonitor(self.fast_limits(), platform="win32", telemetry=fake)
        handle = monitor.start(SLEEP)
        fake.configure(available=5 * MIB)
        code = handle.wait(timeout=5)
        report = monitor.report()
        self.assertNotEqual(code, 0)
        self.assertEqual(report["status"], "stopped")
        self.assertEqual(report["stop_reason"], "reserve_below_minimum")
        self.assertPidGone(handle.pid)

        fake = FakeTelemetry()
        monitor = LowRamMonitor(self.fast_limits(), platform="linux", telemetry=fake)
        handle = monitor.start(SLEEP)
        fake.configure(fail_tree=TelemetryUnavailable("tree counter gone"))
        code = handle.wait(timeout=5)
        report = monitor.report()
        self.assertNotEqual(code, 0)
        self.assertEqual(report["status"], "stopped")
        self.assertEqual(report["stop_reason"], "telemetry_unavailable")
        self.assertIn("tree counter gone", report["diagnosis"])
        self.assertPidGone(handle.pid)

    def test_phase_report_and_model_counts(self):
        fake = FakeTelemetry(available=1000 * MIB, rss=1 * MIB, private=1 * MIB)
        monitor = LowRamMonitor(
            LowRamLimits(reserve_mib=10, tree_limit_mib=100, poll_seconds=60),
            platform="win32",
            telemetry=fake,
        )
        with monitor:
            handle = monitor.start(SLEEP, phase="run")
            with monitor.phase("load"):
                monitor.record_load("huge")
                fake.configure(rss=20 * MIB, private=30 * MIB)
                time.sleep(0.01)
            fake.configure(rss=1 * MIB, private=1 * MIB)
            with monitor.phase("inference"):
                monitor.record_call("huge")
                fake.configure(rss=40 * MIB, private=50 * MIB)
                time.sleep(0.01)
            fake.configure(rss=1 * MIB, private=1 * MIB)
            self.assertEqual(monitor.report()["status"], "running")
            self.assertTrue(handle.stop("cancelled"))
            code = handle.wait(timeout=5)
        report = monitor.report()
        json.dumps(report)
        self.assertNotEqual(code, 0)
        self.assertEqual(report["status"], "stopped")
        self.assertEqual(report["stop_reason"], "cancelled")
        self.assertEqual(report["models"], {"huge": {"loads": 1, "calls": 1}})
        self.assertEqual(report["overall"]["peak_private_bytes"], 50 * MIB)
        self.assertEqual(report["overall"]["peak_rss_bytes"], 40 * MIB)
        self.assertEqual(report["overall"]["min_available_bytes"], 1000 * MIB)
        phases = {entry["name"]: entry for entry in report["phases"]}
        self.assertEqual([entry["name"] for entry in report["phases"]], ["run", "load", "inference"])
        self.assertEqual(phases["load"]["peak_private_bytes"], 30 * MIB)
        self.assertEqual(phases["load"]["peak_rss_bytes"], 20 * MIB)
        self.assertEqual(phases["inference"]["peak_private_bytes"], 50 * MIB)
        self.assertEqual(phases["inference"]["peak_rss_bytes"], 40 * MIB)
        self.assertEqual(phases["run"]["peak_private_bytes"], 1 * MIB)
        self.assertGreater(phases["load"]["samples"], 0)
        self.assertGreater(phases["inference"]["samples"], 0)
        for entry in phases.values():
            self.assertGreaterEqual(entry["elapsed_seconds"], 0)
        self.assertGreater(phases["load"]["elapsed_seconds"], 0)

    def test_set_phase_switches_attribution_for_external_markers(self):
        fake = FakeTelemetry(available=1000 * MIB, rss=1 * MIB, private=10 * MIB)
        monitor = LowRamMonitor(
            LowRamLimits(reserve_mib=10, tree_limit_mib=100, poll_seconds=60),
            platform="win32",
            telemetry=fake,
        )
        handle = monitor.start(SLEEP, phase="import")
        monitor.set_phase("load")
        fake.configure(rss=2 * MIB, private=20 * MIB)
        monitor.set_phase("inference")
        fake.configure(rss=3 * MIB, private=30 * MIB)
        monitor.set_phase("tail")
        handle.stop("cancelled")
        handle.wait(timeout=5)
        report = monitor.report()
        phases = {entry["name"]: entry for entry in report["phases"]}
        self.assertEqual(phases["import"]["peak_private_bytes"], 10 * MIB)
        self.assertEqual(phases["load"]["peak_private_bytes"], 20 * MIB)
        self.assertEqual(phases["inference"]["peak_private_bytes"], 30 * MIB)
        self.assertEqual(report["overall"]["peak_private_bytes"], 30 * MIB)

    def test_timeout_cancel_and_custom_stop_release_tree(self):
        fake = FakeTelemetry()
        monitor = LowRamMonitor(self.fast_limits(), platform="win32", telemetry=fake)
        handle = monitor.start(SLEEP)
        started = time.monotonic()
        code = handle.wait(timeout=0.15)
        self.assertLess(time.monotonic() - started, 5)
        report = monitor.report()
        self.assertNotEqual(code, 0)
        self.assertEqual(report["status"], "stopped")
        self.assertEqual(report["stop_reason"], "timeout")
        self.assertPidGone(handle.pid)

        fake = FakeTelemetry()
        monitor = LowRamMonitor(self.fast_limits(), platform="win32", telemetry=fake)
        handle = monitor.start(SLEEP)
        cancel = threading.Event()
        timer = threading.Timer(0.1, cancel.set)
        timer.daemon = True
        self.addCleanup(timer.cancel)
        timer.start()
        code = handle.wait(timeout=5, cancel=cancel)
        report = monitor.report()
        self.assertNotEqual(code, 0)
        self.assertEqual(report["status"], "stopped")
        self.assertEqual(report["stop_reason"], "cancelled")
        self.assertPidGone(handle.pid)

        fake = FakeTelemetry()
        monitor = LowRamMonitor(self.fast_limits(), platform="win32", telemetry=fake)
        handle = monitor.start(SLEEP)
        self.assertTrue(handle.stop("disk_full", "temporary disk is full"))
        code = handle.wait(timeout=5)
        report = monitor.report()
        self.assertNotEqual(code, 0)
        self.assertEqual(report["status"], "stopped")
        self.assertEqual(report["stop_reason"], "disk_full")
        self.assertIn("disk", report["diagnosis"])
        self.assertPidGone(handle.pid)

    def test_limit_stops_whole_tree_including_grandchild(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            parent_script = root / "parent.py"
            child_script = root / "child.py"
            child_pidfile = root / "child.pid"
            grandchild_pidfile = root / "grandchild.pid"
            parent_script.write_text(
                "import subprocess, sys, time\n"
                "from pathlib import Path\n"
                "child = subprocess.Popen([sys.executable, sys.argv[2], sys.argv[3]])\n"
                "Path(sys.argv[1]).write_text(str(child.pid))\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            child_script.write_text(
                "import subprocess, sys, time\n"
                "from pathlib import Path\n"
                "grandchild = subprocess.Popen("
                "[sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                "Path(sys.argv[1]).write_text(str(grandchild.pid))\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            fake = FakeTelemetry()
            monitor = LowRamMonitor(self.fast_limits(), platform="win32", telemetry=fake)
            handle = monitor.start(
                [
                    sys.executable,
                    str(parent_script),
                    str(child_pidfile),
                    str(child_script),
                    str(grandchild_pidfile),
                ]
            )
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and not (
                child_pidfile.exists()
                and grandchild_pidfile.exists()
                and child_pidfile.read_text().strip()
                and grandchild_pidfile.read_text().strip()
            ):
                time.sleep(0.02)
            child_pid = int(child_pidfile.read_text())
            grandchild_pid = int(grandchild_pidfile.read_text())
            fake.configure(private=101 * MIB)
            code = handle.wait(timeout=5)
            report = monitor.report()
            self.assertNotEqual(code, 0)
            self.assertEqual(report["status"], "stopped")
            self.assertEqual(report["stop_reason"], "private_limit_exceeded")
            for pid in {child_pid, grandchild_pid}:
                self.assertPidGone(pid)

    def test_fast_failure_is_not_a_violation_and_orphans_are_cleaned(self):
        with TemporaryDirectory() as temp:
            pidfile = Path(temp) / "child.pid"
            script = (
                "import subprocess, sys\n"
                "from pathlib import Path\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                "Path(sys.argv[1]).write_text(str(child.pid))\n"
                "sys.exit(7)\n"
            )
            fake = FakeTelemetry()
            monitor = LowRamMonitor(self.fast_limits(), platform=None, telemetry=fake)
            report = monitor.run([sys.executable, "-c", script, str(pidfile)], timeout=5)
            self.assertEqual(report["status"], "completed", report)
            self.assertEqual(report["returncode"], 7)
            self.assertIsNone(report["stop_reason"])
            self.assertTrue(report["started"])
            self.assertGreater(len(pidfile.read_text()), 0)
            self.assertPidGone(int(pidfile.read_text()))


class RealProcessTests(MonitorTestBase):
    def test_real_telemetry_light_process_and_clean_exit(self):
        monitor = LowRamMonitor(
            LowRamLimits(reserve_mib=1, tree_limit_mib=4096, poll_seconds=0.02)
        )
        report = monitor.run(
            [sys.executable, "-c", "import time; time.sleep(0.15)"], timeout=5
        )
        self.assertIn(report["platform"], ("win32", "linux"))
        self.assertEqual(report["status"], "completed", report)
        self.assertEqual(report["returncode"], 0)
        self.assertIsNone(report["stop_reason"])
        self.assertTrue(report["started"])
        self.assertGreater(report["samples"], 0)
        self.assertGreater(report["overall"]["peak_rss_bytes"], 0)
        self.assertGreater(report["overall"]["peak_private_bytes"], 0)
        self.assertGreater(report["overall"]["min_available_bytes"], 0)
        self.assertTrue(report["phases"])
        if sys.platform.startswith("win"):
            self.assertEqual(report["containment"], "windows_job")

    def test_real_process_timeout_leaves_no_child(self):
        monitor = LowRamMonitor(
            LowRamLimits(reserve_mib=1, tree_limit_mib=4096, poll_seconds=0.02)
        )
        report = monitor.run(SLEEP, timeout=0.2)
        self.assertEqual(report["status"], "stopped", report)
        self.assertEqual(report["stop_reason"], "timeout")
        self.assertNotEqual(report["returncode"], 0)
        self.assertPidGone(report["pid"])


if __name__ == "__main__":
    unittest.main()

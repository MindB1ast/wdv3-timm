"""Runner policy only: never launch the acceptance suite during discovery."""
import ast
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from audit import pod_linux_acceptance as target


class SelectionTests(unittest.TestCase):
    def test_exact_existing_methods_without_importing_smoke_dependencies(self):
        names = sum(target.GROUPS.values(), ()) + target.LOCAL
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(target.LOCAL, (
            "audit.test_pod_local_smoke.LocalSmokeTest.test_start_restart_and_close",))
        methods = set()
        for module in {name.rsplit(".", 2)[0] for name in names}:
            path = target.ROOT.joinpath(*module.split(".")).with_suffix(".py")
            for case in ast.parse(path.read_text("utf-8")).body:
                if isinstance(case, ast.ClassDef):
                    methods.update(f"{module}.{case.name}.{item.name}" for item in case.body
                                   if isinstance(item, ast.FunctionDef)
                                   and item.name.startswith("test_"))
        self.assertFalse(set(names) - methods)

    def test_requires_exact_success(self):
        class Fixture(unittest.TestCase):
            def test_ok(self):
                pass

            def test_skipped(self):
                self.skipTest("private")

            def test_error(self):
                raise RuntimeError("private")

            @unittest.expectedFailure
            def test_expected(self):
                self.fail()

        with patch.object(sys.modules[__name__], "Fixture", Fixture, create=True):
            # Use the actual id, including the local class name, for success.
            Fixture.__qualname__ = "Fixture"
            prefix = __name__ + ".Fixture.test_"
            self.assertTrue(target._check((prefix + "ok",)))
            self.assertFalse(target._check(()))
            for suffix in ("error", "skipped", "expected", "missing"):
                with self.subTest(suffix=suffix):
                    self.assertFalse(target._check((prefix + "ok", prefix + suffix)))


class WorkerFixture(unittest.TestCase):
    def test_light(self):
        self.assertEqual(2 + 2, 4)

    def wait_for_eof(self):
        # Selected by exact ID only, never by unittest discovery.
        self.assertNotIn(signal.SIGALRM, signal.pthread_sigmask(signal.SIG_BLOCK, set()))
        watcher, = (t for t in threading.enumerate() if t.name == "worker-eof")
        status = Path(f"/proc/self/task/{watcher.native_id}/status").read_text("ascii")
        blocked, = (line.split()[1] for line in status.splitlines() if line.startswith("SigBlk:"))
        self.assertTrue(int(blocked, 16) & (1 << (signal.SIGALRM - 1)))
        Path(os.environ["TMPDIR"], "ready").touch(exist_ok=False)
        time.sleep(8)  # Independent bound in case EOF is ignored.
        self.fail("worker did not cancel")


@unittest.skipUnless(sys.platform == "linux", "real Linux subreaper")
class WorkerTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("WDV3_LINUX_WORKER_EOF") == "1", "opt-in worker EOF")
    def test_real_worker_cancel_by_eof(self):
        ids = ("audit.test_pod_linux_acceptance.WorkerFixture.wait_for_eof",)
        exits = []
        drain = target._drain

        def capture(child, hard_stop):
            code = drain(child, hard_stop)
            exits.append(code)
            return code

        def cancel_when_ready(child, nonce, deadline):
            if child.stdin.write(nonce.encode("ascii")) != 32:
                return "failed"
            while time.monotonic() < deadline and child.poll() is None:
                if ready.exists():
                    return "timeout"  # _finish must close stdin, not signal a PID.
                time.sleep(0.02)
            return "failed"

        with tempfile.TemporaryDirectory() as tmp, patch.object(target, "_monitor", cancel_when_ready), \
                patch.object(target, "_drain", capture):
            parent = os.path.realpath(tmp)
            ready = Path(parent, "ready")
            now = time.monotonic()
            status = target._run_group(ids, parent, None, now + 10, now + 15)
            self.assertEqual(status, "timeout")
            self.assertEqual(exits, [124])  # Only accepted with EMPTY and supervisor exit 0.
            self.assertLess(time.monotonic(), now + 15)

    def test_real_worker_and_empty_proof(self):
        ids = ("audit.test_pod_linux_acceptance.WorkerFixture.test_light",)
        with tempfile.TemporaryDirectory() as tmp, patch.object(target, "_available",
                                                               return_value=2 << 30):
            now = time.monotonic()
            self.assertEqual(target._run_group(ids, os.path.realpath(tmp), None,
                                               now + 15, now + 20), "passed")


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            target.PARENT: "/private", "WDV3_LOCAL_PYTHON": "/ambient",
            "WDV3_LOCAL_INFERENCE": "1", "TOKEN": "secret",
        }))
        self.enterContext(patch.object(sys, "platform", "linux"))
        self.preflight = self.enterContext(patch.object(target, "_preflight"))
        self.free = self.enterContext(patch.object(target, "_available", return_value=1 << 30))
        self.spawn = self.enterContext(patch.object(subprocess, "Popen"))
        self.child = self.spawn.return_value
        self.child.wait.return_value = 0
        self.child.stdin.write.return_value = 32
        self.child.stderr.read.return_value = b"PID 42\nEMPTY\nEXIT 0\n"

        def proof(limit):
            args = self.spawn.call_args.args[0]
            ids = args[args.index(target._WORKER) + 2:]
            nonce = self.child.stdin.write.call_args.args[0].decode("ascii")
            return target._proof(nonce, ids)

        self.child.stdout.read.side_effect = proof

    def test_windows_stops_before_preflight(self):
        with patch.object(sys, "platform", "win32"):
            self.assertEqual(target.run("/secret")["status"], "unsupported")
        self.preflight.assert_not_called()
        self.free.assert_not_called()
        self.spawn.assert_not_called()

    def test_missing_or_refused_parent(self):
        self.preflight.side_effect = PermissionError("/secret")
        self.assertEqual(target.run()["status"], "preflight_failed")
        self.preflight.assert_called_once_with("/private", None)
        del os.environ[target.PARENT]
        self.assertEqual(target.run()["status"], "preflight_failed")
        self.spawn.assert_not_called()

    def test_requires_start_margin_and_known_memory(self):
        self.free.side_effect = [768 << 20, target.MIN_FREE + target.START_MARGIN - 1,
                                 ValueError("private")]
        self.assertEqual(target.run()["status"], "low_ram")
        self.assertEqual(target.run()["status"], "low_ram")
        self.assertEqual(target.run()["status"], "memory_unknown")
        self.spawn.assert_not_called()

    def test_pressure_during_wait_cancels_before_next_group(self):
        self.free.side_effect = [1 << 30] * 4 + [target.MIN_FREE - 1, 1 << 30]
        self.child.wait.side_effect = [subprocess.TimeoutExpired("secret", 0.1), 0]
        self.assertEqual(target.run()["status"], "low_ram")
        self.child.stdin.close.assert_called()
        self.child.kill.assert_not_called()
        self.spawn.assert_called_once()

    def test_low_or_unknown_ram_after_exit_does_not_count_group(self):
        for sample, status in ((0, "low_ram"), (OSError("private"), "memory_unknown")):
            self.free.side_effect = [1 << 30] * 4 + [sample]
            result = target.run()
            self.assertEqual((result["status"], result["passed"]), (status, 0))

    def test_late_preflight_and_spawn_never_release_ticket(self):
        with patch.object(target.time, "monotonic", return_value=0) as clock:
            def late(*args, **kwargs):
                clock.return_value = 416
                return self.child

            self.preflight.side_effect = late
            self.assertEqual(target.run()["status"], "timeout")
            self.spawn.assert_not_called()
            self.preflight.side_effect = None
            clock.return_value = 0
            self.spawn.side_effect = late
            self.assertEqual(target.run()["status"], "timeout")
            self.child.stdin.write.assert_not_called()

    def test_isolated_groups_and_explicit_loopback_only(self):
        result = target.run()
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["passed"], result["planned"])
        self.assertFalse(result["loopback_requested"])
        self.assertEqual(self.spawn.call_count, len(target.GROUPS))
        for call, ids in zip(self.spawn.call_args_list, target.GROUPS.values()):
            self.assertEqual(tuple(call.args[0][-len(ids):]), ids)
            self.assertEqual(set(call.kwargs["env"]), {"PATH", "TMPDIR", target.PARENT})
            for stream in ("stdin", "stdout", "stderr"):
                self.assertEqual(call.kwargs[stream], subprocess.PIPE)
        tickets = [call.args[0] for call in self.child.stdin.write.call_args_list]
        self.assertEqual(len(set(tickets)), len(target.GROUPS))
        result = target.run("/full/python")
        self.assertEqual(result["status"], "passed")
        self.assertTrue(result["loopback_requested"])
        self.assertEqual(self.spawn.call_args.args[0][-1], target.LOCAL[0])
        self.assertEqual(self.spawn.call_args.kwargs["env"]["WDV3_LOCAL_PYTHON"], "/full/python")
        self.assertEqual(self.spawn.call_count, self.child.stdin.write.call_count)

    def test_timeout_requires_subreaper_confirmation(self):
        for drain, proof, status in (
            (0, b"PID 42\nEMPTY\nEXIT 124\n", "timeout"),
            (0, b"PID 42\nEXIT 124\n", "unknown"),
            (subprocess.TimeoutExpired("descendants", 5), b"", "unknown"),
        ):
            with self.subTest(status=status), patch.object(target.time, "monotonic",
                                                          return_value=0) as clock:
                def wait(timeout):
                    if clock.return_value == 0:
                        clock.return_value = 61
                        raise subprocess.TimeoutExpired("secret", timeout)
                    if isinstance(drain, Exception):
                        raise drain
                    return drain

                self.child.wait.side_effect = wait
                self.child.stderr.read.return_value = proof
                self.assertEqual(target.run()["status"], status)
                self.child.kill.assert_not_called()
                self.child.terminate.assert_not_called()

    def test_early_exit_wrong_nonce_or_wrong_composition(self):
        self.child.stdout.read.side_effect = None
        with patch.object(target.secrets, "token_hex", return_value="a" * 32):
            ids = target.GROUPS["supervisor"]
            for code, proof in ((73, b""), (0, b""), (73, target._proof("a" * 32, ids)),
                                (0, target._proof("b" * 32, ids)),
                                (0, target._proof("a" * 32, ids + ids))):
                self.child.stderr.read.return_value = f"PID 42\nEMPTY\nEXIT {code}\n".encode()
                self.child.stdout.read.return_value = proof
                self.assertEqual(target.run()["status"], "failed")

    def test_private_errors(self):
        self.spawn.side_effect = OSError("secret")
        output = StringIO()
        with redirect_stdout(output):
            self.assertNotEqual(target.main(["--local-python", "/private/python"]), 0)
        self.assertEqual(json.loads(output.getvalue()), dict(
            status="unknown", planned=sum(map(len, target.GROUPS.values())) + 1,
            passed=0, loopback_requested=True))

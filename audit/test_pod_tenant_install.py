"""Synthetic trees and simulated subprocesses only."""

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

from audit import pod_tenant_install as target


class Installation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        self.check = base / "check"
        self.audit = self.check / "audit"
        self.audit.mkdir(parents=True)
        self.root = base / "tenant"
        self.root.mkdir()
        for name in ("standalone", "models"):
            (self.root / name).mkdir()
        for name in target.FILES:
            (self.audit / name).write_bytes(b"not executable")
        self.argv = ["/home/test/tenant", "a" * 64, "b" * 64, "c" * 64, "600"]
        self.replace(target, "__file__", str(self.audit / "pod_tenant_install.py"))
        self.replace(target, "_root", return_value=self.root)
        self.replace(target, "_host")
        self.replace(target, "_private")
        self.replace(target, "_readonly")
        self.replace(target, "_venv_files")
        self.space = self.replace(target, "_space")
        self.pin = self.replace(target, "_check_pin", return_value=self.argv[1])
        self.spawn = self.replace(subprocess, "Popen")
        self.spawn.return_value.pid = 42
        self.spawn.return_value.wait.return_value = 0
        self.leader = self.replace(target, "_leader_ok", return_value=True)
        self.replace(signal, "SIGKILL", 9, create=True)
        self.kill = self.replace(os, "killpg", create=True)
        self.kill.side_effect = lambda pid, sig: None if sig else self.gone()

    @staticmethod
    def gone():
        raise ProcessLookupError

    def replace(self, *args, **kwargs):
        p = patch.object(*args, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def test_offline_order_and_receipt(self):
        with patch.dict(os.environ, {"PIP_INDEX_URL": "SECRET", "PYTHONPATH": "SECRET"}):
            receipt = target.install(self.argv)
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["models_sha256"], self.argv[3])
        self.assertNotIn(str(self.root), json.dumps(receipt))
        calls = self.spawn.call_args_list
        verify, create, bootstrap, install, check, runtime, imports, final = [
            c.args[0] for c in calls]
        for c in calls:
            self.assertTrue(c.kwargs["start_new_session"])
            self.assertEqual(c.kwargs["cwd"], self.root / ".install")
            for stream in ("stdin", "stdout", "stderr"):
                self.assertEqual(c.kwargs[stream], subprocess.DEVNULL)
            self.assertNotIn("SECRET", repr(c))
            self.assertEqual(c.kwargs["env"]["PIP_CONFIG_FILE"], "/dev/null")
        self.assertEqual(verify, final)
        self.assertEqual(verify[-5:], [self.audit, self.root / "standalone", self.argv[2],
                                      self.root / "models", self.argv[3]])
        self.assertIn("models.verify", verify[3])
        self.assertIn("code.verify", verify[3])
        self.assertIn("--copies", create)
        self.assertIn("--without-pip", create)
        self.assertIn("ensurepip", bootstrap)
        for cmd in (bootstrap, install, check, runtime, imports):
            self.assertEqual(cmd[:2], [self.root / "wdv3-venv/bin/python", "-IB"])
        for option in ("--no-deps", "--no-cache-dir", "--no-index", "--force-reinstall",
                       "--only-binary=:all:", "--require-hashes"):
            self.assertIn(option, install)
        self.assertEqual(install[-1], self.root / "standalone/requirements-cuda.lock")
        self.assertEqual(check[-1], "check")
        self.assertIn("code.check_runtime()", runtime[3])
        self.assertIn("wdv3_server.tenant_series", imports[3])
        self.assertIn('"manager.optimizer_contract"', imports[3])
        self.assertIn("origin(_runtime", imports[3])
        self.assertEqual(imports[-1], self.root / "standalone/app")
        self.kill.assert_not_called()
        self.assertFalse(target.install(self.argv)["ok"])
        self.assertEqual(self.spawn.call_count, 8)

    def test_substitution_before_import(self):
        self.pin.return_value = "0" * 64
        self.assertEqual(target.install(self.argv)["stage"], "operator")
        self.spawn.assert_not_called()

    def test_existing_even_empty_venv(self):
        (self.root / "wdv3-venv").mkdir()
        self.assertEqual(target.install(self.argv)["stage"], "layout")
        self.spawn.assert_not_called()

    def test_insufficient_space(self):
        self.space.side_effect = OSError("SECRET")
        result = target.install(self.argv)
        self.assertEqual(result["stage"], "inputs")
        self.assertNotIn("SECRET", repr(result))
        self.spawn.assert_not_called()

    def test_failed_manifest_consumes_root(self):
        self.leader.return_value = False
        self.spawn.return_value.wait.return_value = 1
        self.assertEqual(target.install(self.argv)["stage"], "verify")
        self.assertEqual(self.kill.call_args_list, [call(42, signal.SIGKILL), call(42, 0)])
        self.assertFalse((self.root / "wdv3-venv").exists())
        self.assertEqual(target.install(self.argv)["stage"], "layout")
        self.spawn.assert_called_once()

    def test_timeout_kills_group_and_redacts(self):
        self.leader.side_effect = [True] * 3 + [subprocess.TimeoutExpired("SECRET", 1)]
        result = target.install(self.argv)
        self.assertEqual(result["stage"], "install")
        self.assertEqual(result["reason"], "timeout")
        self.assertNotIn("SECRET", repr(result))
        self.assertEqual(self.kill.call_args_list, [call(42, signal.SIGKILL), call(42, 0)])
        self.assertEqual(target.install(self.argv)["stage"], "layout")

    def test_deadline_between_steps(self):
        clock = self.replace(target.time, "monotonic", return_value=100)

        def check_files(venv):
            clock.return_value = 700

        target._venv_files.side_effect = check_files
        result = target.install(self.argv)
        self.assertEqual((result["stage"], result["reason"]), ("ensurepip", "timeout"))
        self.assertEqual(self.spawn.call_count, 2)
        self.kill.assert_not_called()

    def test_failed_signal_preserves_timeout_even_if_leader_reaped(self):
        self.leader.side_effect = TimeoutError("SECRET")
        self.kill.side_effect = [PermissionError("SECRET"), ProcessLookupError()]
        result = target.install(self.argv)
        self.assertFalse(result["cleanup_confirmed"])
        self.assertFalse(result["retryable"])
        self.assertEqual(result["reason"], "timeout")
        self.assertNotIn("SECRET", repr(result))
        self.spawn.return_value.wait.assert_called_once()

    def test_group_still_exists_at_cleanup_deadline(self):
        self.leader.return_value = False
        self.kill.side_effect = None
        clock = self.replace(target.time, "monotonic", return_value=100)
        pause = self.replace(target.time, "sleep")
        pause.side_effect = lambda seconds: setattr(clock, "return_value", 105)
        result = target.install(self.argv)
        self.assertFalse(result["cleanup_confirmed"])
        self.assertEqual(result["reason"], "refused")
        self.assertEqual(self.kill.call_args_list, [call(42, signal.SIGKILL), call(42, 0)])
        self.spawn.return_value.wait.assert_called_once_with(timeout=5)

    def test_failed_reap_preserves_interrupt(self):
        self.leader.side_effect = KeyboardInterrupt
        self.spawn.return_value.wait.side_effect = subprocess.TimeoutExpired("SECRET", 5)
        result = target.install(self.argv)
        self.assertEqual(result["reason"], "interrupted")
        self.assertFalse(result["cleanup_confirmed"])
        self.assertNotIn("SECRET", repr(result))
        self.kill.assert_called_once_with(42, signal.SIGKILL)

    def test_lost_leader_not_signalled(self):
        self.leader.side_effect = ChildProcessError
        self.assertFalse(target.install(self.argv)["cleanup_confirmed"])
        self.kill.assert_not_called()

    def test_final_change_blocks_receipt(self):
        self.leader.side_effect = [True] * 7 + [False]
        result = target.install(self.argv)
        self.assertFalse(result["ok"])
        self.assertEqual(result["stage"], "final")

    def test_check_runtime_and_import_errors_are_fatal(self):
        for count, stage in enumerate(("pip_check", "runtime", "imports"), 5):
            with self.subTest(stage=stage):
                self.root = self.root.with_name(stage)
                self.root.mkdir()
                for name in ("standalone", "models"):
                    (self.root / name).mkdir()
                target._root.return_value = self.root
                self.spawn.reset_mock()
                self.leader.side_effect = [True] * (count - 1) + [False]
                result = target.install(self.argv)
                self.assertEqual(result["stage"], stage)
                self.assertFalse(result["ok"])
                self.assertEqual(self.spawn.call_count, count)


class Boundaries(unittest.TestCase):
    @unittest.skipUnless(hasattr(os, "WNOWAIT"), "Linux waitid")
    def test_leader_status_is_observed_without_reaping(self):
        event = SimpleNamespace(si_code=os.CLD_EXITED, si_status=1)
        with patch.object(os, "waitid", return_value=event) as observe:
            self.assertFalse(target._leader_ok(42, float("inf")))
            observe.assert_called_once_with(os.P_PID, 42, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            event.si_status = 0
            self.assertTrue(target._leader_ok(42, float("inf")))
            event.si_code = os.CLD_KILLED
            self.assertFalse(target._leader_ok(42, float("inf")))

    def test_receipt_write_error_or_short_write_is_terminal(self):
        with patch.object(target, "install", return_value={"ok": True}), \
                patch.object(os, "write") as write, patch("sys.stderr") as stderr:
            write.side_effect = [BrokenPipeError("SECRET"), OSError("SECRET"), 1]
            for _ in range(3):
                self.assertEqual(target.main([]), 2)
            self.assertEqual(write.call_args_list, [call(1, b'{"ok": true}\n')] * 3)
            stderr.write.assert_not_called()

    def test_actual_module_path_must_match(self):
        namespace = {}
        exec(target.ORIGINS, namespace)
        origin = namespace["origin"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            app = root / "app"
            (app / "manager").mkdir(parents=True)
            relative = "manager/optimizer_contract.py"
            expected = app / relative
            expected.touch()
            origin(SimpleNamespace(__file__=str(expected)), app, relative)
            for other in (root / "optimizer_contract.py", app / "other.py"):
                other.touch()
                with self.assertRaises(ValueError):
                    origin(SimpleNamespace(__file__=str(other)), app, relative)

    def test_path(self):
        for raw in ("relative", "/", "/x/../y", "/x//y", "/x/", "/x y", "/" + "a" * 1024):
            with self.assertRaises(ValueError):
                target._root(raw)

    def test_invalid_args(self):
        with patch.object(target, "_host") as host:
            for value in ("0", "7201", "nan", "-1", "600.0"):
                self.assertFalse(target.install(["/x", *["a" * 64] * 3, value])["ok"])
            self.assertFalse(target.install(["/x", "SECRET", "a" * 64, "b" * 64, "1"])["ok"])
            host.assert_not_called()

    @unittest.skipUnless(os.name == "posix", "POSIX permissions")
    def test_operator_inventory_and_readonly(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(target, "_private"):
            check = Path(tmp)
            audit = check / "audit"
            audit.mkdir()
            for name in target.FILES:
                (audit / name).write_bytes(b"x")
                (audit / name).chmod(0o600)
            row = hashlib.sha256(b"x").hexdigest()
            expected = "".join(f"{row}  audit/{name}\n" for name in sorted(target.FILES))
            self.assertEqual(target._check_pin(check), hashlib.sha256(expected.encode()).hexdigest())
            (audit / "pod_cuda_linux.lock").write_bytes(b"changed")
            self.assertNotEqual(target._check_pin(check), hashlib.sha256(expected.encode()).hexdigest())
            (audit / "__init__.py").touch()
            with self.assertRaises(KeyError):
                target._check_pin(check)
            with self.assertRaises(ValueError):
                target._readonly(audit)

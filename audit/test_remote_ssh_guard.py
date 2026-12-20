import asyncio
import threading
from contextlib import chdir, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

from . import remote_bootstrap, remote_ssh as ssh
from .test_remote_ssh_reuse import execute, pin


class Guard(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))

    def test_require_reused_stops_before_install(self):
        plan = remote_bootstrap.plan()
        files = {"code/audit/remote_package_linux.lock": {"sha256": plan["lock_sha256"], "bytes": 1}}
        rental = Mock()
        rental.installation_limits.return_value = {}
        normal, default = ssh.installation_terms(rental, {}, files)
        strict, script = ssh.installation_terms(rental, {}, files, require_reused=True)
        self.assertEqual(normal["bootstrap"], strict["bootstrap"])
        self.assertNotEqual(normal["script_sha256"], strict["script_sha256"])
        self.assertTrue(strict["require_reused"])
        self.assertEqual(default, remote_bootstrap.script())
        scope = {}
        exec(script.rsplit("\nreuse_only(", 1)[0], scope)
        with patch("urllib.request.urlopen", side_effect=AssertionError), \
                patch("subprocess.run", side_effect=AssertionError):
            with self.assertRaisesRegex(SystemExit, "existing environment"):
                scope["reuse_only"](plan)
            self.assertFalse(Path(".wdv3-env").exists())
            base = Path.cwd() / ".wdv3-env"
            base.mkdir()
            scope["_environment_base"] = lambda: base
            with self.assertRaisesRegex(SystemExit, "existing environment"):
                scope["_prepare"](plan)
            with self.assertRaisesRegex(SystemExit, "incomplete"):
                scope["_prepare"](plan)

    async def test_sync_and_async_approvals(self):
        loop_thread = threading.get_ident()
        self.assertTrue(await ssh.approved(lambda t: threading.get_ident() != loop_thread, {}))
        self.assertFalse(await ssh.approved(lambda t: 1, {}))
        self.assertTrue(await ssh.approved(AsyncMock(return_value=True), {}))
        waiting = asyncio.Event()
        task = asyncio.create_task(ssh.approved(lambda t: waiting.wait(), {}))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_cancel_during_legacy_callback_handoff(self):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()
        returned = loop.create_future()

        async def late():
            self.fail("late reply should not execute")

        def callback(_):
            loop.call_soon_threadsafe(started.set)
            release.wait(2)
            coro = late()
            loop.call_soon_threadsafe(returned.set_result, coro)
            return coro

        task = asyncio.create_task(ssh.approved(callback, {}))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        release.set()
        coro = await asyncio.wait_for(returned, 2)
        async with asyncio.timeout(2):
            while coro.cr_frame is not None:
                await asyncio.sleep(.01)

    def test_exact_code_and_verified_import(self):
        files = {"code/audit/test.py": pin(b"x=1")}
        raw = ssh.canonical({"files": files})
        root = Path("wdv3-" + pin(raw)["sha256"])
        (root / "code/audit").mkdir(parents=True)
        (root / "plan.json").write_bytes(raw)
        source = root / "code/audit/test.py"
        source.write_bytes(b"x=1")
        scope = {}
        exec(ssh.CODE_GUARD, scope)
        for extra in ("__init__.py", "test.pyc", "__pycache__", "other.so"):
            path = source.parent / extra
            if extra == "__pycache__":
                path.mkdir()
            else:
                path.touch()
            with self.assertRaises(ValueError):
                scope["use_verified_code"](root)
            with self.assertRaises(ValueError):
                execute(ssh.HASH_SCRIPT, ssh.probe_input(str(root), files))
            path.rmdir() if path.is_dir() else path.unlink()
        import sys
        import types
        with patch.object(sys, "meta_path", sys.meta_path.copy()):
            scope["use_verified_code"](root)
            source.write_bytes(b"x=2")
            mod = types.ModuleType("audit.test")
            sys.meta_path[0].exec_module(mod)
            self.assertEqual(mod.x, 1)
            with self.assertRaisesRegex(ValueError, "checksum"):
                scope["use_verified_code"](root)

    async def test_after_rename_replacement(self):
        name = "code/a.py"
        Path("code").mkdir()
        Path(name).write_bytes(b"safe")
        sftp = Mock()
        sftp.makedirs = AsyncMock()
        sftp.open.return_value = nullcontext(AsyncMock())
        sftp.posix_rename = AsyncMock()
        async def query(_, cmd, data):
            if isinstance(data, dict):
                return {"root/code/a.py": pin(b"evil")["sha256"]}
            return {data[0]: pin(b"safe")["sha256"]} if ".part-" in data[0] else {}
        with patch.object(ssh, "query", query), self.assertRaisesRegex(ValueError, "final remote"):
            await ssh.sync(None, sftp, Path.cwd(), "root", {name: pin(b"safe")}, [name])
        sftp.posix_rename.assert_awaited_once()

import asyncio
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from contextlib import asynccontextmanager
import stat
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from audit.remote_cuda_control import _with_progress, canonical, sha, worker_script


class ProtocolTest(unittest.TestCase):
    def test_noisy_loader(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        raw = canonical({"files": {"code/test.py": {"bytes": 0, "sha256": sha(b"")}}})
        root = root / ("wdv3-" + sha(raw))
        (root / "code").mkdir(parents=True)
        (root / "plan.json").write_bytes(raw)
        (root / "code/test.py").touch()
        setup = f"""
import sys
sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
from audit import remote_cuda
def loader(*args):
    import os
    print("Loading YOLO model from local path")
    os.write(1, b'native log')
    return dict(complete=True)
remote_cuda.run = loader
"""
        proc = subprocess.run([sys.executable, "-I", "-B", "-c", setup + worker_script(str(root))],
                              input='{"binding":{},"confirmation":"fixture"}',
                              text=True, capture_output=True, check=True, timeout=30)
        self.assertEqual(json.loads(proc.stdout), {"complete": True})
        self.assertIn("Loading YOLO", proc.stderr)
        self.assertIn("native log", proc.stderr)


class ProgressTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.permit = dict(package_sha256="b" * 64, expires=time.time() + 10)
        self.pin = sha(canonical(self.permit))
        self.head = canonical(dict(event="consumed", digest=self.pin, permit=self.permit)) + b"\n"
        self.stage = b'{"event":"published","key":"stage-1"}\n'
        self.log = b""
        self.closed = False
        self.run = AsyncMock()

    @asynccontextmanager
    async def start_sftp_client(self):
        try:
            yield self
        finally:
            self.closed = True

    async def lstat(self, path):
        if not path.endswith("cuda.jsonl"):
            return SimpleNamespace(permissions=stat.S_IFDIR)
        if not self.log:
            raise FileNotFoundError
        return SimpleNamespace(permissions=stat.S_IFREG, size=len(self.log))

    @asynccontextmanager
    async def open(self, path, mode):
        yield SimpleNamespace(read=AsyncMock(return_value=self.log))

    async def drive(self, callback, timeout=1):
        return await _with_progress(self, "worker", "input", self.permit, self.pin, callback,
                                    interval=.001, timeout=timeout)

    async def test_incremental_then_final_before_close(self):
        pulled = asyncio.Event()
        snapshots = []

        async def run(*args, **kwargs):
            self.log = self.head + self.stage[:-1]
            await asyncio.sleep(.01)
            self.log += b"\n"
            await asyncio.wait_for(pulled.wait(), 1)
            self.log += b'{"event":"complete"}\n'
            return "finished"

        async def progress(sftp, permit, pin):
            self.assertIs(sftp._client, self)
            self.assertFalse(self.closed)
            self.assertEqual((permit, pin), (self.permit, self.pin))
            snapshots.append(self.log)
            pulled.set()

        self.run.side_effect = run
        self.assertEqual(await self.drive(progress), "finished")
        self.assertEqual(snapshots, [self.head + self.stage, self.log])
        self.assertTrue(self.closed)
        self.run.assert_awaited_once()

    async def test_final_partial_pull_does_not_report_success(self):
        self.log = self.head + self.stage + b'{"event":"comp'
        callback = AsyncMock()
        with self.assertRaisesRegex(ValueError, "unfinished"):
            await self.drive(callback)
        callback.assert_awaited_once()
        self.run.assert_awaited_once()

    async def test_failed_worker_still_pulls(self):
        self.log = self.head + self.stage + b'{"event":"stopped"}\n'
        self.run.side_effect = RuntimeError("oom")
        callback = AsyncMock()
        with self.assertRaisesRegex(RuntimeError, "oom"):
            await self.drive(callback)
        callback.assert_awaited_once()
        self.run.assert_awaited_once()

    async def test_stalled_pull_has_timeout_no_restart(self):
        self.permit["expires"] = time.time() + .25
        self.pin = sha(canonical(self.permit))
        self.head = canonical(dict(event="consumed", digest=self.pin, permit=self.permit)) + b"\n"
        self.log = self.head + self.stage
        waiting = asyncio.Event()

        async def wait(*args, **kwargs):
            await waiting.wait()

        self.run.side_effect = wait
        with self.assertRaises(TimeoutError):
            await self.drive(wait, timeout=.03)
        self.assertTrue(self.closed)
        self.run.assert_awaited_once()

    async def test_callback_can_span_multiple_network_timeouts(self):
        self.log = self.head + self.stage + b'{"event":"complete"}\n'

        async def pull(sftp, *_):
            await asyncio.sleep(.12)
            async with sftp.open("cuda.jsonl", "rb") as stream:
                self.assertEqual(await stream.read(1024), self.log)
            with self.assertRaises(ValueError):
                async with sftp.open("cuda.jsonl", "wb"):
                    self.fail()

        await self.drive(pull, timeout=.05)
        self.run.assert_awaited_once()

    async def test_network_timeout_before_deadline(self):
        self.log = self.head + self.stage + b'{"event":"complete"}\n'

        async def pull(sftp, *_):
            async def stall(path):
                await asyncio.Event().wait()
            self.lstat = stall
            await sftp.lstat("cuda.jsonl")

        with self.assertRaises(TimeoutError):
            await self.drive(pull, timeout=.05)
        self.run.assert_awaited_once()

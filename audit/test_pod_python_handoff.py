"""Offline live/receiver contract: real metadata, miniature binary stream."""
import ast
import asyncio
import hashlib
import json
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from audit import pod_python_live as live, pod_python_receiver as receiver


def digest(data):
    return hashlib.sha256(data).hexdigest()


class HandoffTests(unittest.TestCase):
    def check_command(self, cmd, expected):
        self.assertLess(len(cmd.encode("ascii")), 128 * 1024)  # Linux MAX_ARG_STRLEN
        argv = shlex.split(cmd)
        self.assertEqual(argv[-4:-1], ["/usr/bin/python3", "-ISB", "-c"])
        source = argv[-1]
        compile(source, "<linux-receiver>", "exec")
        call = ast.parse(source).body[-1].value
        self.assertEqual(call.func.id, "_receive")
        self.assertEqual(tuple(map(ast.literal_eval, call.args)), expected)

    def test_real_pack_metadata_only(self):
        root = Path.home() / ".wdv3/python-cu126-r1"
        if not root.exists():
            self.skipTest("local cu126 pack unavailable")
        raw = (root / "manifest.json").read_bytes()
        names = [*json.loads(raw)["files"], "manifest.json"]
        sizes = {name: (root / name).stat().st_size for name in names}
        args = SimpleNamespace(pack=root, manifest_sha256=digest(raw),
                               install_sha256=digest((root / "install.py").read_bytes()))
        expected = args.manifest_sha256, args.install_sha256, sizes, live.SECONDS
        with patch.object(receiver, "command", side_effect=StopIteration) as build:
            with self.assertRaises(StopIteration):
                live.prepare(args, {}, lambda: None)
            build.assert_called_once_with(*expected)
        self.check_command(receiver.command(*build.call_args.args), expected)

    def test_binary_exchange(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "wheels").mkdir()
            files = {f"wheels/{i}.whl": bytes([i, 0, 255]) for i in range(72)}
            pins = {k: dict(file=Path(k).name, sha256=digest(v)) for k, v in files.items()}
            files.update({"install.py": b"script", "requirements-cuda.lock": b"lock",
                          "python.tar.gz": b"\x00\n\xff"})
            files["manifest.json"] = json.dumps({
                "schema": "wdv3-python-cu126-v1", "release_sha256": "a" * 64,
                "files": {k: digest(v) for k, v in files.items()},
            }).encode()
            for name, data in files.items():
                (root / name).write_bytes(data)
            args = SimpleNamespace(pack=root, manifest_sha256=digest(files["manifest.json"]),
                                   install_sha256=digest(files["install.py"]))
            report = {}
            with patch.object(live.standalone, "_policy", return_value=(pins, b"lock")):
                sizes, blocks = live.prepare(args, report, lambda: None)
            self.assertEqual(sizes, {k: len(v) for k, v in files.items()})
            expected = args.manifest_sha256, args.install_sha256, sizes, live.SECONDS - 1
            cmd = receiver.command(*expected)
            self.check_command(cmd, expected)
            payload = b"".join(files[k] for k in sorted(files))
            self.assertEqual(report["bytes"], len(payload))
            self.assertLessEqual(len(payload) + len(cmd.encode("ascii")), report["upload_bytes"])

            conn = MagicMock()
            proc = conn.create_process.return_value.__aenter__.return_value
            proc.stdin = MagicMock()
            proc.stdin.drain = AsyncMock()
            eof = asyncio.Event()
            chunks = iter([b'{"success":true,', b'"stage":"passed"}\n', b""])

            async def read_reply(size):
                # 76 sleeps rounded to ~16 ms on Windows can exceed 1 s.
                # Guard against missing EOF, allowing for scheduler and disk delays.
                await asyncio.wait_for(eof.wait(), timeout=10)
                return next(chunks)

            proc.stdout.read = read_reply
            proc.stderr.read = AsyncMock(return_value=b"")
            proc.exit_status = 0
            wire = bytearray()
            proc.stdin.write.side_effect = wire.extend

            def finish():
                self.assertEqual(wire, payload)
                eof.set()

            proc.stdin.write_eof.side_effect = finish
            with patch.object(receiver, "summary", wraps=receiver.summary) as parse:
                asyncio.run(live.exchange(conn, cmd, root, dict(reversed(sizes.items())),
                                          blocks, lambda force=False: None, report))
                parse.assert_called_once_with(b'{"success":true,"stage":"passed"}\n')
            self.assertEqual(conn.create_process.call_args.args, (cmd,))
            proc.stdin.write_eof.assert_called_once_with()
            self.assertEqual(wire, payload)
            self.assertEqual(report["uploaded"], len(payload))
            self.assertEqual(report["receiver"], {"success": True, "stage": "passed"})

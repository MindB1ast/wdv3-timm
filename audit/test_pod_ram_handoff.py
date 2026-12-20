"""Exercise the generated RAM gate and SSH byte stream without running Linux."""
import ast
import asyncio
from contextlib import nullcontext
import hashlib
import io
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock

from wdv3_server.runtime import cgroup_available
from . import pod_model_probe, pod_python_live as live, pod_python_receiver as receiver
from .test_pod_python_receiver import bundle, models


ACK = b"WDV3-RAM-OK-v1\n"
MINIMUM = (2 << 30) + (768 << 20)


def embedded(cmd, directory):
    tree = ast.parse(shlex.split(cmd)[-1])
    # Never execute the installer entry point.
    tree.body = [node for node in tree.body if isinstance(node, ast.Assign)
                 or isinstance(node, ast.FunctionDef) and node.name in ("_ram", "_memory_gate")]
    # Keep the live-path checks inside cgroup_available intact: the fixture
    # is not a Linux mount. Replace its defaults and the diagnostic paths only.
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("cgroup_available", "_memory_gate"):
            target = node.args if node.name == "cgroup_available" else node
            for value in ast.walk(target):
                if isinstance(value, ast.Constant) and value.value in (
                        "/proc/meminfo", "/proc/self/cgroup", "/sys/fs/cgroup"):
                    value.value = str(directory / value.value.lstrip("/"))

    scope = {}
    exec(compile(tree, "<receiver>", "exec"), scope)
    # Capture the actual nested function with its fixture defaults.
    gate = scope["_memory_gate"]
    scope["_memory_gate"] = Mock(wraps=gate)
    out = io.BytesIO()
    refusal = scope["_ram"](out)
    return refusal, out.getvalue(), scope["_memory_gate"].call_args.args[0]


class RamHandoff(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        manifest, script, self.sizes, pack = bundle()
        extra, suffix = models()
        self.cmd = receiver.command(manifest, script, self.sizes, 10, extra=extra)
        self.payload = pack + suffix
        self.entries = {}
        offset = 0
        for name in sorted(self.sizes) + sorted(extra):
            size = self.sizes[name] if name in self.sizes else extra[name][0]
            data = self.payload[offset:offset + size]
            offset += size
            pin = hashlib.sha256(data)
            self.entries[name] = live.Entry(self.root / name, size, pin.hexdigest(),
                                            [pin.digest()] if size else [])
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def gate(self, version, used):
        base = self.root / version
        membership = base / "proc/self/cgroup"
        membership.parent.mkdir(parents=True, exist_ok=True)
        (base / "proc/meminfo").write_text("MemAvailable: 8388608 kB\n")
        root = base / "sys/fs/cgroup"
        if version == "v1":
            membership.write_text("4:memory:/tenant\n")
            parent = root / "memory"
            cap, usage = "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            membership.write_text("0::/tenant\n")
            parent = root
            cap, usage = "memory.max", "memory.current"
        leaf = parent / "tenant"
        leaf.mkdir(parents=True, exist_ok=True)
        (leaf / cap).write_text("max" if version == "v2" else str(6 << 30))
        (leaf / usage).write_text("0")
        (parent / cap).write_text(str(MINIMUM))
        (parent / usage).write_text(used)
        refusal, raw, available = embedded(self.cmd, base)
        if used == "bad":
            with self.assertRaises(ValueError):
                cgroup_available(8 << 30, root, membership)
            with self.assertRaises(ValueError):
                available(8 << 30)
        else:
            expected = cgroup_available(8 << 30, root, membership)
            self.assertEqual(expected, MINIMUM - int(used))
            self.assertEqual(available(8 << 30), expected)
        if used != "0":
            self.assertEqual(raw, b"")
            return refusal.encode("ascii")
        self.assertIsNone(refusal)
        self.assertEqual(raw, ACK)
        return raw

    async def exchange(self, chunks, terminal=None):
        stdout = asyncio.StreamReader()
        if terminal is None:
            stdout.feed_eof()
        stdin = Mock(drain=AsyncMock())

        async def read(limit):
            if chunks:
                chunk = chunks.pop(0)
                self.assertLessEqual(len(chunk), limit)
                return chunk
            return await stdout.read(limit)

        def finish():
            stdout.feed_data(terminal)
            stdout.feed_eof()

        stdin.write_eof.side_effect = finish if terminal else None
        proc = Mock(stdin=stdin, stdout=Mock(read=read), exit_status=0, wait_closed=AsyncMock())
        proc.stderr.read = AsyncMock(return_value=b"")
        conn = Mock()
        conn.create_process.return_value = nullcontext(proc)
        report = {}
        call = live.exchange(conn, self.cmd, self.root, self.sizes, self.entries, Mock(), report)
        if terminal:
            await asyncio.wait_for(call, 5)
            self.assertEqual(b"".join(c.args[0] for c in stdin.write.call_args_list), self.payload)
            stdin.write_eof.assert_called_once_with()
            self.assertEqual(report["receiver"], receiver.model_summary(terminal))
        else:
            with self.assertRaises((ValueError, ExceptionGroup)) as caught:
                await call
            if isinstance(caught.exception, ExceptionGroup):
                self.assertIsNone(caught.exception.split(ValueError)[1])
            stdin.write.assert_not_called()
            stdin.write_eof.assert_not_called()
            self.assertEqual(report["uploaded"], 0)
        conn.create_process.assert_called_once()
        self.assertEqual(conn.create_process.call_args.args, (self.cmd,))
        return report

    def test_fragmented_ack_at_reserve(self):
        terminal = pod_model_probe._wire(dict(success=True, stage="passed", probe=pod_model_probe._SUCCESS)) + b"\n"
        for version in ("v1", "v2"):
            ack = self.gate(version, "0")
            asyncio.run(self.exchange([ack[:3], ack[3:-1], ack[-1:]], terminal))

    def test_negative_before_upload(self):
        for version in ("v1", "v2"):
            for used, stage in (("bad", "memory_unknown"), ("1", "memory_low")):
                with self.subTest(version=version, stage=stage):
                    raw = self.gate(version, used)
                    result = receiver.model_summary(raw)
                    self.assertEqual(result["stage"], stage)
                    self.assertEqual(result["memory"]["cgroup"], version)
                    report = asyncio.run(self.exchange([raw[:7], raw[7:-1], raw[-1:]]))
                    self.assertEqual(report["receiver"], result)

    def test_buffered_terminal_cannot_authorize_upload(self):
        ack = self.gate("v2", "0")
        negative = self.gate("v2", "1")
        for chunks in ([ack + negative], [ack[:-1], ack[-1:] + negative],
                       [ack, negative[:10], negative[10:]]):
            with self.subTest(chunks=tuple(chunks)):
                asyncio.run(self.exchange(chunks))

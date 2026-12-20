"""No socket, CUDA, tenant or model files required."""
import io
from functools import partial
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from audit import pod_model_probe as probe


class ProbeTests(unittest.TestCase):
    def test_real_available_cgroup_and_reserve(self):
        import psutil
        from wdv3_server import runtime
        from wdv3_server.manifest import RESERVE

        config = dict(workspace=dict(ram=2 << 30))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            membership = root / "membership"
            membership.write_text("0::/tenant\n")
            tenant = root / "tenant"
            tenant.mkdir()
            read = partial(runtime.cgroup_available, root=root, membership=membership)
            with patch.object(runtime, "cgroup_available", read), patch.object(sys, "platform", "linux"), \
                    patch.object(psutil, "virtual_memory", return_value=Mock(available=16 << 30)):
                self.assertEqual(probe._preflight(config), "cgroup_available")
                (tenant / "memory.max").write_text("max")
                (root / "memory.max").write_text(str((2 << 30) + RESERVE))
                (root / "memory.current").write_text("1")
                self.assertEqual(probe._preflight(config), "preflight_memory")
                (root / "memory.current").write_text("0")
                self.assertIsNone(probe._preflight(config))

    def test_refusals_are_closed_and_distinct(self):
        for reason in ("memory", "low_ram", "cuda_unavailable"):
            stage = probe._REFUSALS[probe._wire(dict(refused=reason)) + b"\n"]
            msg = probe.summary(probe._wire(dict(success=False, stage=stage)))
            self.assertEqual(msg["stage"], "startup_" + reason)
        self.assertNotIn(b'{"refused":"secret"}\n', probe._REFUSALS)

    def test_summary_closed_schema(self):
        raw = probe._wire(probe._SUCCESS)
        self.assertTrue(probe.summary(raw + b"\n")["success"])
        for bad in (b"", raw + b"\n" + raw, raw + b" " * 4096,
                    raw.replace(b"401", b"401.0"), raw.replace(b"true", b"1"),
                    raw.replace(b'"cuda"', b'"cpu"'), raw.replace(b'"face":true,', b""),
                    b'{"success":true,"stage":"smoke"}', b'{"stage":"secret","success":false}',
                    b'{"stage":"auth","success":false,"token":"secret"}',
                    b'{"stage":"auth","success":true,"success":false}'):
            with self.assertRaises(ValueError) as caught:
                probe.summary(bad)
            self.assertNotIn("secret", str(caught.exception))

    def test_bad_args_never_echoed(self):
        result = subprocess.run([sys.executable, "-IB", str(Path(probe.__file__)), "--secret"],
                                capture_output=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stderr, b"")
        self.assertEqual(result.stdout.count(b"\n"), 1)
        self.assertEqual(probe.summary(result.stdout), dict(success=False, stage="setup"))

    def test_no_token_sent_to_unverified_socket(self):
        child = Mock(pid=42)
        child.poll.return_value = None
        with patch.object(probe.http.client, "HTTPConnection") as factory, \
                patch("psutil.Process") as process, \
                patch.object(probe.time, "monotonic", side_effect=[0, 0, 5]), \
                patch.object(probe.time, "sleep"):
            process.return_value.net_connections.return_value = []
            with self.assertRaises(ValueError):
                probe._request(child, 1234, "secret", "health")
            factory.return_value.request.assert_not_called()
            factory.return_value.close.assert_called_once()

    def test_cold_forwards_required_even_without_boxes(self):
        stages = [dict(stage="wd_full", status="computed")]
        stages.extend(dict(stage="yolo_geometry", source=name, status="computed")
                      for name in ("Person", "Face"))
        counts = dict(wd_load=1, wd_inference=1, yolo_load=2, yolo_inference=2)
        probe._evidence(dict(stages=stages), dict(counters=[counts]))
        for key in counts:
            with self.assertRaises(ValueError):
                probe._evidence(dict(stages=stages), dict(counters=[dict(counts, **{key: 0})]))
        for stage in stages:
            with patch.dict(stage, status="reused"), self.assertRaises(ValueError):
                probe._evidence(dict(stages=stages), dict(counters=[counts]))

    def test_timeout_cannot_count_as_shutdown(self):
        child = Mock(stdin=io.BytesIO(), stdout=io.BytesIO())
        child.wait.side_effect = [subprocess.TimeoutExpired("probe", 30), -9]
        child.poll.return_value = None
        with self.assertRaises(subprocess.TimeoutExpired):
            probe._stop(child, started=True)
        self.assertTrue(child.stdin.closed)
        child.kill.assert_called_once()
        self.assertEqual(child.wait.call_count, 2)

import hashlib
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from . import pod_tenant_probe as probe


class Probe(unittest.TestCase):
    def test_metrics(self):
        data = {"cgroup": "0::/", "memory.max": "1024", "memory.current": "900",
                "cpu.max": "50000 100000"}
        read = lambda path: data.get(path.name, "invalid")
        self.assertEqual(probe.cgroup(read)["memory_headroom_bytes"], 124)
        data["memory.max"] = "max"
        self.assertIsNone(probe.cgroup(read)["memory_headroom_bytes"])
        data["cgroup"] = "0::/private"
        self.assertNotIn("private", str(probe.cgroup(read)))

    def test_one_shot(self):
        factory = MagicMock()
        server = factory.return_value.__enter__.return_value
        conn = MagicMock()
        server.accept.return_value = conn, ("127.0.0.1", 1)
        messages = []
        report = probe.listen({}, messages.append, factory)
        server.bind.assert_called_once_with(("127.0.0.1", 8189))
        server.accept.assert_called_once()
        self.assertTrue(report["probe_sent"])
        token, = conn.sendall.call_args.args
        challenge, = messages
        self.assertEqual(challenge["sha256"], hashlib.sha256(token).hexdigest())
        args = ("fixture", "operator", 22, Path.cwd() / "pins", challenge["sha256"])
        exchange = Mock(return_value=token)
        self.assertTrue(probe.verify(*args, challenge["expires"], exchange)["ssh_direct_tcpip"])
        cmd = exchange.call_args.args[0]
        self.assertIn("-oStrictHostKeyChecking=yes", cmd)
        self.assertEqual(cmd[-3:], ["-W", "127.0.0.1:8189", "operator@fixture"])
        exchange.return_value = b"x"*33
        self.assertFalse(probe.verify(*args, challenge["expires"], exchange)["ssh_direct_tcpip"])
        with self.assertRaises(ValueError):
            probe.verify(*args, 0, exchange)
        self.assertEqual(exchange.call_count, 2)

    def test_unknowns(self):
        with patch.object(probe.sys, "platform", "linux"), \
                patch.object(probe.os, "geteuid", create=True, return_value=1), \
                patch.object(probe.os, "getegid", create=True, return_value=1), \
                patch.object(probe, "cgroup", return_value={}), \
                patch.object(probe, "directory", return_value={}), \
                patch.object(probe, "codecs", return_value=None), \
                patch.object(Path, "stat", side_effect=PermissionError):
            report = probe.snapshot()
        self.assertFalse(report["linux_prepare_authorized"])
        for key in ("running_image_digest", "loopback_bind", "ssh_direct_tcpip"):
            self.assertIsNone(report[key])
        self.assertIsNone(report["cuda"]["usable"])

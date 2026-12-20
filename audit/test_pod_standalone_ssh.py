"""Exercise bootstrap and actual SSHTransport HTTP framing with in-memory pipes."""
from dataclasses import asdict, replace
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import Mock, patch

from manager.optimizer_contract import validate_profile
from manager.pod_client import canonical
from wdv3_server import standalone
from wdv3_server.contract import PROTOCOL, Plan, digest
from wdv3_server.manifest import LIMITS, Original
from .pod_standalone_ssh import StandaloneSSHServer


class _Process:
    def __init__(self, response):
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO(response)
        self.status = None
        self.exit_code = 0

    def poll(self):
        return self.status

    def kill(self):
        self.status = -9

    def wait(self, timeout):
        if not self.stdin.closed or timeout <= 0:
            raise AssertionError
        self.status = self.exit_code
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stdout.close()


class StandaloneSSHTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory())).resolve()
        pin = "[gpu]:2222 ssh-ed25519 AAAA"
        self.hosts = directory / "hosts"
        self.hosts.write_text(pin, encoding="ascii")
        node = sha256(f"operator@{pin}:8189".encode()).hexdigest()
        self.args = dict(host="gpu", ssh_port=2222, user="operator", known_hosts=self.hosts,
                         identity=directory / "key", expected_node=node, root="/home/operator",
                         versions_sha256="b" * 64, timeout=3)
        profile = validate_profile(dict(
            schema_version=1, name="ready", detectors=[],
            tagger=dict(model="vit", labels_sha256="d"*64, weights_sha256="c"*64),
            full=dict(gen_threshold=.6, char_threshold=.7)))
        entry = Original("1"*32, "2"*64, 10, "jpg", 2, 2)
        self.plan = Plan(PROTOCOL, "a"*32, 1, "tag", "ordinary", None,
                         (entry.commitment,), (1,), digest([profile]), LIMITS, "b"*64, "d"*64)
        self.config = dict(session_id=self.plan.session_id, generation=1, device="cuda",
                           directory=f"/home/operator/sessions/{self.plan.session_id}-1",
                           wd_models="/home/operator/models/wd", yolo_models="/home/operator/models/yolo",
                           workspace=dict(ram=100, vram=100), entries=[asdict(entry)], profile=profile)
        ids = dict(session_id=self.plan.session_id, generation=1, journal_id="e"*32)
        self.ready = dict(ids, pid=123, port=8189, device="cuda", plan_sha256=self.plan.sha256,
                          versions_sha256=self.plan.versions_sha256)
        self.health = dict(ids, protocol=PROTOCOL, ready=True)
        self.calls = []
        self.popen = self.enterContext(patch.object(subprocess, "Popen", side_effect=self.spawn))

    def spawn(self, args, **kwargs):
        if "-W" in args:
            body = json.dumps(self.health).encode()
            raw = f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
        else:
            raw = self.ready if isinstance(self.ready, bytes) else json.dumps(self.ready).encode() + b"\n"
        proc = _Process(raw)
        self.calls.append((args, kwargs, proc))
        return proc

    def test_control_and_direct_tcpip(self):
        with StandaloneSSHServer(**self.args) as server:
            self.assertEqual(server.start(self.config), self.ready)
            self.assertEqual(server.plan, self.plan)
            self.assertEqual(server.node, self.args["expected_node"])
            server.verify()
            (cmd, _, control), (api, _, tunnel) = self.calls
            self.assertNotIn("-W", cmd)
            self.assertIn("cd /home/operator/standalone/app;", cmd[-1])
            self.assertIn("/home/operator/wdv3-venv/bin/python -E -s -B -m wdv3_server.standalone remote", cmd[-1])
            self.assertEqual(api[-3:], ["-W", "127.0.0.1:8189", "operator@gpu"])
            line = control.stdin.getvalue()
            self.assertEqual(line.count(b"\n"), 1)
            data = json.loads(line)
            token = data["token"]
            self.assertRegex(token, "^[a-f0-9]{64}$")
            self.assertEqual(data, dict(token=token, config=self.config))
            channel = server.transport
            self.assertNotIn(token, repr(channel))
            for args, kwargs, _ in self.calls:
                self.assertIn("-oStrictHostKeyChecking=yes", args)
                self.assertIn("-oGlobalKnownHostsFile=none", args)
                self.assertIn("-T", args)
                self.assertNotIn(token, repr((args, kwargs)))
                self.assertNotIn(self.plan.session_id, repr(args))
                self.assertEqual(kwargs["stderr"], subprocess.DEVNULL)
            request = tunnel.stdin.getvalue()
            self.assertTrue(request.startswith(b"GET /v1/health HTTP/1.1\r\n"))
            self.assertIn(f"Authorization: Bearer {token}\r\n".encode(), request)
        self.assertTrue(control.stdin.closed)
        self.assertEqual(control.status, 0)
        self.assertIsNone(server.transport)
        with self.assertRaises(RuntimeError):
            channel.request("GET", "/v1/health")
        with self.assertRaises(ValueError):
            server.start(self.config)
        self.assertEqual(len(self.calls), 2)

    def test_bootstrap_limit_includes_lf(self):
        limit = 4 * 1024 * 1024
        profile = self.config["profile"]
        envelope = dict(token="0"*64, config=self.config)
        profile["description"] = "x" * (limit - len(canonical(envelope)) - 1)
        self.ready["plan_sha256"] = replace(self.plan, profiles_sha256=digest([profile])).sha256
        with StandaloneSSHServer(**self.args) as server:
            server.start(self.config)
            line = self.calls[0][2].stdin.getvalue()
        self.assertEqual(len(line), limit)
        self.assertTrue(line.endswith(b"\n"))
        profile["description"] += "x"
        oversized = canonical(envelope) + b"\n"
        self.assertEqual(len(oversized), limit + 1)
        with self.assertRaises(ValueError):
            StandaloneSSHServer(**self.args).start(self.config)
        self.assertEqual(len(self.calls), 2)
        # Exercise the actual remote parser with Linux path semantics also on Windows.
        with patch.object(standalone.sys, "platform", "linux"), \
                patch.object(standalone, "Path", PurePosixPath):
            token, config = standalone.read_bootstrap(io.BytesIO(line), "remote")
            self.assertEqual(canonical(dict(token=token, config=config)) + b"\n", line)
            for invalid in (oversized, line[:-1]):
                with self.assertRaises(ValueError):
                    standalone.read_bootstrap(io.BytesIO(invalid), "remote")

    def test_reject_before_launch(self):
        for change in (dict(root="/home/x;id"), dict(root="/tmp/../opt"), dict(root="C:/app"),
                       dict(versions_sha256=None), dict(timeout=float("nan")), dict(timeout=0),
                       dict(expected_node="0"*64)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                StandaloneSSHServer(**dict(self.args, **change)).start(self.config)
        for change in (dict(directory="/tmp/work"), dict(role="search"), dict(device="cpu"),
                       dict(wd_models="/other"), dict(generation=True), dict(entries=[])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                StandaloneSSHServer(**self.args).start(dict(self.config, **change))
        self.assertFalse(self.calls)

    def test_unverified_ready_never_opens_tunnel(self):
        valid = self.ready
        for self.ready in (dict(valid, port=80), dict(valid, device="cpu"), dict(valid, generation=True),
                           dict(valid, versions_sha256="0"*64), dict(valid, plan_sha256="0"*64),
                           dict(valid, extra=True), b'{"pid":1,"pid":2}\n', b"private detail\n",
                           b"x"*8193 + b"\n"):
            server = StandaloneSSHServer(**self.args)
            with self.assertRaisesRegex(RuntimeError, "^standalone SSH startup refused$"):
                server.start(self.config)
            self.assertIsNone(server.transport)
            self.assertEqual(len(self.calls), 1)
            self.assertTrue(self.calls.pop()[2].stdin.closed)

    def test_health_mismatch_revokes_access(self):
        self.health["journal_id"] = "0"*32
        server = StandaloneSSHServer(**self.args)
        with self.assertRaises(RuntimeError):
            server.start(self.config)
        self.assertIsNone(server.transport)
        self.assertTrue(self.calls[0][2].stdin.closed)
        self.assertEqual(len(self.calls), 2)
        self.assertNotIn(b"PUT ", self.calls[1][2].stdin.getvalue())

    def test_changed_pin_blocks_original_before_read(self):
        with StandaloneSSHServer(**self.args) as server:
            server.start(self.config)
            self.hosts.write_text("[gpu]:2222 ssh-ed25519 BBBB", encoding="ascii")
            blocks = iter([b"0123456789"])
            with self.assertRaises(RuntimeError):
                server.transport.put("1"*32, self.plan.sha256, 10, blocks, time.monotonic()+3)
            self.assertEqual(next(blocks), b"0123456789")
            self.assertEqual(len(self.calls), 2)

    def swap_pin_on_spawn(self, args, **kwargs):
        proc = self.spawn(args, **kwargs)
        proc.stdin.write = Mock(wraps=proc.stdin.write)
        self.hosts.write_text("[gpu]:2222 ssh-ed25519 BBBB", encoding="ascii")
        return proc

    def test_pin_changed_after_control_spawn_blocks_bootstrap(self):
        self.popen.side_effect = self.swap_pin_on_spawn
        with StandaloneSSHServer(**self.args) as server:
            with self.assertRaises(RuntimeError):
                server.start(self.config)
            self.assertIsNone(server.transport)
        self.assertEqual(len(self.calls), 1)
        proc = self.calls[0][2]
        proc.stdin.write.assert_not_called()
        self.assertTrue(proc.stdin.closed)

    def test_pin_changed_after_tunnel_spawn_blocks_headers_and_original(self):
        with StandaloneSSHServer(**self.args) as server:
            server.start(self.config)
            self.popen.side_effect = self.swap_pin_on_spawn
            blocks = iter([b"0123456789"])
            with self.assertRaises(RuntimeError):
                server.transport.put("1"*32, self.plan.sha256, 10, blocks, time.monotonic()+3)
            self.assertEqual(len(self.calls), 3)
            self.calls[-1][2].stdin.write.assert_not_called()
            self.assertEqual(next(blocks), b"0123456789")

    def test_wrong_upload_plan_never_opens_tunnel(self):
        with StandaloneSSHServer(**self.args) as server:
            server.start(self.config)
            blocks = iter([b"0123456789"])
            wrong = replace(self.plan, generation=2)
            with self.assertRaises(ValueError):
                server.transport.put("1"*32, wrong.sha256, 10, blocks, time.monotonic()+3)
            self.assertEqual(len(self.calls), 2)
            self.assertEqual(next(blocks), b"0123456789")

    def test_deadline_closes_control_pipe(self):
        release = threading.Event()
        self.addCleanup(release.set)
        with patch("audit.pod_standalone_ssh._exchange", side_effect=lambda *_: release.wait(5)):
            server = StandaloneSSHServer(**dict(self.args, timeout=.2))
            with self.assertRaises(TimeoutError):
                server.start(self.config)
        self.assertTrue(self.calls[0][2].stdin.closed)
        self.assertIsNone(server.transport)

    def test_lost_exit_blocks_reuse(self):
        server = StandaloneSSHServer(**self.args)
        server.start(self.config)
        self.calls[0][2].exit_code = 255
        with self.assertRaisesRegex(RuntimeError, "exit unconfirmed"):
            server.close()
        self.assertIsNone(server.transport)
        with self.assertRaises(ValueError):
            server.start(self.config)
        self.assertEqual(len(self.calls), 2)

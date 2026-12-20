"""In-memory stdio peer and OpenSSH HTTP pipes; no child process or socket."""
import asyncio
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import unittest
from unittest.mock import Mock, patch

from manager.optimizer_contract import validate_profile
from manager.pod_client import canonical
from manager.pod_transport import SSHTransport
from wdv3_server.contract import PROTOCOL, Plan, digest
from wdv3_server.manifest import LIMITS, Original
from .pod_tenant_ssh import TenantSSHServer


def _uvicorn(body, status=200, extra=b""):
    return (f"HTTP/1.1 {status} OK\r\n".encode()
            + b"date: Sun, 20 Dec 2026 12:00:00 GMT\r\nserver: uvicorn\r\n"
            + f"content-length: {len(body)}\r\n".encode() + extra
            + b"content-type: application/json\r\nConnection: close\r\n\r\n" + body)


class _Peer:
    def __init__(self):
        self.stdin = self
        self.stdout = asyncio.StreamReader(limit=4096)
        self.lines = []
        self.replies = []
        self.returncode = None
        self.closed = self.waited = False
        self.exit_code = 0
        self.written = asyncio.Event()

    def write(self, data):
        self.lines.append(data)
        self.written.set()
        reply = self.replies.pop(0)
        if reply is None:
            return
        if isinstance(reply, tuple):
            self.feed_fragment(iter(reply))
            return
        if isinstance(reply, bytes):
            self.stdout.feed_data(reply)
            self.stdout.feed_eof()
        else:
            self.stdout.feed_data(canonical(reply) + b"\n")
            if reply["state"] == "closed":
                self.stdout.feed_eof()

    def feed_fragment(self, fragments):
        if self.returncode is not None:
            return
        chunk = next(fragments, None)
        if chunk is None:
            self.stdout.feed_eof()
        else:
            self.stdout.feed_data(chunk)
            asyncio.get_running_loop().call_soon(self.feed_fragment, fragments)

    async def drain(self):
        pass

    def close(self):
        self.closed = True

    def kill(self):
        self.returncode = -9
        self.stdout.feed_eof()

    async def wait(self):
        self.waited = True
        if self.returncode is None:
            self.returncode = self.exit_code
        return self.returncode


class TenantSSHTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        pin = "[gpu]:2222 ssh-ed25519 AAAA"
        self.pin = self.enterContext(patch.object(Path, "read_text", return_value=pin))
        self.spawn = self.enterContext(patch.object(asyncio, "create_subprocess_exec", side_effect=self.open_ssh))
        self.enterContext(patch.object(subprocess, "Popen", side_effect=AssertionError))
        self.tunnel = Mock(side_effect=self.http)
        self.pipes = []
        self.hanging = False
        self.health_exit = 0
        self.health_wire = None
        self.health_started = asyncio.Event()
        self.status = 200
        self.deadline = int(time.time()) + 600
        self.args = dict(host="gpu", user="operator", ssh_port=2222, root="/home/op",
                         identity=Path.cwd() / "key", known_hosts=Path.cwd() / "hosts",
                         expected_node=sha256(f"operator@{pin}:8189".encode()).hexdigest())
        profile = validate_profile(dict(
            schema_version=1, name="ready", detectors=[],
            tagger=dict(model="vit", labels_sha256="d"*64, weights_sha256="c"*64),
            full=dict(gen_threshold=.6, char_threshold=.7)))
        self.config = dict(directory="/home/op/sessions/" + "f"*32, wd_models="/home/op/models/wd",
                           yolo_models="/home/op/models/yolo", device="cuda", profile=profile,
                           workspace=dict(ram=100, vram=100), max_bytes=1024, max_entries=2,
                           deadline=self.deadline, slots=[])
        self.plans, self.health, self.active = [], [], []
        for i in range(2):
            entry = Original(f"{i:032x}", digest(i), 10, "jpg", 2, 2)
            plan = Plan(PROTOCOL, f"{i+1:032x}", 1, "tag", "ordinary", None,
                        (entry.commitment,), (1,), digest([profile]), LIMITS, "b"*64, "d"*64)
            self.plans.append(plan)
            journal = f"{i+10:032x}"
            grants = dict(protocol=PROTOCOL, role="tag", session_id=plan.session_id,
                          generation=1, plans=[plan.sha256])
            self.config["slots"].append(dict(plan=asdict(plan), entries=[asdict(entry)], grants=grants,
                                             token=digest(["secret", i]), journal_id=journal,
                                             until=self.deadline))
            self.active.append(dict(pid=42, state="active", port=8189, device="cuda", index=i,
                                    versions_sha256="b"*64, **plan.request(journal)))
            self.health.append(dict(protocol=PROTOCOL, ready=True, session_id=plan.session_id,
                                    generation=1, journal_id=journal))
        self.args["series_sha256"] = digest(self.config)
        self.started = dict(pid=42, state="started", port=8189, series_sha256=digest(self.config))
        self.warm = dict(pid=42, state="warm", device="cuda", versions_sha256="b"*64,
                         vocabulary_sha256="d"*64)
        self.closed = dict(pid=42, state="closed")
        self.reset_peer()

    def reset_peer(self):
        self.peer = _Peer()
        self.peer.replies = [self.started, self.warm, *self.active, self.closed]
        self.server = TenantSSHServer(**self.args)

    def open_ssh(self, *args, **kwargs):
        if "-W" in args:
            return self.tunnel(list(args), **kwargs)
        return self.peer

    def http(self, args, **kwargs):
        self.assertIsNone(self.server.transport)
        pipe = _Peer()
        pipe.exit_code = self.health_exit
        self.pipes.append(pipe)
        self.health_started.set()
        body = canonical(self.health.pop(0))
        wire = self.health_wire if self.health_wire is not None else _uvicorn(body, self.status)
        pipe.replies = [None if self.hanging else wire]
        return pipe

    async def start(self):
        self.assertEqual(await self.server.launch(self.config, self.deadline), self.started)
        self.assertEqual(await self.server.warm(self.deadline), self.warm)
        self.assertIsNone(self.server.transport)

    async def activate(self, i):
        return await self.server.activate(self.plans[i], self.active[i]["journal_id"], self.deadline)

    async def test_one_control_rotating_authenticated_tunnels(self):
        await self.start()
        args, kwargs = self.spawn.call_args
        self.assertIn("test \"$(/usr/bin/id -u)\" -ne 0", args[-1])
        self.assertIn("realpath -e", args[-1])
        self.assertIn("cd /home/op/standalone/app;", args[-1])
        self.assertTrue(args[-1].endswith("/home/op/wdv3-venv/bin/python -E -s -B -m wdv3_server.tenant_series"))
        self.assertIn("-oStrictHostKeyChecking=yes", args)
        self.assertIn("-T", args)
        self.assertEqual(kwargs["stderr"], subprocess.DEVNULL)
        self.assertEqual(self.peer.lines[0], canonical(self.config) + b"\n")
        self.assertEqual(self.peer.lines[1], b'{"action":"warm"}\n')
        for i, slot in enumerate(self.config["slots"]):
            token = slot["token"]
            slot["token"] = "0"*64  # caller mutation cannot change the approved wire snapshot
            self.assertEqual(await self.activate(i), self.active[i])
            self.assertEqual(json.loads(self.peer.lines[2+i]), dict(action="activate", index=i,
                             journal_id=slot["journal_id"], plan_sha256=self.plans[i].sha256))
            tunnel = self.tunnel.call_args.args[0]
            self.assertEqual(tunnel, [*args[:-2], "-W", "127.0.0.1:8189", args[-2]])
            pipe = self.pipes[i]
            self.assertTrue(pipe.closed and pipe.waited and pipe.returncode == 0)
            request, = pipe.lines
            self.assertTrue(request.startswith(b"GET /v1/health HTTP/1.1\r\n"))
            self.assertIn(f"Authorization: Bearer {token}\r\n".encode(), request)
            self.assertNotIn(token, repr((args, kwargs, self.tunnel.call_args, self.server.transport)))
            if i:
                with self.assertRaises(ValueError):
                    previous.command()
            previous = self.server.transport
            with self.assertRaises(ValueError):
                previous.put("a"*32, "0"*64, 1, [b"x"], time.monotonic()+1)
        self.assertEqual(await self.server.close(self.deadline), self.closed)
        self.assertEqual(self.peer.lines[-1], b'{"action":"close"}\n')
        self.assertTrue(self.peer.waited and self.peer.closed)
        self.assertIsNone(self.server.transport)
        with self.assertRaises(ValueError):
            previous.command()
        self.assertEqual(self.spawn.await_count, 3)
        self.assertEqual(self.tunnel.call_count, 2)

    async def test_local_refusals(self):
        for change in (dict(user="root"), dict(root="/home/../root"), dict(root="/home/op;id")):
            with self.assertRaises(ValueError):
                TenantSSHServer(**dict(self.args, **change))
        for change in (dict(directory="/outside"), dict(wd_models="/tmp"), dict(deadline=True),
                       dict(directory="x"*(4*1024*1024))):
            config = dict(self.config, **change)
            server = TenantSSHServer(**dict(self.args, series_sha256=digest(config)))
            with self.assertRaises(RuntimeError):
                await server.launch(config, self.deadline)
        with self.assertRaises(RuntimeError):
            await self.server.launch(dict(self.config, max_bytes=100), self.deadline)
        self.reset_peer()
        self.pin.return_value = "[gpu]:2222 ssh-ed25519 BBBB"
        with self.assertRaises(RuntimeError):
            await self.server.launch(self.config, self.deadline)
        self.spawn.assert_not_called()

    async def test_bootstrap_guard_after_spawn_does_not_limit_ack(self):
        expires = self.deadline - 100
        self.server._now = Mock(return_value=expires - 1)

        def guard():
            self.spawn.assert_awaited_once()
            self.assertIs(self.server._proc, self.peer)
            self.assertFalse(self.peer.lines)
            if self.server._now() >= expires:
                raise TimeoutError

        async def late_ack():
            self.server._now.return_value = expires + 1
            self.peer.stdout.feed_data(canonical(self.started) + b"\n")

        self.peer.replies[0] = None
        self.peer.drain = late_ack
        check = Mock(side_effect=guard)
        ack = await self.server.launch(self.config, self.deadline, before_bootstrap=check)
        check.assert_called_once_with()
        self.assertEqual(ack, self.started)
        self.assertEqual(self.peer.lines, [canonical(self.config) + b"\n"])
        await self.server.abort()

    async def test_launch_hanging_without_eof_obeys_first_slot(self):
        until = self.deadline - 500
        self.config["slots"][0]["until"] = until
        self.args["series_sha256"] = digest(self.config)
        self.reset_peer()
        self.peer.replies[0] = None
        # Leave 100 ms on the first lease, with a much later caller deadline.
        self.server._now = Mock(return_value=until - .1)
        async with asyncio.timeout(2):
            with self.assertRaisesRegex(TimeoutError, "tenant SSH deadline expired"):
                await self.server.launch(self.config, self.deadline)
        self.assertEqual(len(self.peer.lines), 1)
        self.assertTrue(self.peer.closed and self.peer.waited and self.peer.returncode == -9)
        self.tunnel.assert_not_called()

    async def test_bad_ack_is_terminal(self):
        for bad in (b"", b"{}\n", canonical(self.started), b"x"*4096+b"\n",
                    canonical(self.started)+b"\n{}\n", b'{"pid":42,'+canonical(self.started)[1:]+b"\n",
                    dict(self.started, pid=True), dict(self.started, series_sha256="a"*64)):
            self.reset_peer()
            self.peer.replies[0] = bad
            with self.assertRaises(RuntimeError):
                await self.server.launch(self.config, self.deadline)
            self.assertTrue(self.peer.closed and self.peer.waited)
            with self.assertRaises(ValueError):
                await self.server.launch(self.config, self.deadline)
            self.assertEqual(len(self.peer.lines), 1)

    async def test_warm_and_activation_pins_before_health(self):
        for field in self.warm:
            self.reset_peer()
            self.peer.replies[1] = dict(self.warm, **{field: None})
            with self.assertRaises(RuntimeError):
                await self.start()
        for field, value in (("pid", 43), ("index", False), ("generation", 1.0), ("role", "search"),
                             ("journal_id", "1"*32), ("plan_sha256", "0"*64), ("port", 8188),
                             ("versions_sha256", "c"*64), ("session_id", "b"*32), ("device", "cpu"),
                             ("extra", True)):
            self.reset_peer()
            await self.start()
            self.peer.replies[0] = dict(self.active[0], **{field: value})
            with self.assertRaises(RuntimeError):
                await self.activate(0)
            self.assertIsNone(self.server.transport)
        self.tunnel.assert_not_called()

    async def test_fragmented_uvicorn_health(self):
        wire = _uvicorn(canonical(self.health[0]))
        split = wire.index(b"\r\n\r\n") + 3
        self.health_wire = (wire[:9], wire[9:split], wire[split:split+6],
                            wire[split+6:-1], wire[-1:])
        await self.start()
        self.assertEqual(await self.activate(0), self.active[0])
        self.assertTrue(self.pipes[0].waited)
        self.peer.replies = [self.closed]
        await self.server.close(self.deadline)

    async def test_invalid_uvicorn_health_framing(self):
        health = self.health[0]
        body = canonical(health)
        wire = _uvicorn(body)
        duplicate = _uvicorn(body, extra=f"Content-Length: {len(body)}\r\n".encode())
        # Keep valid JSON even for short/long bodies to isolate HTTP framing.
        for case, raw in (("duplicate", duplicate), ("short", _uvicorn(body + b" ")[:-1]),
                          ("long", wire + b" ")):
            with self.subTest(case=case):
                self.reset_peer()
                self.health = [health]
                self.health_wire = raw
                await self.start()
                with self.assertRaises(RuntimeError):
                    await self.activate(0)
                self.assertIsNone(self.server.transport)
                self.assertTrue(self.pipes[-1].closed and self.pipes[-1].waited)
                self.assertTrue(self.peer.waited)

    async def test_wrong_health_revokes_channel(self):
        first, other = self.health
        for status, health in ((200, other), (200, dict(first, ready=1)), (201, first),
                               (200, dict(first, generation=True)), (403, first)):
            self.reset_peer()
            self.status, self.health = status, [health]
            await self.start()
            with self.assertRaises(RuntimeError):
                await self.activate(0)
            self.assertIsNone(self.server.transport)
            with self.assertRaises(ValueError):
                await self.activate(0)

    async def different_slots(self):
        boundary = self.deadline - 120
        self.config["slots"][0]["until"] = boundary
        self.started["series_sha256"] = self.args["series_sha256"] = digest(self.config)
        self.reset_peer()
        await self.start()
        await self.activate(0)
        self.server._now = Mock(return_value=boundary - 2)

        async def cross_boundary():
            self.server._now.return_value = boundary + 1

        self.peer.drain = cross_boundary
        return boundary

    async def test_slot_switch_can_finish_after_previous_until(self):
        await self.different_slots()
        self.assertEqual(await self.activate(1), self.active[1])
        self.assertEqual(self.server.transport.token, self.config["slots"][1]["token"])
        await self.server.close(self.deadline)

    async def test_slot_switch_cannot_extend_external_deadline(self):
        boundary = await self.different_slots()
        with self.assertRaises(TimeoutError):
            await self.server.activate(self.plans[1], self.active[1]["journal_id"], boundary)
        self.assertEqual(self.tunnel.call_count, 1)
        self.assertIsNone(self.server.transport)

    async def test_previous_until_required_at_dispatch(self):
        boundary = await self.different_slots()
        self.server._now.return_value = boundary
        with self.assertRaises(TimeoutError):
            await self.activate(1)
        self.assertEqual(len(self.peer.lines), 3)

    async def test_hanging_health_timeout_reaps_tunnel(self):
        await self.start()
        self.hanging = True
        with self.assertRaises(TimeoutError):
            await self.server.activate(self.plans[0], self.active[0]["journal_id"], time.time() + .2)
        pipe, = self.pipes
        self.assertTrue(pipe.closed and pipe.waited and pipe.returncode == -9)
        self.assertTrue(self.peer.waited)
        self.assertIsNone(self.server.transport)

    async def test_cancel_hanging_health_reaps_tunnel(self):
        await self.start()
        self.hanging = True
        task = asyncio.create_task(self.activate(0))
        await asyncio.wait_for(self.health_started.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        pipe, = self.pipes
        self.assertTrue(pipe.closed and pipe.waited and pipe.returncode == -9)
        self.assertTrue(self.peer.waited)
        self.assertIsNone(self.server.transport)
        with self.assertRaises(ValueError):
            await self.activate(0)

    async def test_health_requires_successful_ssh_exit(self):
        await self.start()
        self.health_exit = 1
        with self.assertRaises(RuntimeError):
            await self.activate(0)
        self.assertIsNone(self.server.transport)
        self.assertEqual(self.pipes[0].returncode, 1)

    async def test_http_caps_timeout_and_rejects_late_body(self):
        boundary = await self.different_slots()
        channel = self.server.transport

        def late_read(size):
            self.server._now.return_value = boundary
            return b"{}"

        @contextmanager
        def response(transport, method, path, headers, blocks, size, seconds):
            self.assertEqual(seconds, 2)
            reply = Mock(status=200, length=0)
            reply.read.side_effect = late_read
            yield reply

        with patch.object(SSHTransport, "response", response):
            with self.assertRaises(TimeoutError):
                channel.request("GET", "/v1/health")
        with self.assertRaises(TimeoutError):
            channel.command()
        await self.server.abort()

    async def test_wrong_slot_or_changed_host_stops_before_write(self):
        await self.start()
        with self.assertRaises(RuntimeError):
            await self.activate(1)
        self.assertEqual(len(self.peer.lines), 2)
        self.reset_peer()
        await self.start()
        self.pin.return_value = "[gpu]:2222 ssh-ed25519 BBBB"
        with self.assertRaises(RuntimeError):
            await self.activate(0)
        self.assertEqual(len(self.peer.lines), 2)
        self.tunnel.assert_not_called()

    async def test_cancel_pending_ack_and_no_retry(self):
        self.peer.replies[0] = None
        task = asyncio.create_task(self.server.launch(self.config, self.deadline))
        await self.peer.written.wait()
        with self.assertRaises(ValueError):
            await self.server.warm(self.deadline)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.peer.returncode, -9)
        self.assertTrue(self.peer.waited and self.peer.closed)
        with self.assertRaises(ValueError):
            await self.server.launch(self.config, self.deadline)
        self.spawn.assert_awaited_once()

    async def test_timeout_and_unconfirmed_close(self):
        await self.start()
        self.peer.replies[0] = None
        with self.assertRaises(TimeoutError):
            await self.server.activate(self.plans[0], self.active[0]["journal_id"], time.time()+.05)
        self.assertTrue(self.peer.closed and self.peer.waited)
        for code, reply in ((1, self.closed), (0, dict(self.closed, pid=43)),
                            (0, canonical(self.closed)+b"\ntrailing")):
            self.reset_peer()
            await self.start()
            self.peer.exit_code = code
            self.peer.replies = [reply]
            with self.assertRaises(RuntimeError):
                await self.server.close(self.deadline)
            self.assertTrue(self.peer.closed and self.peer.waited)

"""In-memory Manager HTTP exchanges while the control loop processes SSH events."""
import asyncio
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from manager.pod_transport import SSHTransport
from . import pod_session as pod, pod_tenant_ssh
from .pod_tenant_ssh import _Channel, TenantSSHServer
from .test_pod_tenant_ssh import _Peer


class TenantMeteredTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.object(Path, "read_text", return_value="gpu ssh-ed25519 AAAA"))
        args = ("gpu", "operator", 22, 8189, Path.cwd() / "key", Path.cwd() / "hosts", "token")
        control = SSHTransport(*args)
        server = self.server = TenantSSHServer(
            host="gpu", user="operator", ssh_port=22, identity=control.identity,
            known_hosts=control.known_hosts, root="/home/op", expected_node=control.node,
            series_sha256="a"*64)
        server._state, server._control, server._proc = "active", control, _Peer()
        server._now = Mock(return_value=100)
        server._until = 103
        server._channel = server.transport = _Channel(*args, server)
        session = SimpleNamespace(node=control.node, deadline=200)
        plan = server.plan = SimpleNamespace(role="tag", inputs=("entry",), sha256="d"*64)
        part = self.part = pod.Portion(session, plan, "e"*32)
        entry = self.entry = SimpleNamespace(ref="f"*32, size=2, commitment="entry", cdn_md5=None)
        lease = Mock()
        lease.active.return_value = True
        guard = self.guard = SimpleNamespace(
            part=part, lease=lease, entries=[entry], now=lambda: 100, limit=150, left=lambda: 50,
            checkpoint=Mock(), supervise=Mock(), reserve=Mock())
        client = self.client = SimpleNamespace(
            lease=lease, session=session, check_owner=Mock(),
            permission=Mock(return_value=nullcontext(("", plan.sha256, None))))
        client.transport = pod.MeteredSSH(*args, guard, lease, client, part, server.transport)
        self.sent = []
        self.on_block = self.on_exit = lambda: None
        self.reply = SimpleNamespace(status=204)
        self.enterContext(patch.object(SSHTransport, "response", self.wire()))

    def wire(self):
        @contextmanager
        def response(transport, method, path, headers, blocks, size, seconds):
            self.assertLessEqual(seconds, 3)
            transport._before_write()
            for block in blocks:
                self.sent.append(block)
                self.on_block()
            yield self.reply
            self.on_exit()
        return response

    async def put(self, client, part, deadline):
        client.transport.put(self.entry.ref, part.plan.sha256, 2, (b"a", b"b"), time.monotonic()+30)

    async def upload(self):
        await pod._manager_step(self.put, self.client, self.part, 150)

    async def test_control_eof_between_blocks(self):
        loop = asyncio.get_running_loop()
        observed = Event()
        verify = self.server._verify

        def verify_on_loop():
            self.assertIs(asyncio.get_running_loop(), loop)
            verify()

        def disconnect():
            self.server._proc.stdout.feed_eof()
            observed.set()

        def first_block():
            loop.call_soon_threadsafe(disconnect)
            self.assertTrue(observed.wait(2), "control loop blocked by PUT")

        self.on_block = first_block
        with patch.object(self.server, "_verify", verify_on_loop), self.assertRaises(ValueError):
            await self.upload()
        self.assertEqual(self.sent, [b"a"])
        self.guard.reserve.assert_called_once_with(*pod.exchange(2))
        self.guard.checkpoint.assert_called_once()
        self.guard.supervise.assert_called_once()
        self.client.check_owner.assert_called_once()
        self.client.permission.assert_called_once()

    async def test_slot_expires_between_blocks(self):
        self.on_block = lambda: setattr(self.server._now, "return_value", 103)
        with self.assertRaises(TimeoutError):
            await self.upload()
        self.assertEqual(self.sent, [b"a"])

    async def test_guard_window_expires_between_blocks(self):
        self.on_block = lambda: setattr(self.guard, "left", lambda: 0)
        with self.assertRaises(TimeoutError):
            await self.upload()
        self.assertEqual(self.sent, [b"a"])

    async def test_request_expires_before_slot(self):
        clock = Mock()
        clock.monotonic.return_value = 10
        self.on_exit = lambda: setattr(clock.monotonic, "return_value", 12)
        with patch.object(pod_tenant_ssh, "time", clock), self.assertRaises(TimeoutError):
            self.client.transport.put(self.entry.ref, self.part.plan.sha256, 2,
                                      (b"a", b"b"), time.monotonic()+1)
        self.assertEqual(self.sent, [b"a", b"b"])

    async def test_lease_revoked_between_blocks(self):
        self.on_block = lambda: setattr(self.guard.lease.active, "return_value", False)
        with self.assertRaises(pod.Blocked):
            await self.upload()
        self.assertEqual(self.sent, [b"a"])

    async def test_dead_control_after_204(self):
        loop = asyncio.get_running_loop()
        self.on_exit = lambda: loop.call_soon_threadsafe(setattr, self.server._proc, "returncode", 1)
        with self.assertRaises(ValueError):
            await self.upload()
        self.assertEqual(self.sent, [b"a", b"b"])

    async def test_expired_reply_body(self):
        def read(size):
            self.server._now.return_value = 103
            return b"{}"

        self.reply = SimpleNamespace(status=200, read=read, length=0)
        with self.assertRaises(TimeoutError):
            await pod._manager_io(self.client, lambda: self.client.transport.request("GET", "/v1/health"))
        self.guard.reserve.assert_called_once_with(*pod.exchange())

    async def test_cancel_during_put(self):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        transport = self.client.transport
        drained = Event()

        def pause():
            loop.call_soon_threadsafe(started.set)
            if transport.cancelled.wait(2):
                drained.set()

        self.on_block = pause
        task = asyncio.create_task(self.upload())
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(drained.is_set())
        self.assertEqual(self.sent, [b"a"])
        self.guard.reserve.assert_called_once_with(*pod.exchange(2))

    async def test_cancel_during_loop_confirmation_withholds_next_block(self):
        transport = self.client.transport
        verify = self.server._verify

        def cancel_before_ack():
            verify()
            if self.sent == [b"a"]:
                transport.cancelled.set()

        with patch.object(self.server, "_verify", cancel_before_ack), \
                self.assertRaisesRegex(pod.Blocked, "cancelled transfer"):
            await self.upload()
        self.assertEqual(self.sent, [b"a"])
        self.guard.reserve.assert_called_once_with(*pod.exchange(2))

    async def test_cancel_does_not_join_stalled_renewal_even_with_work_time_left(self):
        loop = asyncio.get_running_loop()
        started, finished = asyncio.Event(), asyncio.Event()
        release, rejected = Event(), Event()
        transport = self.client.transport
        transport.owner.revoked.return_value = False

        def delayed():
            loop.call_soon_threadsafe(started.set)
            try:
                if release.wait(2):
                    transport.publish_lease("staged", "lease")
            except pod.Blocked:
                rejected.set()
            finally:
                loop.call_soon_threadsafe(finished.set)

        with patch.object(pod.os, "replace") as replace:
            task = asyncio.create_task(pod._manager_io(self.client, delayed))
            try:
                await asyncio.wait_for(started.wait(), 1)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    async with asyncio.timeout(.5):
                        await task
                self.assertFalse(finished.is_set())
            finally:
                release.set()
            await asyncio.wait_for(finished.wait(), 1)
            self.assertTrue(rejected.is_set())
            replace.assert_not_called()

    async def test_abort_does_not_wait_past_outer_timeout(self):
        release = asyncio.Event()
        started = asyncio.Event()

        async def stalled_wait():
            started.set()
            await release.wait()
            return -9

        proc = self.server._proc
        proc.wait = stalled_wait
        start = time.monotonic()
        try:
            with self.assertRaises(TimeoutError):
                async with asyncio.timeout(.05):
                    await self.server.abort()
            self.assertLess(time.monotonic() - start, .5)
            self.assertTrue(started.is_set() and proc.closed)
            self.assertEqual(proc.returncode, -9)
            self.assertIsNone(self.server.transport)
        finally:
            release.set()

    async def test_health_and_control_reap_timeouts_preserve_initial_cancellation(self):
        pipe = _Peer()
        pipe.replies = [None]
        control = self.server._proc

        async def pending_health():
            async with self.server._step(("active",), "closed", 103):
                await self.server._health(Mock(token="private", command=lambda: ["ssh"]))

        with patch.object(asyncio, "create_subprocess_exec", return_value=pipe), \
                patch.object(pod_tenant_ssh, "_reap", side_effect=TimeoutError("private")) as reap:
            task = asyncio.create_task(pending_health())
            await asyncio.wait_for(pipe.written.wait(), 1)
            task.cancel("operator cancelled")
            with self.assertRaises(asyncio.CancelledError) as caught:
                await task
        self.assertEqual(caught.exception.args, ("operator cancelled",))
        self.assertEqual(caught.exception.__notes__, [
            "tenant SSH health reap unconfirmed", "tenant SSH control reap unconfirmed"])
        self.assertEqual(reap.await_count, 2)
        self.assertTrue(pipe.closed and control.closed)
        self.assertEqual((pipe.returncode, control.returncode), (-9, -9))
        self.assertEqual(self.server._state, "aborted")


class TenantQueueStopTest(unittest.TestCase):
    def test_stop_starts_with_uncooperative_worker_and_staged_renewal(self):
        from .test_pod_deploy_tenant import TenantRental

        rental = TenantRental()
        self.addCleanup(rental.doCleanups)
        rental.setUp()
        rental.create()
        lease = rental.root / "0" / "pod-lease.json"
        release, staged, denied = Event(), Event(), Event()
        observations = []
        deadline = []
        send = rental.r.gpu.send
        publish = pod.MeteredSSH.publish_lease
        queue = pod.Window.queue

        async def short_window(guard, client, operator, directory):
            # Leave room for the integer lease to be issued before the stall.
            guard.end = guard.limit = guard.now() + 1.5
            deadline.append(time.monotonic() + guard.left())
            return await queue(guard, client, operator, directory)

        def stalled_call(client, ref, operation, **kwargs):
            self.assertEqual(operation, "submit")
            client.transport.guard.checkpoint()
            raise AssertionError("late renewal accepted")

        def stall_before_publish(transport, source, target):
            if deadline:
                staged.set()
                # Ignore cancellation. Only provider Stop can release this
                # worker; the finite fallback makes a regression fail, not hang.
                if not release.wait(5):
                    raise AssertionError("Stop waited for Manager")
            try:
                publish(transport, source, target)
            except pod.Blocked:
                denied.set()
                raise

        def provider_request(path, body=None, key=None):
            if path == "/mcp" and body.get("params", {}).get("name") == "stop_instance":
                observations.append((time.monotonic(), staged.is_set(), json.loads(lease.read_bytes())))
                release.set()
            return send(path, body, key)

        try:
            with patch.object(pod.Window, "queue", short_window), \
                    patch.object(pod.PodClient, "call", stalled_call), \
                    patch.object(pod.MeteredSSH, "publish_lease", stall_before_publish), \
                    patch.object(rental.r.gpu, "send", provider_request), \
                    self.assertRaises(TimeoutError):
                rental.execute()
        finally:
            release.set()
        (started, waiting, snapshot), = observations
        self.assertTrue(waiting and denied.is_set())
        self.assertGreaterEqual(started, deadline[0] - .05)
        self.assertLess(started - deadline[0], .75)
        self.assertIs(snapshot["active"], False)
        self.assertEqual(json.loads(lease.read_bytes()), snapshot)
        self.assertTrue(pod.GuardLease(lease).revoked(rental.series.portions[0].session))
        rental.check_stop("failure")

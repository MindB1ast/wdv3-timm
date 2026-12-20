"""Operator ↔ real Resident wire, with in-memory relay and no GPU or SSH."""
import asyncio
from concurrent.futures import Future
from contextlib import asynccontextmanager, nullcontext
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from manager.pod_client import Session
from manager.pod_transport import SSHTransport
from wdv3_server.contract import digest
from wdv3_server.lifecycle import signed, slot_id, verified
from wdv3_server.lifecycle_cuda import launch_manifest, resources_pin
from wdv3_server.receipts import Environment
from wdv3_server.test_lifecycle_cuda import KEY, resident, template
from . import pod_deploy_cuda as deploy
from .pod_deploy_cuda_host import evidence
from .pod_session import Portion, Series
from .pod_session_limits import preflight
from .pod_session_manager import ManagerOperator
from .test_pod_deploy_cuda_host import approved, container


class Signal(Future):
    """Single-use event across the guard and test SSH loops."""
    def set(self):
        self.set_result(True)

    def is_set(self):
        return self.done() and not self.cancelled()

    async def wait(self):
        return await asyncio.wrap_future(self)


def app(journal_id, plan):
    queue = SimpleNamespace(plans=[plan.sha256], identity=(journal_id,),
                            stop=threading.Event(), transaction=lambda: nullcontext(
                                SimpleNamespace(execute=lambda sql: SimpleNamespace(
                                    fetchall=lambda: [("completed",)]))))

    @asynccontextmanager
    async def lifespan(_):
        try:
            yield
        finally:
            queue.stop.set()

    return SimpleNamespace(state=SimpleNamespace(journal=queue),
                           router=SimpleNamespace(lifespan_context=lifespan))


class CudaDeployment(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal
        try:
            LowRamMonitor().preflight()
        except LowRamRefusal as exc:
            raise unittest.SkipTest("768 MiB reserve unavailable") from exc

    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.identity = root / "control"
        self.identity.write_bytes(b"control")
        self.endpoint = SSHTransport("example", "pod", 22, 8189, root / "data", root / "hosts", "unused")
        self.endpoint.identity.write_bytes(b"data")
        self.endpoint.known_hosts.write_text("example ssh-ed25519 AAAA\n", "ascii")
        self.env = Environment("pod", "example ssh-ed25519 AAAA", 8189, "a"*32, digest("volume"))

    def prepare(self, role="tag"):
        config = template(role)
        limits, slots = config["limits"], config["slots"]
        host = approved(role)
        limits.update(image=host["image"], memory=host["memory"], host_sha256=digest(host),
                      node=self.env.node, environment=self.env.commitment)
        server = resident(config)
        self.addAsyncCleanup(server.close)
        server.backend.app = lambda i, p: app(slots[i]["journal_id"], p)
        resources = resources_pin(role, slots, limits)
        server.backend.facts = lambda: dict(resources_sha256=resources, memory=limits["memory"],
                                            environment=self.env.commitment, node=self.env.node,
                                            free_ram=limits["ram"], free_vram=limits["vram"], free_disk=limits["disk"])
        parts = []
        for i, (p, raw) in enumerate(zip(server.plans, slots, strict=True)):
            s = Session(p.protocol, self.env.node, p.session_id, p.generation, raw["journal_id"],
                        role, 600, 60, limits["untils"][i])
            scope = dict(grant="grant", run="b"*32) if role == "search" else {}
            parts.append(Portion(s, p, f"{i+1:032x}", archive_bytes=4096, **scope))
        ids = [slot_id(p.plan, p.session.journal_id) for p in parts]
        manifest = launch_manifest(role, limits, resources, digest(ids), hashlib.sha256(KEY).hexdigest())
        budget = deploy.WIRE * (len(parts) + 3)
        self.series = Series("a"*32, tuple(parts), limits["image"], resources, budget, budget,
                             30, 30, limits["disk"], limits["ram"],
                             split="split" if role == "search" else "", launch_sha256=digest(manifest))
        self.args = dict(identity=self.identity, control_key=KEY, environment=self.env,
                         approved=host, slots=slots, limits=limits, manifest=manifest)
        self.adapter = deploy.LinuxCuda(**self.args)
        self.binding, self.end = config["binding"], config["deadline"]
        self.calls = []
        self.proof = evidence(container(role), (42, 10001, 10001), host)
        self.server = server

    async def relay(self, line):
        request = verified(KEY, line)
        self.calls.append(request)
        reply = await self.server.exchange(KEY, line)
        proof = dict(self.proof, launched=request["action"] == "deliver")
        return json.dumps(proof).encode() + b"\n", reply

    async def launch(self):
        self.enterContext(patch.object(deploy, "_require_relay", return_value=None))
        self.adapter.exchange = self.relay
        return await self.adapter.launch(self.series, self.binding, self.endpoint, self.end)

    async def test_unaccepted_relay_blocks_preflight_and_exchange(self):
        self.prepare()
        with patch.object(asyncio, "create_subprocess_exec") as spawn:
            with self.assertRaisesRegex(deploy.Blocked, "relay has not passed acceptance"):
                preflight(self.series, ManagerOperator(self.adapter, {}), None, ())
            with self.assertRaises(deploy.Blocked):
                await self.adapter.launch(self.series, self.binding, self.endpoint, self.end)
            with self.assertRaises(deploy.Blocked):
                await self.adapter.exchange(b"")
            spawn.assert_not_awaited()
        self.assertIsNone(self.adapter.series)

    def fake_ssh(self, *, change=None, status=0, stalled=None, spawning=None, release_spawn=None,
                 waiting=None, release_wait=None):
        processes = []

        async def spawn(*args, **kwargs):
            stream = asyncio.StreamReader(limit=kwargs["limit"])
            proc = SimpleNamespace(stdin=Mock(), stdout=stream, returncode=None,
                                   kill=Mock(side_effect=stream.feed_eof), reaped=Signal())
            proc.stdin.wait_closed = AsyncMock()
            processes.append(proc)

            async def drain():
                line, = proc.stdin.write.call_args.args
                first, second = await self.relay(line)
                if stalled is not None:
                    stalled.set()
                    return
                stream.feed_data(change(first, second) if change else first + second)
                stream.feed_eof()

            async def wait():
                if waiting is not None:
                    waiting.set()
                    await release_wait.wait()
                proc.returncode = -9 if proc.kill.called else status
                proc.reaped.set()
                return proc.returncode

            proc.stdin.drain = drain
            proc.wait = AsyncMock(side_effect=wait)
            if spawning is not None:
                spawning.set()
                await release_spawn.wait()
            return proc

        self.enterContext(patch.object(deploy, "_require_relay", return_value=None))
        create = self.enterContext(patch.object(asyncio, "create_subprocess_exec", side_effect=spawn))
        return create, processes

    async def test_fixed_ssh_to_real_resident_and_no_direct_send(self):
        self.prepare()
        create, processes = self.fake_ssh()
        a = self.adapter
        proof = await a.launch(self.series, self.binding, self.endpoint, self.end)
        line, = processes[0].stdin.write.call_args.args
        with self.assertRaises(deploy.Blocked):
            await a.exchange(line)
        with self.assertRaises(ValueError):
            await a._command("shell", self.end)
        with self.assertRaises(ValueError):
            await a._command("deliver", self.end)
        await a.warm(proof["runtime"], self.end)
        await a.close(proof["runtime"], self.end)
        self.assertEqual(create.await_count, 3)
        self.assertEqual([r["action"] for r in self.calls], ["deliver", "warm", "close"])
        for call, proc in zip(create.await_args_list, processes, strict=True):
            self.assertEqual(call.args, (
                "ssh", "-F", "none", "-T", "-a", "-x", "-oBatchMode=yes", "-oIdentitiesOnly=yes",
                "-oIdentityAgent=none", "-oStrictHostKeyChecking=yes", "-oGlobalKnownHostsFile=none",
                "-oUpdateHostKeys=no", "-oConnectTimeout=5", "-oConnectionAttempts=1",
                "-oClearAllForwardings=yes", "-oPreferredAuthentications=publickey",
                f'-oUserKnownHostsFile="{self.endpoint.known_hosts.as_posix()}"',
                "-i", str(self.identity), "-p", "22", "pod@example", "wdv3-cuda-v1"))
            self.assertEqual(call.kwargs, dict(stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                               stderr=asyncio.subprocess.DEVNULL, limit=8192))
            proc.stdin.write.assert_called_once()
            proc.stdin.close.assert_called_once()
            proc.stdin.wait_closed.assert_awaited_once()
            proc.wait.assert_awaited_once()
            proc.kill.assert_not_called()

    async def test_cancel_before_and_after_atomic_write_admission(self):
        admit = deploy._SSHChild._admit_write
        forbid = deploy._SSHChild._forbid_write
        for admitted in (False, True):
            self.prepare()
            create, processes = self.fake_ssh(stalled=Signal())
            at_gate, registered, release = Signal(), Signal(), threading.Event()

            def paused(child):
                if admitted:
                    admit(child)
                at_gate.set()
                if not release.wait(2):
                    raise AssertionError("guard blocked on I/O")
                if not admitted:
                    admit(child)

            def cancel(child):
                io = forbid(child)
                registered.set_result(child.write_admitted)
                return io

            with (patch.object(deploy._SSHChild, "_admit_write", paused),
                  patch.object(deploy._SSHChild, "_forbid_write", cancel)):
                a = self.adapter
                task = asyncio.create_task(a.launch(self.series, self.binding, self.endpoint, self.end))
                try:
                    await asyncio.wait_for(at_gate.wait(), 2)
                    task.cancel("gate")
                    self.assertIs(await asyncio.wait_for(registered.wait(), 1), admitted)
                finally:
                    release.set()
                with self.assertRaisesRegex(asyncio.CancelledError, "gate"):
                    await task
            proc, = processes
            self.assertEqual(proc.stdin.write.call_count, int(admitted))
            self.assertIs(a.last_write_admitted, admitted)
            proc.stdin.close.assert_called_once()
            proc.stdin.wait_closed.assert_awaited_once()
            proc.wait.assert_awaited_once()
            self.assertTrue(a.uncertain and not a.cleanup_incomplete)
            create.assert_awaited_once()

    async def test_cleanup_failures_preserve_wire_error_and_block_retry(self):
        for operation in ("kill", "wait", "wait_closed", "loop.close"):
            self.prepare()
            a = self.adapter
            create, processes = self.fake_ssh(change=lambda h, r: h + r + b"x")
            spawn = create.side_effect

            async def broken(*args, **kwargs):
                proc = await spawn(*args, **kwargs)
                if operation == "loop.close":
                    loop = asyncio.get_running_loop()
                    close = loop.close

                    def broken_close():
                        close()
                        raise OSError("loop.close")

                    loop.close = broken_close
                else:
                    target = proc.stdin if operation == "wait_closed" else proc
                    getattr(target, operation).side_effect = OSError(operation)
                return proc

            create.side_effect = broken
            with self.assertRaisesRegex(ValueError, "invalid pod contract") as failure:
                await a.launch(self.series, self.binding, self.endpoint, self.end)
            self.assertIn("cleanup unconfirmed", failure.exception.__notes__[0])
            self.assertTrue(a.cleanup_incomplete and a.uncertain and not a.receipts)
            processes[0].wait.assert_awaited_once()
            processes[0].stdin.wait_closed.assert_awaited_once()
            with self.assertRaises(ValueError):
                await a.launch(self.series, self.binding, self.endpoint, self.end)
            create.assert_awaited_once()

    async def test_valid_ack_is_not_success_before_loop_close(self):
        self.prepare()
        create, _ = self.fake_ssh()
        spawn = create.side_effect
        closing, release = Signal(), threading.Event()

        async def broken(*args, **kwargs):
            proc = await spawn(*args, **kwargs)
            loop = asyncio.get_running_loop()
            close = loop.close

            def broken_close():
                close()
                closing.set()
                release.wait(2)
                raise OSError("loop.close")

            loop.close = broken_close
            return proc

        create.side_effect = broken
        a = self.adapter
        task = asyncio.create_task(a.launch(self.series, self.binding, self.endpoint, self.end))
        try:
            await asyncio.wait_for(closing.wait(), 2)
            self.assertFalse(task.done() or a.receipts)
        finally:
            release.set()
        with self.assertRaisesRegex(OSError, "loop.close"):
            await task
        self.assertTrue(a.cleanup_incomplete and a.failed and not a.receipts)

    async def test_exited_process_still_requires_wait_and_pipe_completion(self):
        for pipe in ("stdin", "stdout"):
            self.prepare()
            create, processes = self.fake_ssh()
            spawn = create.side_effect

            async def exited(*args, **kwargs):
                proc = await spawn(*args, **kwargs)
                proc.returncode = 0
                proc.stdin.write.side_effect = BrokenPipeError("already exited")
                if pipe == "stdin":
                    proc.stdout.feed_eof()
                    proc.stdin.wait_closed.side_effect = asyncio.Event().wait
                return proc

            create.side_effect = exited
            a = self.adapter
            with patch.object(deploy, "_REAP_SECONDS", .05):
                with self.assertRaisesRegex(BrokenPipeError, "already exited"):
                    await a.launch(self.series, self.binding, self.endpoint, self.end)
            proc, = processes
            proc.kill.assert_not_called()
            proc.stdin.close.assert_called_once()
            proc.stdin.wait_closed.assert_awaited_once()
            proc.wait.assert_awaited_once()
            self.assertTrue(a.cleanup_incomplete and a.uncertain and not a.receipts)

    async def test_control_identity_must_differ_and_host_remains_pinned(self):
        self.prepare()
        create, _ = self.fake_ssh()
        self.identity.write_bytes(self.endpoint.identity.read_bytes())
        with self.assertRaises(ValueError):
            await self.adapter.launch(self.series, self.binding, self.endpoint, self.end)
        create.assert_not_awaited()
        self.identity.write_bytes(b"control")
        proof = await self.adapter.launch(self.series, self.binding, self.endpoint, self.end)
        self.endpoint.known_hosts.write_text("example ssh-ed25519 BBBB\n", "ascii")
        with self.assertRaises(ValueError):
            await self.adapter.warm(proof["runtime"], self.end)
        create.assert_awaited_once()

    async def test_bad_ssh_framing_or_exit_never_relaunches(self):
        for change in (lambda h, r: h, lambda h, r: h + r[:-1], lambda h, r: h + r + b"x",
                       lambda h, r: b"x"*8192 + b"\n" + r, lambda h, r: h + b"x"*8193 + b"\n", None):
            self.prepare()
            create, processes = self.fake_ssh(change=change, status=1 if change is None else 0)
            for _ in range(2):
                with self.assertRaises(ValueError):
                    await self.adapter.launch(self.series, self.binding, self.endpoint, self.end)
            create.assert_awaited_once()
            self.assertTrue(self.adapter.uncertain and not self.adapter.receipts)
            processes[0].wait.assert_awaited_once()
            if change:
                processes[0].kill.assert_called_once()

    async def test_cancel_or_timeout_after_send_kills_and_reaps_once(self):
        for cancel in (True, False):
            self.prepare()
            sent = Signal()
            create, processes = self.fake_ssh(stalled=sent)
            a = self.adapter
            task = asyncio.create_task(a.launch(self.series, self.binding, self.endpoint, self.end))
            await asyncio.wait_for(sent.wait(), 2)
            line, = processes[0].stdin.write.call_args.args
            with self.assertRaises(deploy.Blocked):
                await a.exchange(line)
            if cancel:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            else:
                with self.assertRaises(TimeoutError):
                    async with asyncio.timeout(0):
                        await task
            processes[0].kill.assert_called_once()
            processes[0].wait.assert_awaited_once()
            self.assertTrue(a.failed and a.uncertain and not a.receipts)
            with self.assertRaises(ValueError):
                await a.launch(self.series, self.binding, self.endpoint, self.end)
            create.assert_awaited_once()

    async def test_cancel_inside_spawn_kills_late_child_without_stdin(self):
        self.prepare()
        spawning, release = Signal(), Signal()
        create, processes = self.fake_ssh(spawning=spawning, release_spawn=release)
        a = self.adapter
        task = asyncio.create_task(a.launch(self.series, self.binding, self.endpoint, self.end))
        await asyncio.wait_for(spawning.wait(), 2)
        task.cancel("during spawn")
        await asyncio.sleep(0)
        release.set()
        with self.assertRaisesRegex(asyncio.CancelledError, "during spawn"):
            await task
        proc, = processes
        proc.stdin.write.assert_not_called()
        proc.kill.assert_called_once()
        proc.wait.assert_awaited_once()
        self.assertTrue(a.uncertain and not a.cleanup_incomplete)
        create.assert_awaited_once()

    async def test_repeated_cancel_does_not_interrupt_reap(self):
        self.prepare()
        sent, waiting, release = Signal(), Signal(), Signal()
        create, processes = self.fake_ssh(stalled=sent, waiting=waiting, release_wait=release)
        a = self.adapter
        task = asyncio.create_task(a.launch(self.series, self.binding, self.endpoint, self.end))
        await asyncio.wait_for(sent.wait(), 2)
        task.cancel("original cancellation")
        await asyncio.wait_for(waiting.wait(), 2)
        task.cancel("second cancellation")
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        release.set()
        with self.assertRaisesRegex(asyncio.CancelledError, "original cancellation"):
            await task
        self.assertEqual(processes[0].returncode, -9)
        processes[0].kill.assert_called_once()
        processes[0].wait.assert_awaited_once()
        self.assertFalse(a.cleanup_incomplete)
        create.assert_awaited_once()

    async def test_stuck_wait_preserves_wire_refusal_and_marks_cleanup(self):
        self.prepare()
        waiting = Signal()
        create, processes = self.fake_ssh(change=lambda h, r: h + r + b"x",
                                          waiting=waiting, release_wait=Signal())
        a = self.adapter
        with patch.object(deploy, "_REAP_SECONDS", .05):
            with self.assertRaisesRegex(ValueError, "invalid pod contract") as failure:
                await a.launch(self.series, self.binding, self.endpoint, self.end)
        self.assertTrue(waiting.is_set() and a.uncertain and a.cleanup_incomplete)
        self.assertIn("cleanup unconfirmed", failure.exception.__notes__[0])
        processes[0].kill.assert_called_once()
        processes[0].wait.assert_awaited_once()
        create.assert_awaited_once()

    def test_own_deadline_and_late_spawn_after_asyncio_run_shutdown(self):
        self.prepare()
        a = self.adapter
        spawning, release = Signal(), Signal()

        async def guard():
            create, _ = self.fake_ssh()
            runtime = (await a.launch(self.series, self.binding, self.endpoint, self.end))["runtime"]
            create.assert_awaited_once()
            late, processes = self.fake_ssh(spawning=spawning, release_spawn=release)
            with self.assertRaises(TimeoutError):
                await a.warm(runtime, time.time() + .15)
            with self.assertRaises(ValueError):
                await a.warm(runtime, self.end)
            return asyncio.get_running_loop(), late, processes

        start = time.monotonic()
        try:
            loop, create, processes = asyncio.run(guard())
            self.assertTrue(loop.is_closed())
            self.assertLess(time.monotonic() - start, 1)
            self.assertTrue(spawning.is_set() and a.uncertain and a.cleanup_incomplete)
        finally:
            release.set()
        proc, = processes
        proc.reaped.result(timeout=2)
        proc.stdin.write.assert_not_called()
        proc.kill.assert_called_once()
        proc.wait.assert_awaited_once()
        self.assertTrue(a.cleanup_incomplete)
        create.assert_awaited_once()

    async def test_two_slots_both_roles(self):
        for role in ("tag", "search"):
            self.prepare(role)
            proof = await self.launch()
            self.assertIs(proof["launched"], True)
            runtime = proof["runtime"]
            a = self.adapter
            self.assertEqual(await a.warm(runtime, self.end), runtime)
            self.assertEqual(a.receipts[-1]["process"]["mode"], "cuda-runtime-ready")
            with self.assertRaises(ValueError):
                await a.activate(runtime, self.series.portions[1], self.end)
            for part in self.series.portions:
                self.assertEqual(await a.activate(runtime, part, self.end), runtime)
            self.assertEqual(await a.close(runtime, self.end), runtime)
            self.assertTrue(a.closed and self.server.closed and not a.uncertain)
            with self.assertRaises(ValueError):
                await a.close(runtime, self.end)
            self.assertEqual([r["action"] for r in self.calls], ["deliver", "warm", "activate", "activate", "close"])
            self.assertEqual([r["sequence"] for r in self.calls], list(range(5)))
            self.assertEqual(len({r["nonce"] for r in self.calls}), 5)

    async def test_budget_and_independent_pins(self):
        self.prepare()
        s = self.series
        with patch.object(deploy, "_require_relay", return_value=None):
            for change in (dict(install_bytes=s.install_bytes-1), dict(setup_download=s.setup_download-1),
                           dict(resources_sha256=digest(1)), dict(launch_sha256=digest(2)),
                           dict(portions=s.portions[::-1]), dict(ram_bytes=s.ram_bytes+1)):
                with self.assertRaises((ValueError, deploy.Blocked)):
                    self.adapter.check_launch(replace(s, **change))
            for field, change in (("approved", dict(profile="linux-rootful-v1")),
                                  ("approved", dict(models="/srv/wdv3-models/other")),
                                  ("limits", dict(vram=True)), ("limits", dict(vram=1)),
                                  ("manifest", dict(host=digest("other")))):
                args = dict(self.args, **{field: dict(self.args[field], **change)})
                with self.assertRaises(ValueError):
                    deploy.LinuxCuda(**args).check_launch(s)
            self.adapter.check_launch(s)

    async def test_host_drift_and_old_role_field_are_terminal(self):
        for change in (dict(pid=43), dict(role="tag"), dict(deployment_role="search"),
                       dict(gpu_uuid="other"), dict(volume="other"), dict(container=digest("other"))):
            self.prepare()
            runtime = (await self.launch())["runtime"]
            self.proof.update(change)
            with self.assertRaises(ValueError):
                await self.adapter.warm(runtime, self.end)
            with self.assertRaises(ValueError):
                await self.adapter.close(runtime, self.end)
            self.assertTrue(self.adapter.uncertain)
            self.assertEqual(len(self.calls), 2)

    async def test_signed_but_insufficient_or_unbound_facts(self):
        for change in (dict(free_vram=0), dict(free_ram=True), dict(free_disk=0),
                       dict(request=digest("stale")), dict(role="search"), dict(deadline=1)):
            self.prepare()
            runtime = (await self.launch())["runtime"]

            async def altered(line):
                first, second = await self.relay(line)
                return first, signed(KEY, dict(verified(KEY, second), **change))

            self.adapter.exchange = altered
            with self.assertRaises(ValueError):
                await self.adapter.warm(runtime, self.end)
            self.assertTrue(self.adapter.failed and self.adapter.uncertain)
            self.assertEqual(self.adapter.sequence, 1)

    async def test_expired_deadline_and_swapped_key_never_reach_relay(self):
        self.prepare()
        runtime = (await self.launch())["runtime"]
        with self.assertRaises(ValueError):
            await self.adapter.warm(runtime, time.time()-1)
        self.identity.write_bytes(b"other")
        with self.assertRaises(ValueError):
            await self.adapter.warm(runtime, self.end)
        self.assertEqual(len(self.calls), 1)

    async def test_close_rejects_lost_forged_and_replayed_ack(self):
        for error in ("lost", "mac", "replay", "mode", "runtime", "late"):
            self.prepare()
            launch = await self.launch()
            runtime = launch["runtime"]
            clock = time.time()

            async def corrupt(line):
                nonlocal clock
                first, second = await self.relay(line)
                if error == "lost":
                    raise asyncio.TimeoutError
                if error == "late":
                    clock = self.calls[-1]["expires"]
                    return first, second
                facts = verified(KEY, second)
                if error == "replay":
                    facts = self.adapter.receipts[0]["process"]
                elif error != "mac":
                    facts[error] = "0"*32
                return first, signed(b"x"*32 if error == "mac" else KEY, facts)

            self.adapter.exchange = corrupt
            with patch.object(deploy.time, "time", lambda: clock):
                with self.assertRaises((ValueError, TimeoutError)):
                    await self.adapter.close(runtime, self.end)
            self.assertTrue(self.server.closed and self.adapter.uncertain and not self.adapter.closed)
            with self.assertRaises(ValueError):
                await self.adapter.close(runtime, self.end)
            self.assertEqual(len(self.calls), 2)

"""Local byte fixtures, real pack/receiver validation and traffic reservation."""
import asyncio
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from . import pod_python_live as live


class PythonLive(unittest.TestCase):
    def setUp(self):
        self.elapsed = 0.0
        self.enterContext(patch.object(live, "time", SimpleNamespace(
            time=time.time, monotonic=lambda: self.elapsed)))
        self.sleep = self.enterContext(patch.object(live, "sleep", side_effect=self.advance))
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        (root / "wheels").mkdir()
        pins, _ = live.standalone._policy()
        files = {"install.py": b"installer", "python.tar.gz": b"runtime"}
        for name, pin in pins.items():
            files["wheels/" + pin["file"]] = name.encode()
            pin["sha256"] = hashlib.sha256(name.encode()).hexdigest()
        self.enterContext(patch.object(live.standalone.cuda, "_pins", return_value=pins))
        files[live.install.LOCK] = live.standalone._policy()[1]
        hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
        files["manifest.json"] = json.dumps(dict(schema="wdv3-python-cu126-v1",
                                                release_sha256="0"*64, files=hashes)).encode()
        for name, data in files.items():
            (root / name).write_bytes(data)
        self.payload = b"".join(files[k] for k in sorted(files))
        self.args = SimpleNamespace(pack=root, manifest_sha256=hashlib.sha256(files["manifest.json"]).hexdigest(),
                                    install_sha256=hashes["install.py"], node="instance123", offer="my3x3277m5",
                                    session="a"*32, ssh_key_id="dedicated", key=root / "private",
                                    fingerprint="SHA256:" + "A"*43)
        plan = dict(offer_id=self.args.offer, template="linux", ssh_key_id="dedicated",
                    disk_bytes=30*10**9, upload_bytes=5*10**9, download_bytes=live.DOWNLOAD,
                    prepare_s=3000, work_s=60, export_s=30, stop_s=120, retain_s=60, budget_kop=200)
        now = time.time()
        self.state = dict(account="owner", generation=3, id=self.args.node, session=self.args.session,
                          status="running", since=now, deadline=now+3210, initial_cost=12,
                          quote=dict(plan=plan, within_budget=True, total_kop=190, traffic_kop_gb=1))
        self.events = []

        @contextmanager
        def guard(*, expected, series_locks):
            self.assertEqual(expected, live.Rental._binding(self.state))
            self.state["claimed"] = self.args.session
            self.events.append("guard")
            try:
                yield self.args.node
            finally:
                self.events.append("stop")

        rental = self.rental = Mock(spec=live.Rental)
        rental.clock = time.time
        rental.locked.side_effect = lambda: nullcontext(self.state.copy())
        rental._supervised.side_effect = lambda: nullcontext(self.state)
        rental.guard.side_effect = guard
        rental._stop_reason.return_value = None
        rental.installation_limits.side_effect = lambda *a, **kw: live.Rental.installation_limits(rental, *a, **kw)
        rental.own.return_value = dict(id=self.args.node, ssh=dict(ready=True, host="example.invalid", port=22, user="tenant"))
        rental.destination.return_value = dict(instance_id=self.args.node, generation=3, session=self.args.session,
                                               deadline=self.state["deadline"])
        self.billing = self.enterContext(patch.object(live, "stopped"))
        self.billing.side_effect = self.bill
        self.enterContext(patch.object(live.ssh, "regular", return_value="private"))
        self.connect = self.enterContext(patch.object(live.ssh, "pinned_connection"))
        self.conn = self.connect.return_value.__aenter__.return_value = MagicMock()
        self.proc = MagicMock(exit_status=0)
        self.proc.stdin.drain = AsyncMock()
        self.proc.wait_closed = AsyncMock()
        eof = asyncio.Event()
        self.proc.stdin.write_eof.side_effect = eof.set
        response = iter([b'{"success":true,', b'"stage":"passed"}\n', b''])

        async def read(limit):
            await eof.wait()
            return next(response)

        self.proc.stdout.read = AsyncMock(side_effect=read)
        self.proc.stderr.read = AsyncMock(return_value=b'')
        self.conn.create_process.side_effect = self.process

    def advance(self, delay):
        self.elapsed += delay

    def bill(self, rental, snapshot):
        self.events.append("billing")
        return dict(stopped=True, billing_verified=True, cost_kop=15)

    def process(self, cmd, **kwargs):
        self.assertGreaterEqual(self.state["installation"]["bytes"], len(self.payload) + len(cmd.encode()))
        self.events.append("exec")
        return nullcontext(self.proc)

    def test_check_only(self):
        args = ["--check-only", "--pack", str(self.args.pack), "--manifest-sha256", self.args.manifest_sha256,
                "--install-sha256", self.args.install_sha256]
        self.enterContext(patch.object(live.logging, "disable"))
        gpu = self.enterContext(patch.object(live, "GPU"))
        for code in (0, 1):
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(live.main(args), code)
            report = json.loads(out.getvalue())
            self.assertNotIn(str(self.args.pack), out.getvalue())
            if not code:
                self.assertEqual((report["files"], report["bytes"]), (76, len(self.payload)))
                self.assertEqual(report["upload_limit_bytes_s"], 6 * 1024**2)
                self.assertEqual(report["upload_min_s"], len(self.payload) / (6 * 1024**2))
                self.assertGreater(report["upload_bytes"], len(self.payload))
                (self.args.pack / "python.tar.gz").write_bytes(b"changed")
        gpu.assert_not_called()
        self.connect.assert_not_called()

    def test_exact_stream_and_billing(self):
        with patch.object(live, "BLOCK", 1024):
            report = live.run(self.rental, self.args)
        self.assertTrue(report["success"], report)
        self.assertEqual(self.events, ["guard", "exec", "stop", "billing"])
        self.assertEqual(self.connect.call_args.args[0]["fingerprint"], self.args.fingerprint)
        self.assertEqual(self.rental.destination.call_count, 2)
        self.assertEqual(self.rental.installation_limits.call_args.args[-1], 2500)
        self.assertEqual(b"".join(c.args[0] for c in self.proc.stdin.write.call_args_list), self.payload)
        self.proc.stdin.write_eof.assert_called_once()
        for secret in ("example.invalid", self.args.session, self.args.fingerprint, "private"):
            self.assertNotIn(secret, json.dumps(report))

    def test_stale_session(self):
        self.args.session = "b"*32
        with self.assertRaises(ValueError):
            live.run(self.rental, self.args)
        self.rental.guard.assert_not_called()
        self.billing.assert_not_called()

    def test_shorter_command_after_slow_ssh(self):
        wall = time.time()
        def delayed(*args):
            clock.return_value = wall + 2000
            return self.rental.destination.return_value
        self.rental.destination.side_effect = delayed
        with patch.object(live.time, "time", return_value=wall) as clock:
            report = live.run(self.rental, self.args)
        self.assertTrue(report["success"], report)
        self.assertEqual(report["receiver_timeout_s"], 470)
        self.assertEqual(report["upload_reserved"], report["upload_bytes"] + 1)
        cmd = self.conn.create_process.call_args.args[0]
        self.assertEqual(report["upload_bytes"], len(self.payload) + len(cmd.encode()))

    def test_longer_command_blocked_before_exec(self):
        with patch.object(live.receiver, "command", side_effect=["x", "xx"]):
            report = live.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.conn.create_process.assert_not_called()

    def test_refusal_after_broken_stdin(self):
        self.proc.stdin.drain.side_effect = BrokenPipeError("private")
        self.proc.stdout.read.side_effect = [b'{"success":false,', b'"stage":"storage"}\n', b'']
        self.proc.exit_status = 1
        report = live.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.assertEqual(report["receiver"], dict(success=False, stage="storage"))
        self.proc.stdin.write_eof.assert_not_called()
        self.assertEqual(self.events, ["guard", "exec", "stop", "billing"])

    def test_refusal_interrupts_blocked_upload(self):
        self.proc.stdin.drain.side_effect = asyncio.Event().wait
        self.proc.stdout.read.side_effect = [b'{"success":false,"stage":"privileges"}\n', b'']
        report = live.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.assertEqual(report["receiver"]["stage"], "privileges")
        self.proc.stdin.write_eof.assert_not_called()

    def test_no_success_after_failed_eof(self):
        signal = self.proc.stdin.write_eof.side_effect

        def broken_eof():
            signal()
            raise BrokenPipeError

        self.proc.stdin.write_eof.side_effect = broken_eof
        report = live.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.proc.stdin.write_eof.assert_called_once()
        self.assertNotIn("receiver", report)

    def test_changed_endpoint(self):
        self.rental.destination.side_effect = [self.rental.destination.return_value, {}]
        self.assertFalse(live.run(self.rental, self.args)["success"])
        self.assertNotIn("installation", self.state)
        self.conn.create_process.assert_not_called()
        self.assertEqual(self.events, ["guard", "stop", "billing"])

    def test_limits_before_ssh(self):
        plan = self.state["quote"]["plan"]
        for key, value in (("prepare_s", 2500), ("upload_bytes", len(self.payload)),
                           ("download_bytes", live.DOWNLOAD - 1)):
            with self.subTest(key=key), patch.dict(plan, {key: value}):
                self.assertFalse(live.run(self.rental, self.args)["success"])
        self.connect.assert_not_called()

    def test_changed_file_after_reservation(self):
        def swap(cmd, **kwargs):
            (self.args.pack / "install.py").write_bytes(b"sensitive")
            return self.process(cmd)
        self.conn.create_process.side_effect = swap
        self.assertFalse(live.run(self.rental, self.args)["success"])
        self.proc.stdin.write.assert_not_called()
        self.assertEqual(self.events, ["guard", "exec", "stop", "billing"])

    def test_unknown_upload_no_retry(self):
        self.proc.stdin.drain.side_effect = asyncio.TimeoutError("private")
        report = live.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.assertEqual(report["stdin_error"], "timeout")
        self.assertNotIn("monitor_failure", report)
        self.assertNotIn("private", json.dumps(report))
        self.assertEqual(report["upload_reserved"], self.state["installation"]["bytes"])
        self.assertEqual(self.events, ["guard", "exec", "stop", "billing"])
        self.proc.stdin.write_eof.assert_not_called()

    def test_pacing_does_not_bank_slow_drain_or_oversleep(self):
        data = bytes(range(256)) * 1025
        path = self.args.pack / "python.tar.gz"
        path.write_bytes(data)
        sha = hashlib.sha256(data)
        entry = live.Entry(path, len(data), sha.hexdigest(), [sha.digest()])
        writes = []
        self.proc.stdin.write.side_effect = lambda part: writes.append((self.elapsed, part))
        def drain():
            if len(writes) == 1:
                self.advance(1)
        def oversleep(delay):
            self.advance(delay + (0.5 if len(writes) == 2 else 0))
        self.proc.stdin.drain.side_effect = drain
        self.sleep.side_effect = oversleep
        report = {"uploaded": 0}
        asyncio.run(live.upload(self.proc, {"a": len(data)}, {"a": entry}, Mock(), report, None))
        self.assertEqual(b"".join(part for _, part in writes), data)
        self.assertTrue(all(len(part) <= 65536 for _, part in writes))
        for (start, part), end in zip(writes, [t for t, _ in writes[1:]] + [report["upload_s"]]):
            self.assertGreaterEqual(end - start + 1e-12, len(part) / (6 * 1024**2))
        self.assertEqual(report["upload_s"], self.elapsed)
        self.proc.stdin.write_eof.assert_called_once()

    def test_deadline_during_pacing(self):
        self.sleep.side_effect = lambda delay: self.advance(live.SECONDS + 1)
        report = live.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.assertEqual(report["upload_s"], live.SECONDS + 1)
        self.proc.stdin.write.assert_called_once()
        self.proc.stdin.write_eof.assert_not_called()
        self.assertEqual(self.events, ["guard", "exec", "stop", "billing"])

    def test_bound_monitor_diagnostics_after_drain(self):
        def failure():
            self.advance(3)
            self.state["monitor_failure"] = dict(phase="reconcile", code="timeout", details="secret")
            self.state["watch_recovery"] = dict(binding=list(live.Rental._binding(self.state)),
                failures=3, outcome="window", code="secret", previous_watch="secret")
            self.rental._supervised.side_effect = PermissionError("secret")
        self.proc.stdin.drain.side_effect = failure
        report = live.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.assertEqual(report["monitor_failure"], dict(phase="reconcile", code="timeout"))
        self.assertEqual(report["watch_recovery"], dict(failures=3, outcome="window"))
        self.assertNotIn("secret", json.dumps(report))
        self.assertNotIn("stdin_error", report)
        self.proc.stdin.write.assert_called_once()
        self.proc.stdin.write_eof.assert_not_called()
        self.sleep.assert_not_awaited()

    def test_foreign_journal_and_stale_recovery_ignored(self):
        binding = live.Rental._binding(self.state)
        self.state["watch_recovery"] = dict(binding=["foreign"], outcome="exhausted", failures=3)
        report = {}
        live.watch_diagnostics(self.rental, binding, report)
        self.state.update(generation=4, monitor_failure=dict(phase="reconcile", code="timeout"))
        live.watch_diagnostics(self.rental, binding, report)
        self.assertEqual(report, {})

    def test_watch_lost_before_eof(self):
        def lose_watch():
            self.rental._supervised.side_effect = PermissionError
        self.proc.stdin.drain.side_effect = lose_watch
        report = live.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.proc.stdin.write_eof.assert_not_called()
        self.assertEqual(self.events, ["guard", "exec", "stop", "billing"])

    def journal(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        rental = live.Rental(None, root / "journal.db", clock=lambda: self.elapsed)
        self.state.update(claimed=self.args.session, watch=dict(pid=1234, nonce="test"))
        with rental.locked() as current:
            current.update(self.state)
        rental._same_monitor = Mock(return_value=True)
        rental._stop_reason = Mock(return_value=None)
        return rental

    def test_journal_withdrawal_between_writes_inside_cached_interval(self):
        from .remote_rental import Blocked

        rental = self.journal()
        gate = live._Admission(rental, self.state.copy(), lambda: self.elapsed, 100)
        path = self.args.pack / "install.py"
        data = b"x" * live.WRITE_SIZE + b"must not be sent"
        path.write_bytes(data)
        sha = hashlib.sha256(data)
        entry = live.Entry(path, len(data), sha.hexdigest(), [sha.digest()])

        def withdraw():
            with rental.locked() as state:
                state.pop("watch")
                state["monitor_failure"] = {"phase": "reconcile", "code": "timeout"}

        self.proc.stdin.drain.side_effect = withdraw
        report = {"uploaded": 0}
        with self.assertRaises(Blocked):
            asyncio.run(live.upload(self.proc, {"a": len(data)}, {"a": entry}, gate, report, None))
        self.assertLess(self.elapsed, 2)
        self.assertEqual(report["uploaded"], live.WRITE_SIZE)
        self.proc.stdin.write.assert_called_once_with(data[:live.WRITE_SIZE])
        self.proc.stdin.write_eof.assert_not_called()

    def test_async_heartbeat_and_no_writes_during_shared_recovery(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            entered = asyncio.Event()
            resume = threading.Event()
            rental = self.journal()
            supervised = rental._supervised
            gate = live._Admission(rental, self.state.copy(), lambda: self.elapsed, 100)
            rental._supervised = Mock(wraps=supervised)
            await gate(True)

            def paused():
                loop.call_soon_threadsafe(entered.set)
                if not resume.wait(2):
                    raise TimeoutError
                return supervised()

            rental._supervised.side_effect = paused
            monitor = asyncio.create_task(gate(True))
            await asyncio.wait_for(entered.wait(), 1)
            path = self.args.pack / "install.py"
            data = path.read_bytes()
            sha = hashlib.sha256(data)
            entry = live.Entry(path, len(data), sha.hexdigest(), [sha.digest()])
            sender = asyncio.create_task(live.upload(self.proc, {"a": len(data)}, {"a": entry},
                                                     gate, {"uploaded": 0}, None))
            try:
                for _ in range(3):
                    await asyncio.sleep(.001)
                    self.assertFalse(monitor.done())
                    self.proc.stdin.write.assert_not_called()
                    self.proc.stdin.write_eof.assert_not_called()
            finally:
                resume.set()
            await asyncio.gather(monitor, sender)
            self.proc.stdin.write.assert_called_once_with(data)
            self.proc.stdin.write_eof.assert_called_once()
            # Initial check, monitor and EOF; the paced fast path never dispatched work.
            self.assertEqual(rental._supervised.call_count, 3)

        asyncio.run(scenario())

    def test_cancel_during_final_check_aborts_before_late_recovery(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            resume = threading.Event()
            entered = asyncio.Event()

            def paused():
                loop.call_soon_threadsafe(entered.set)
                if not resume.wait(2):
                    raise TimeoutError
                return nullcontext(self.state)

            def drain():
                if sum(len(c.args[0]) for c in self.proc.stdin.write.call_args_list) == len(self.payload):
                    self.rental._supervised.side_effect = paused

            self.proc.stdin.drain.side_effect = drain
            report = {}
            task = asyncio.create_task(live.diagnose(self.rental, self.state.copy(), self.args, report, time.time))
            try:
                await asyncio.wait_for(entered.wait(), 3)
                self.assertEqual(report["uploaded"], len(self.payload))
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 1)
                self.conn.abort.assert_called_once()
            finally:
                resume.set()

        self.state["claimed"] = self.args.session
        asyncio.run(scenario())
        self.proc.stdin.write_eof.assert_not_called()

    def test_cancel_joins_effect_before_return(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            entered = asyncio.Event()
            resume = threading.Event()
            order = []

            def reserve():
                loop.call_soon_threadsafe(entered.set)
                if not resume.wait(2):
                    raise TimeoutError
                order.append("committed")

            def abort():
                order.append("abort")
                resume.set()

            task = asyncio.create_task(live._joined(reserve, abort=abort))
            await asyncio.wait_for(entered.wait(), 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(order, ["abort", "committed"])

        asyncio.run(scenario())

    def test_elapsed_deadline_before_reservation(self):
        wall = time.time()
        def expire(*args):
            clock.return_value = wall + live.SECONDS + 1
            return self.rental.destination.return_value
        self.rental.destination.side_effect = expire
        with patch.object(live.time, "time", return_value=wall) as clock:
            report = live.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.connect.assert_not_called()
        self.assertNotIn("installation", self.state)
        self.assertEqual(self.events, ["guard", "stop", "billing"])

    def test_oversized_reply(self):
        self.proc.stdout.read.side_effect = [b"x"*4096, b"x"]
        report = live.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.assertNotIn("xxx", json.dumps(report))
        self.assertEqual(self.events, ["guard", "exec", "stop", "billing"])

    def test_billing_failure(self):
        self.billing.side_effect = ValueError
        report = live.run(self.rental, self.args)
        self.assertTrue(report["receiver"]["success"])
        self.assertFalse(report["success"])
        self.assertTrue(report["stop_or_billing_error"])

    def model_fixture(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.args.release = root / "release"
        self.args.models = root / "models"
        self.state["quote"]["plan"]["download_bytes"] = 4 * 8192
        source = live.RUNTIME.read_bytes().replace(b"\r\n", b"\n")
        data = {"models/w.bin": b"\x00\xffweights", "app/wdv3_server/runtime.py": source, "app/a.py": b"",
                "probe.py": b"probe"}
        pins = {}
        for name, content in data.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            pins[name] = (path, len(content), hashlib.sha256(content).hexdigest())
        self.extra = {k: v[1:] for k, v in pins.items()}
        self.payload += b"".join(data[k] for k in sorted(data))
        self.enterContext(patch.object(live, "PROBE", pins.pop("probe.py")[0]))
        reference = root / "runtime.py"
        reference.write_bytes(source.replace(b"\n", b"\r\n"))
        self.enterContext(patch.object(live, "RUNTIME", reference))
        self.pack = self.enterContext(patch("audit.pod_model_pack.prepare", return_value=pins))
        self.parse = self.enterContext(patch.object(live.receiver, "model_summary", wraps=live.receiver.model_summary))
        self.after_ack(b'{"success":true,"stage":"passed"}\n')

    def after_ack(self, *chunks):
        ack = [b"WDV3-RAM-", b"OK-v1\n"]
        response = iter((*chunks, b""))
        eof = asyncio.Event()
        self.proc.stdin.write_eof.side_effect = eof.set

        async def read(limit):
            if ack:
                self.proc.stdin.write.assert_not_called()
                return ack.pop(0)
            await asyncio.wait_for(eof.wait(), 1)
            return next(response)

        self.proc.stdout.read.side_effect = read

    def test_model_check_only_and_pair_required(self):
        self.model_fixture()
        self.enterContext(patch.object(live.logging, "disable"))
        gpu = self.enterContext(patch.object(live, "GPU"))
        args = ["--check-only", "--pack", str(self.args.pack), "--manifest-sha256", self.args.manifest_sha256,
                "--install-sha256", self.args.install_sha256]
        release = ["--release", str(self.args.release)]
        models = ["--models", str(self.args.models)]
        for option in (release, models):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                live.main(args + option)
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(live.main(args + release + models), 0)
        report = json.loads(out.getvalue())
        self.assertEqual((report["files"], report["bytes"]), (80, len(self.payload)))
        self.assertEqual(self.pack.call_args.args[:2], (self.args.release, self.args.models))
        self.assertNotIn(str(self.args.models), out.getvalue())
        live.RUNTIME.write_bytes(b"different\n")
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(live.main(args + release + models), 1)
        self.assertFalse(json.loads(out.getvalue())["success"])
        gpu.assert_not_called()
        self.connect.assert_not_called()

    def test_model_stream_order_pins_and_reply(self):
        self.model_fixture()
        self.parse.return_value = {"success": True, "stage": "passed", "probe": {"success": True}}
        raw = (json.dumps(self.parse.return_value) + "\n").encode().rjust(8192)
        self.after_ack(raw[:4096], raw[4096:])
        with patch.object(live.receiver, "command", wraps=live.receiver.command) as build:
            report = live.run(self.rental, self.args)
        self.assertTrue(report["success"], report)
        self.assertEqual(build.call_count, 2)
        for call in build.call_args_list:
            self.assertEqual(len(call.args[2]), 76)
            self.assertEqual(call.kwargs["extra"], self.extra)
        self.assertLessEqual(build.call_args.args[3], 2470)
        self.assertEqual(report["uploaded"], len(self.payload))
        self.assertEqual(b"".join(c.args[0] for c in self.proc.stdin.write.call_args_list), self.payload)
        self.proc.stdin.write_eof.assert_called_once()
        self.parse.assert_called_once_with(raw)
        self.assertEqual(self.events, ["guard", "exec", "stop", "billing"])

    def test_model_probe_failure(self):
        self.model_fixture()
        self.after_ack(b'{"success":false,"stage":"probe"}\n')
        report = live.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.assertEqual(report["receiver"]["stage"], "probe")

    def test_model_rejects_plain_installer_success(self):
        self.model_fixture()
        report = live.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.assertNotIn("receiver", report)

    def test_model_reply_too_large(self):
        self.model_fixture()
        self.after_ack(b"x"*8192, b"x")
        report = live.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.parse.assert_not_called()

    def gate_failure(self):
        report = live.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.assertEqual(report["uploaded"], 0)
        self.assertEqual(report["upload_reserved"], self.state["installation"]["bytes"])
        self.proc.stdin.write.assert_not_called()
        self.proc.stdin.write_eof.assert_not_called()
        self.assertEqual(self.events, ["guard", "exec", "stop", "billing"])
        return report

    def denial_before_ack(self, stage, error):
        self.model_fixture()
        denial = dict(success=False, stage=stage, memory=dict(
            error=error, cgroup="v2", membership=True, limit=True, usage=False))
        raw = (json.dumps(denial) + "\n").encode()
        self.proc.stdout.read.side_effect = [raw[:3], raw[3:], b""]
        self.assertEqual(self.gate_failure()["receiver"], denial)
        self.parse.assert_called_once_with(raw)

    def test_memory_unknown_before_ack(self):
        self.denial_before_ack("memory_unknown", "missing")

    def test_memory_low_before_ack(self):
        self.denial_before_ack("memory_low", "low")

    def test_silent_gate_timeout(self):
        self.model_fixture()
        async def silent(limit):
            await asyncio.Event().wait()
        self.proc.stdout.read.side_effect = silent
        with patch.object(live, "RAM_TIMEOUT", 0.01):
            self.gate_failure()

    def test_ack_timeout_during_supervision_aborts_before_recovery(self):
        self.model_fixture()
        resume = threading.Event()
        timed_out = threading.Event()

        def paused():
            if not resume.wait(2):
                timed_out.set()
                raise TimeoutError
            return nullcontext(self.state)

        def ack(limit):
            self.rental._supervised.side_effect = paused
            return live.RAM_ACK

        self.proc.stdout.read.side_effect = ack
        self.conn.abort.side_effect = resume.set
        with patch.object(live, "RAM_TIMEOUT", .05):
            self.gate_failure()
        self.conn.abort.assert_called_once()
        self.assertFalse(timed_out.is_set())

    def test_bad_ack(self):
        self.model_fixture()
        self.proc.stdout.read.side_effect = [b"WDV3-RAM-OK-v1\r\nsecret\n", b""]
        self.assertNotIn("secret", json.dumps(self.gate_failure()))

    def test_oversize_gate(self):
        self.model_fixture()
        self.proc.stdout.read.side_effect = [b"x"*8192, b"x"]
        self.gate_failure()
        self.proc.stdout.read.assert_awaited_with(1)
        self.parse.assert_not_called()

    def test_early_success_after_ack(self):
        self.model_fixture()
        self.parse.return_value = {"success": True}
        self.proc.stdout.read.side_effect = [live.RAM_ACK, b'{"success":true}\n', b""]
        self.assertNotIn("receiver", self.gate_failure())

    def test_partial_terminal_reply_after_ack_blocks_first_write(self):
        self.model_fixture()
        chunks = iter((live.RAM_ACK, b'{"success":f'))

        async def read(limit):
            part = next(chunks, None)
            if part is None:
                await asyncio.wait_for(asyncio.Event().wait(), 0.1)
            return part

        self.proc.stdout.read.side_effect = read
        self.gate_failure()
        self.assertEqual(self.proc.stdout.read.await_count, 2)
        self.parse.assert_not_called()

    def test_no_ack_success(self):
        self.model_fixture()
        self.parse.return_value = {"success": True}
        self.proc.stdout.read.side_effect = [b'{"success":true}\n', b""]
        self.assertNotIn("receiver", self.gate_failure())

    def test_late_ack(self):
        self.model_fixture()
        def late(limit):
            self.advance(30)
            return live.RAM_ACK
        self.proc.stdout.read.side_effect = late
        self.gate_failure()

    def test_supervision_lost_during_ack(self):
        self.model_fixture()
        def lost(limit):
            self.rental._supervised.side_effect = PermissionError
            return live.RAM_ACK
        self.proc.stdout.read.side_effect = lost
        self.gate_failure()

    def test_model_changed_after_reservation(self):
        self.model_fixture()
        def swap(cmd, **kwargs):
            self.assertIn("installation", self.state)
            (self.args.models / "w.bin").write_bytes(b"sensitive")
            return self.process(cmd)
        self.conn.create_process.side_effect = swap
        # Keep the two command sizes stable even during edits to the receiver
        # and runtime. test_model_stream_order_pins_and_reply builds real SSH commands.
        with patch.object(live.receiver, "command", return_value="fixture"):
            report = live.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.assertEqual(report.get("failed_at"), "upload", report)
        remaining = self.extra["models/w.bin"][0] + self.extra["probe.py"][0]
        self.assertEqual(report["uploaded"], len(self.payload) - remaining)
        self.proc.stdin.write_eof.assert_not_called()
        self.assertNotIn(b"sensitive", b"".join(c.args[0] for c in self.proc.stdin.write.call_args_list))
        self.assertEqual(self.events, ["guard", "exec", "stop", "billing"])

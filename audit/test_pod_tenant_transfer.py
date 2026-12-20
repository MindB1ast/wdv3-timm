"""Local fixture bytes and simulated SSH pipes only."""

from hashlib import sha256
import io
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from audit import pod_tenant_delivery as delivery, pod_tenant_transfer as transfer
from audit.test_pod_tenant_delivery import DeliveryFixture, ShortStream
from manager.pod_transport import SSHTransport


class _Input(ShortStream):
    def close(self):
        if not self.closed:
            self.data = self.getvalue()
        super().close()


class _Peer:
    def __init__(self, ack, status=0):
        self.stdin = _Input()
        self.stdout = ShortStream(ack)
        self.returncode = None
        self.status = status
        self.killed = threading.Event()

    def kill(self):
        self.killed.set()

    def wait(self, timeout):
        self.returncode = -9 if self.killed.is_set() else self.status
        return self.returncode


class TransferTests(DeliveryFixture):
    def setUp(self):
        super().setUp()
        self.hosts = self.base / "known_hosts"
        self.hosts.write_bytes(b"[owned]:2222 ssh-ed25519 AAAA\n")
        self.ssh = SSHTransport("owned", "operator", 2222, 8189, self.base / "key",
                                self.hosts, "never-forward-this-token")
        self.source = Path(delivery.__file__).read_bytes()
        self.pin = sha256(self.source).hexdigest()
        self.dest = "/home/operator/new-slot"
        self.options = dict(self.approved, expected_node=self.ssh.node,
                            destination=self.dest, receiver_sha256=self.pin,
                            max_bytes=delivery.LIMIT)
        self.ack = delivery._encode([self.pin, self.dest, self.plan]) + b"\n"
        self.peer = _Peer(self.ack)
        self.local_python = subprocess.Popen
        self.spawn = self.enterContext(patch.object(subprocess, "Popen", return_value=self.peer))

    def upload(self, **changes):
        return transfer.transfer(self.ssh, *self.inputs, **(self.options | changes))

    def snapshot(self, args):
        prefix = '-oUserKnownHostsFile="'
        option, = [a for a in args if a.startswith(prefix)]
        return Path(option[len(prefix):-1])

    def test_exact_stream_command_and_limit(self):
        receipt = self.upload()
        self.spawn.assert_called_once()
        args, = self.spawn.call_args.args
        ssh = self.ssh.command()
        snapshot = self.snapshot(args)
        self.assertNotEqual(snapshot.parent, self.hosts.parent)
        self.assertFalse(snapshot.parent.exists())
        ssh[ssh.index(f'-oUserKnownHostsFile="{self.hosts.as_posix()}"')] = (
            f'-oUserKnownHostsFile="{snapshot.as_posix()}"')
        self.assertEqual(args[:-1], [*ssh[:-3], ssh[-1]])
        self.assertIn("-T", args)
        self.assertNotIn("-W", args)
        self.assertNotIn(self.ssh.token, repr(args))
        self.assertEqual(shlex.split(args[-1])[-9:-7], [self.pin, str(len(self.source))])
        self.assertEqual(self.peer.stdin.data, self.source + self.wire())
        self.assertEqual(receipt["delivery"], self.plan)
        self.assertEqual(receipt["ack_bytes"], len(self.ack))
        total = len(args[-1].encode("ascii")) + len(self.peer.stdin.data)
        self.assertEqual(receipt["sent_bytes"], total)
        self.assertFalse(self.peer.killed.is_set())
        with self.assertRaises(ValueError):
            self.upload(max_bytes=total - 1)
        self.spawn.assert_called_once()
        self.spawn.return_value = _Peer(self.ack)
        self.assertEqual(self.upload(max_bytes=total), receipt)

    def test_reject_before_spawn(self):
        for field in ("expected_node", "receiver_sha256", "expected_manifest_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.upload(**{field: "0" * 64})
        for path in ("relative", "/home/../x", "/x;id", "/home/x\n"):
            with self.assertRaises(ValueError):
                self.upload(destination=path)
        with self.assertRaises(TimeoutError):
            self.upload(deadline=0)
        self.wheel.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.upload()
        self.spawn.assert_not_called()

    def test_key_changed_at_spawn(self):
        def changed(*args, **kwargs):
            self.hosts.write_bytes(b"[owned]:2222 ssh-ed25519 BBBB\n")
            return self.peer

        self.spawn.side_effect = changed
        with self.assertRaises(RuntimeError):
            self.upload()
        self.assertEqual(self.peer.stdin.data, b"")
        self.assertTrue(self.peer.killed.is_set())

    def test_destination_name_max_before_ssh(self):
        component = "a" * 255
        for path in (f"/home/{component}b/slot", f"/home/{component}b"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.upload(destination=path)
        self.spawn.assert_not_called()
        destination = f"/home/{component}/{component}"
        ack = delivery._encode([self.pin, destination, self.plan]) + b"\n"
        self.spawn.return_value = _Peer(ack)
        self.assertEqual(self.upload(destination=destination)["delivery"], self.plan)
        self.spawn.assert_called_once()

    def test_late_popen_kills_and_reaps_after_exec_request_without_stdin(self):
        def late(*args, **kwargs):
            clock.return_value = 101.0
            return self.peer

        self.spawn.side_effect = late
        with patch.object(time, "monotonic", return_value=90.0) as clock, \
                patch.object(self.peer.stdin, "write", wraps=self.peer.stdin.write) as write, \
                patch.object(self.peer, "wait", wraps=self.peer.wait) as wait, \
                self.assertRaises(TimeoutError):
            self.upload(deadline=100.0)
        self.spawn.assert_called_once()
        self.assertIn(transfer._BOOTSTRAP, shlex.split(self.spawn.call_args.args[0][-1]))
        write.assert_not_called()
        self.assertEqual(self.peer.stdin.data, b"")
        self.assertTrue(self.peer.killed.is_set())
        wait.assert_called_once_with(timeout=1)
        self.assertEqual(self.peer.returncode, -9)

    def test_transient_original_swap_cannot_change_ssh_pin(self):
        original = self.hosts.read_bytes()
        wait = self.peer.wait

        def swapped(args, **kwargs):
            path = self.snapshot(args)
            self.hosts.write_bytes(b"[owned]:2222 ssh-ed25519 BBBB\n")
            try:
                self.assertEqual(path.read_bytes(), original)
                if os.name == "posix":
                    self.assertEqual(path.parent.stat().st_mode & 0o077, 0)
                    self.assertEqual(path.stat().st_mode & 0o077, 0)
            finally:
                self.hosts.write_bytes(original)

            def finish(timeout):
                self.assertEqual(path.read_bytes(), original)
                return wait(timeout)

            self.peer.wait = finish
            return self.peer

        self.spawn.side_effect = swapped
        self.upload()
        self.assertFalse(self.snapshot(self.spawn.call_args.args[0]).exists())

    def test_windows_oversized_utf16_command_refused_before_spawn(self):
        self.ssh = SSHTransport("owned", "operator", 2222, 8189, self.base / ("😀" * 16384),
                                self.hosts, "unused")
        with patch.object(transfer, "sys", SimpleNamespace(platform="win32")), \
                self.assertRaises(ValueError):
            self.upload()
        self.spawn.assert_not_called()

    def test_handshake_consumes_remote_budget(self):
        with patch.object(time, "time", return_value=1000.0), \
                patch.object(time, "monotonic", return_value=100.0):
            self.upload(deadline=110.0)
        command = shlex.split(self.spawn.call_args.args[0][-1])
        argv = command[command.index("-c") + 1:]
        self.assertEqual(float(argv[4]), 1010.0)
        for now, expected in ((1006.0, 3.0), (1009.0, None)):
            stream = io.BytesIO(b"!")
            with patch.object(time, "time", return_value=now), \
                    patch.object(time, "monotonic", return_value=42.0), \
                    patch.object(sys, "argv", argv), \
                    patch.object(sys, "stdin", SimpleNamespace(buffer=stream)), \
                    patch.object(signal, "ITIMER_REAL", 0, create=True), \
                    patch.object(signal, "setitimer", create=True) as timer, \
                    self.assertRaises(SystemExit):
                exec(argv[0], {})
            if expected is None:
                timer.assert_not_called()
                self.assertEqual(stream.tell(), 0)
            else:
                timer.assert_called_once_with(0, expected)

    @unittest.skipUnless(sys.platform == "linux" and os.environ.get("WDV3_PRIVATE_DELIVERY_PARENT"),
                         "opt-in nonroot Linux private parent")
    def test_local_isolated_bootstrap_receive_and_actual_ack(self):
        from audit import pod_tenant_install as installer

        parent = installer._root(os.environ["WDV3_PRIVATE_DELIVERY_PARENT"])
        installer._private(parent)

        def local(args, **kwargs):
            # Replace only OpenSSH; keep the exact script, pins, pipes and exit status.
            command = shlex.split(args[-1])
            self.assertEqual(command[:5], ["exec", "/usr/bin/env", "-i", "PATH=/usr/bin:/bin",
                                           "/usr/bin/python3"])
            self.assertEqual(command[5:10], ["-I", "-S", "-B", "-c", transfer._BOOTSTRAP])
            return self.local_python([sys.executable, *command[5:]], env={"PATH": "/usr/bin:/bin"},
                                     **kwargs)

        self.spawn.side_effect = local
        with tempfile.TemporaryDirectory(dir=parent, prefix="transfer-") as directory:
            dest = Path(directory) / "slot"
            try:
                receipt = self.upload(destination=str(dest))
                expected = delivery._encode([self.pin, str(dest), self.plan]) + b"\n"
                self.assertEqual(receipt["ack_bytes"], len(expected))
                self.assertEqual(receipt["delivery"], self.plan)
                self.assertEqual(installer._check_pin(dest / "check"), self.pins["check_sha256"])
                self.assertEqual((dest / "root/standalone/wheels" / self.wheel.name).read_bytes(),
                                 self.wheel.read_bytes())
                self.assertFalse((dest / "root/.install").exists())
            finally:
                for folder, _, _ in os.walk(directory):
                    Path(folder).chmod(0o700)

    def test_bootstrap_refuses_corrupt_source_before_execution(self):
        self.upload()
        command = shlex.split(self.spawn.call_args.args[0][-1])
        argv = command[command.index("-c") + 1:]
        for source in (self.source[:-1], b"!" + self.source[1:]):
            with patch.object(sys, "argv", argv), \
                    patch.object(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(source))), \
                    patch.object(signal, "ITIMER_REAL", 0, create=True), \
                    patch.object(signal, "setitimer", create=True), \
                    self.assertRaises(SystemExit) as stopped:
                exec(argv[0], {})
            self.assertEqual(stopped.exception.code, 1)

    def test_ack_loss_substitution_extra_output_and_failed_exit(self):
        changed = self.ack.replace(self.pin.encode(), b"0" * 64)
        wrong = delivery._encode([self.pin, self.dest, dict(self.plan, files=1)]) + b"\n"
        for ack, status in ((b"", 0), (self.ack[:-1], 0), (changed, 0), (wrong, 0),
                            (self.ack + b"x", 0), (self.ack, 255)):
            self.spawn.reset_mock()
            peer = self.spawn.return_value = _Peer(ack, status)
            with self.subTest(size=len(ack), status=status), self.assertRaises(RuntimeError):
                self.upload()
            self.spawn.assert_called_once()
            self.assertEqual(len(peer.stdin.data), len(self.source) + self.plan["wire_bytes"])

    def test_broken_pipe_no_retry(self):
        def cleanup():
            self.peer.killed.set()
            clock.return_value = 101.0  # Reaping crosses the deadline after the pipe broke.

        with patch.object(time, "monotonic", return_value=99.0) as clock, \
                patch.object(threading, "Timer"), patch.object(self.peer, "kill", cleanup), \
                patch.object(self.peer.stdin, "write", side_effect=BrokenPipeError), \
                self.assertRaises(RuntimeError) as error:
            self.upload(deadline=100.0)
        self.assertIsInstance(error.exception.__context__, BrokenPipeError)
        self.spawn.assert_called_once()
        self.assertTrue(self.peer.killed.is_set())

    def test_reap_timeout_preserves_broken_pipe_and_reports_unconfirmed_exit(self):
        primary = BrokenPipeError()
        failure = subprocess.TimeoutExpired("private command", 1)
        with patch.object(self.peer.stdin, "write", side_effect=primary), \
                patch.object(self.peer, "wait", side_effect=failure) as wait, \
                self.assertRaises(RuntimeError) as error:
            self.upload()
        self.spawn.assert_called_once()
        wait.assert_called_once_with(timeout=1)
        self.assertTrue(self.peer.killed.is_set())
        self.assertIs(error.exception.__context__, primary)
        self.assertEqual(primary.__notes__, ["local SSH reap unconfirmed"])
        self.assertEqual(error.exception.__notes__, primary.__notes__)
        self.assertNotIn("private command", str(error.exception))

    def test_watchdog_fires_before_next_windows_clock_tick(self):
        def interrupted(_):
            timer.call_args.args[1]()
            self.assertTrue(self.peer.killed.is_set())
            raise BrokenPipeError

        with patch.object(time, "monotonic", return_value=99.999), \
                patch.object(threading, "Timer") as timer, \
                patch.object(self.peer.stdin, "write", side_effect=interrupted), \
                self.assertRaises(TimeoutError):
            self.upload(deadline=100.0)
        self.spawn.assert_called_once()
        self.assertEqual(self.peer.returncode, -9)

    def test_deadline_interrupts_blocked_write_and_missing_ack(self):
        def stalled(_):
            if not peer.killed.wait(2):
                raise AssertionError("watchdog did not interrupt pipe")
            raise BrokenPipeError

        def send(sink, *args, **kwargs):
            for start in range(0, len(wire), delivery.BLOCK):
                delivery._write(sink, wire[start:start + delivery.BLOCK], kwargs["deadline"])
            return self.plan

        wire = self.wire()
        for method in ("write", "read"):
            self.spawn.reset_mock()
            peer = self.spawn.return_value = _Peer(b"")
            pipe = peer.stdin if method == "write" else peer.stdout
            with self.subTest(method=method), patch.object(delivery, "plan", return_value=self.plan), \
                    patch.object(delivery, "write", side_effect=send), \
                    patch.object(pipe, method, side_effect=stalled), self.assertRaises(TimeoutError):
                self.upload(deadline=time.monotonic() + 0.2)
            self.spawn.assert_called_once()
            self.assertEqual(peer.returncode, -9)

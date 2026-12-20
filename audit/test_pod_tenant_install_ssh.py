"""Simulated transfer, SSH pipes, Linux filesystem, clock and installer only."""

from dataclasses import replace
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import shlex
import stat
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from audit import pod_tenant_install as installer, pod_tenant_install_ssh as remote
from audit.test_pod_tenant_transfer import _Peer
from manager.pod_transport import SSHTransport


class InstallSSHTests(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).absolute()
        self.hosts = base / "known_hosts"
        self.hosts.write_bytes(b"[owned]:2222 ssh-ed25519 AAAA\n")
        self.ssh = SSHTransport("owned", "operator", 2222, 8189, base / "key",
                                self.hosts, "never-forward-this-token")
        pins = dict(check_sha256="a" * 64, standalone_sha256="b" * 64, models_sha256="c" * 64)
        self.options = dict(**pins, expected_node=self.ssh.node, destination="/home/operator/slot",
                            receiver_sha256="d" * 64, expected_manifest_sha256="e" * 64)
        self.report = dict(schema=remote.delivery.SCHEMA, **pins, manifest_sha256="e" * 64,
                           files=20, wire_bytes=10000)
        self.upload = self.enterContext(patch.object(remote.transfer, "transfer", return_value={
            "delivery": self.report, "receiver_sha256": "d" * 64}))
        self.receipt = dict(schema="pod-tenant-install-v1", **pins, ok=True, python="3.11",
                            cuda="12.6", runtime_checked=True, imports_checked=True)
        self.ack = (json.dumps(self.receipt, sort_keys=True) + "\n").encode("ascii")
        self.peer = _Peer(self.ack)
        self.spawn = self.enterContext(patch.object(subprocess, "Popen", return_value=self.peer))
        self.deadline = time.monotonic() + 120

    def deliver(self):
        return remote.deliver(self.ssh, "code", "models", "check", deadline=self.deadline,
                              max_bytes=20000, **self.options)

    def install(self, delivered, **changes):
        return remote.install(self.ssh, delivered,
                              **(self.options | {"deadline": self.deadline} | changes))

    def sealed(self, delivered, challenge="1" * 64):
        with patch.object(remote.secrets, "token_hex", return_value=challenge):
            return remote.install_sealed(self.ssh, delivered, deadline=self.deadline, **self.options)

    def seal_line(self, binding):
        fingerprint = sha256(json.dumps(binding, separators=(",", ":")).encode()).hexdigest()
        return f"pod-tenant-install-v2 {fingerprint} {'1'*64} {'f'*64}\n".encode()

    def test_seal_evidence_is_local_and_bound(self):
        delivered = self.deliver()
        line = self.seal_line(delivered.binding)
        self.spawn.return_value = _Peer(self.ack + line)
        proof = self.sealed(delivered)
        binding = remote._binding(self.ssh, **self.options)
        receipt, pin = remote.sealed_installation(proof, binding)
        self.assertEqual((receipt, pin), (self.receipt, "f"*64))
        receipt.clear()
        self.assertEqual(remote.sealed_installation(proof, binding)[0], self.receipt)
        for fake in (self.receipt, delivered, type(proof)()):
            with self.assertRaises(ValueError):
                remote.sealed_installation(fake, binding)
        with self.assertRaises(ValueError):
            remote.sealed_installation(proof, ("/other", binding[1]))
        with patch.object(remote.os, "getpid", return_value=-1), self.assertRaises(ValueError):
            remote.sealed_installation(proof, binding)
        with self.assertRaises(ValueError):
            self.install(delivered)
        args, = self.spawn.call_args.args
        self.assertLess(len(subprocess.list2cmdline(args).encode("utf-16-le")), 32767 * 2)
        source = shlex.split(args[-1])[8]
        self.assertIn("def venv_digest(", source)
        self.assertIn(line.decode().split(" ", 1)[1].rsplit(" ", 1)[0], source)
        self.spawn.assert_called_once()

    def test_sealed_rejects_partial_replay_extra_and_failed_exit(self):
        line = self.seal_line(self.deliver().binding)
        other = self.seal_line(("/other", self.deliver().binding[1]))
        for tail, status in ((b"", 0), (line[:-1], 0), (line + b"x", 0), (other, 0),
                             (line.replace(b"1"*64, b"2"*64), 0),
                             (line.replace(b"f"*64, b"F"*64), 0), (line, 1)):
            with self.subTest(tail=tail, status=status):
                delivered = self.deliver()
                self.spawn.return_value = _Peer(self.ack + tail, status)
                with self.assertRaises(RuntimeError):
                    self.sealed(delivered)
                with self.assertRaises(ValueError):
                    self.install(replace(delivered))

    def test_v1_claim_blocks_sealing(self):
        delivered = self.deliver()
        self.install(replace(delivered))
        delivered.claim.release()
        with self.assertRaises(ValueError):
            self.sealed(delivered)
        self.spawn.assert_called_once()

    def test_seal_requires_actual_delivery_in_this_process(self):
        delivered = self.deliver()
        for fake in (remote._Delivered(delivered.binding, delivered.receipt),
                     remote._Delivered(delivered.binding, delivered.receipt, delivered.claim),
                     replace(delivered), replace(delivered, claim=remote.threading.Lock()),
                     delivered.receipt):
            with self.subTest(fake=type(fake)), self.assertRaises(ValueError):
                self.sealed(fake)
        with patch.object(remote.os, "getpid", return_value=-1), self.assertRaises(ValueError):
            self.sealed(delivered)
        other = self.deliver()
        object.__setattr__(delivered, "claim", other.claim)
        with self.assertRaises(ValueError):
            self.sealed(delivered)
        self.assertFalse(other.claim.locked())
        self.spawn.assert_not_called()

    def test_seal_checks_entire_snapshot_before_claim(self):
        delivered = self.deliver()
        for mapping, changes in ((delivered.receipt, {"sent_bytes": 1}),
                                 (self.report, {"files": 20.0}),
                                 (self.report, {"wire_bytes": 9999}),
                                 (self.report, {"extra": object()})):
            with self.subTest(changes=changes), patch.dict(mapping, changes), \
                    self.assertRaises(ValueError):
                self.sealed(delivered)
        self.assertFalse(delivered.claim.locked())
        self.spawn.assert_not_called()

    def test_unconfirmed_seal_cannot_be_retried_with_reset_lock(self):
        delivered = self.deliver()
        copy = replace(delivered)
        with self.assertRaises(RuntimeError):
            self.sealed(delivered)  # v1 ACK alone
        delivered.claim.release()
        with self.assertRaises(ValueError):
            self.install(copy)
        with self.assertRaises(ValueError):
            self.sealed(delivered)
        self.spawn.assert_called_once()

    def test_receipt_changed_during_spawn_never_authorizes_install(self):
        delivered = self.deliver()

        def mutate(*args, **kwargs):
            self.report["files"] += 1
            return self.peer

        self.spawn.side_effect = mutate
        with self.assertRaises(RuntimeError):
            self.sealed(delivered)
        self.assertEqual(self.peer.stdin.data, b"")
        self.assertTrue(self.peer.killed.is_set())
        with self.assertRaises(ValueError):
            self.install(delivered)
        self.spawn.assert_called_once()

    def test_seal_windows_limit_before_claim(self):
        delivered = self.deliver()
        with patch.object(remote.transfer.sys, "platform", "win32"), \
                patch.object(subprocess, "list2cmdline", return_value="x"*32767), \
                self.assertRaises(ValueError):
            self.sealed(delivered)
        self.spawn.assert_not_called()
        self.assertFalse(delivered.claim.locked())

    def test_seal_late_exit_rejected(self):
        delivered = self.deliver()
        peer = self.spawn.return_value = _Peer(self.ack + self.seal_line(delivered.binding))
        wait = peer.wait
        with patch.object(time, "monotonic", return_value=self.deadline - 60) as clock:
            def late(timeout):
                clock.return_value = self.deadline
                return wait(timeout)

            peer.wait = late
            with self.assertRaises(TimeoutError):
                self.sealed(delivered)
        self.assertTrue(delivered.claim.locked())

    def test_explicit_one_shot(self):
        delivered = self.deliver()
        copy = replace(delivered)
        self.spawn.assert_not_called()
        self.assertEqual(self.install(delivered), self.receipt)
        for used in (delivered, copy, replace(delivered)):
            with self.assertRaises(ValueError):
                self.install(used)
        self.spawn.assert_called_once()
        args, = self.spawn.call_args.args
        self.assertNotIn(self.ssh.token, repr(args))
        self.assertNotIn("-W", args)
        self.assertIn("-T", args)
        self.assertEqual(self.peer.stdin.data, b"1")
        command = shlex.split(args[-1])
        self.assertEqual(command[:8], ["exec", "/usr/bin/env", "-i", "PATH=/usr/bin:/bin",
                                       "HOME=/home/operator/slot/root", "/usr/bin/python3.11",
                                       "-ISB", "-c"])
        self.assertEqual(command[9:13], ["/home/operator/slot", "a"*64, "b"*64, "c"*64])
        self.assertLessEqual(float(command[13]), 120)
        self.assertLessEqual(float(command[14]), time.time() + 120)
        self.assertEqual(command[15], "6")

    def test_installer_main_wire_format(self):
        # Exercise the actual success branch and stdout encoder, intercepting
        # all host checks, subprocesses and the write to descriptor 1.
        root = self.hosts.parent / "root"
        for folder in (root, root / "standalone", root / "models"):
            folder.mkdir()
        for name in ("_host", "_private", "_readonly", "_space", "_run", "_venv_files"):
            self.enterContext(patch.object(installer, name))
        self.enterContext(patch.object(installer, "_root", return_value=root))
        self.enterContext(patch.object(installer, "_check_pin", return_value="a" * 64))
        with patch.object(installer, "os", wraps=installer.os) as os:
            os.write.side_effect = lambda fd, data: len(data)
            status = installer.main(["/home/operator/slot/root", "a"*64, "b"*64, "c"*64, "7200"])
            self.assertEqual(status, 0)
            os.write.assert_called_once_with(1, self.ack)
            line = os.write.call_args.args[1]
            receipt = json.loads(line)
            self.assertEqual(receipt["schema"], installer.SCHEMA)
            self.assertEqual(receipt, self.receipt)
            self.spawn.return_value = _Peer(line, status)
        self.assertEqual(self.install(self.deliver()), self.receipt)

    def test_late_spawn_never_authorizes_install(self):
        for now in (93, 101):
            with self.subTest(now=now), patch.object(time, "monotonic", return_value=90) as clock:
                peer = _Peer(self.ack)

                def late(*args, **kwargs):
                    clock.return_value = now
                    return peer

                self.spawn.reset_mock()
                self.spawn.side_effect = late
                delivered = self.deliver()
                with self.assertRaises(TimeoutError):
                    self.install(replace(delivered), deadline=100)
                self.assertEqual(peer.stdin.data, b"")
                self.assertTrue(peer.killed.is_set())
                self.assertEqual(peer.returncode, -9)
                with self.assertRaises(ValueError):
                    self.install(delivered, deadline=200)
                self.spawn.assert_called_once()

    def test_no_delivery_or_wrong_binding(self):
        delivered = self.deliver()
        self.upload.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            self.deliver()
        with self.assertRaises(ValueError):
            self.install(delivered.receipt)
        for key in self.options:
            value = "/home/operator/twin" if key == "destination" else "0" * 64
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.install(delivered, **{key: value})
        for path in ("relative", "/a/../b", "/a//b", "/a;id", "/a\n", "/" + "a"*256):
            with self.assertRaises(ValueError):
                self.install(delivered, destination=path)
        with self.assertRaises(TimeoutError):
            self.install(delivered, deadline=time.monotonic() + 7)
        with patch.dict(self.report, check_sha256="f" * 64), self.assertRaises(ValueError):
            self.install(delivered)
        self.hosts.write_bytes(b"[owned]:2222 ssh-ed25519 BBBB\n")
        with self.assertRaises(ValueError):
            self.install(delivered)
        self.spawn.assert_not_called()

    def test_unknown_never_retried(self):
        for ack, status in ((self.ack[:-1], 0), (self.ack + b"x", 0), (self.ack, 1),
                            (self.ack.replace(b"true", b"1"), 0),
                            (self.ack.replace(b"a"*64, b"f"*64), 0), (b"", 255)):
            with self.subTest(ack=ack, status=status):
                delivered = self.deliver()
                self.spawn.reset_mock()
                self.spawn.return_value = _Peer(ack, status)
                with self.assertRaisesRegex(RuntimeError, "^tenant installation unconfirmed$"):
                    self.install(delivered)
                with self.assertRaises(ValueError):
                    self.install(replace(delivered))
                self.spawn.assert_called_once()

    def test_full_ack_stalls_waiting_for_eof(self):
        delivered = self.deliver()
        read = self.peer.stdout.read
        received = bytearray()

        def stalled_eof(size):
            if len(received) < len(self.ack):
                block = read(size)
                received.extend(block)
                return block
            self.assertEqual(size, 1)
            self.assertEqual(received, self.ack)
            timer.return_value.start.assert_called_once()
            timer.return_value.cancel.assert_not_called()
            # Only the watchdog killing SSH releases this final read.
            timer.call_args.args[1]()
            self.assertTrue(self.peer.killed.is_set())
            raise BrokenPipeError

        with patch.object(remote.transfer.threading, "Timer") as timer, \
                patch.object(self.peer.stdout, "read", side_effect=stalled_eof), \
                patch.object(self.peer, "wait", wraps=self.peer.wait) as wait, \
                self.assertRaisesRegex(TimeoutError, "^tenant installation unconfirmed$"):
            self.install(delivered)
        wait.assert_called_once_with(timeout=1)
        self.assertEqual(self.peer.returncode, -9)
        with self.assertRaises(ValueError):
            self.install(replace(delivered))
        self.spawn.assert_called_once()

    def test_wait_timeout_redacted(self):
        self.peer.wait = Mock(side_effect=subprocess.TimeoutExpired("private", 1))
        with self.assertRaisesRegex(TimeoutError, "^tenant installation unconfirmed$") as caught:
            self.install(self.deliver())
        self.assertTrue(self.peer.killed.is_set())
        self.assertIn(remote.transfer._REAP_NOTE, caught.exception.__notes__)
        self.spawn.assert_called_once()


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        # Load only trusted function definitions. Intercept compilation and
        # execution of the simulated delivery; never run any fixture bytes.
        self.scope = {}
        exec(remote._BOOTSTRAP, self.scope)

        self.caps = "CapEff:\t0\nCapPrm:\t0\nCapAmb:\t0\nCapInh:\t0\nCapBnd:\tffff\n"
        fixture = self

        class FakePath(PurePosixPath):
            def lstat(self):
                return info(self)

            def read_text(self, **kwargs):
                fixture.assertEqual(str(self), "/proc/self/status")
                return fixture.caps

        slot = FakePath("/home/operator/slot")
        self.audit = slot / "check/audit"
        self.files = {self.audit / name: name.encode() for name in remote.delivery.CHECK}
        record = b"".join(sha256(data).hexdigest().encode() + b"  audit/" + data + b"\n"
                          for data in self.files.values())
        self.argv = [str(slot), sha256(record).hexdigest(), "b"*64, "c"*64, "90", "1080", "6"]
        self.dirs = {slot: ("root", "check"), slot / "root": ("standalone", "models"),
                     slot / "check": ("audit",), self.audit: remote.delivery.CHECK}
        self.links = set()

        def info(path):
            mode = stat.S_IFDIR | (0o500 if path.name in ("standalone", "models") else 0o700)
            if path in self.files:
                mode = stat.S_IFREG | 0o600
            if path in self.links:
                mode = stat.S_IFLNK | 0o777
            return SimpleNamespace(st_mode=mode, st_uid=1000, st_nlink=1,
                                   st_size=len(self.files.get(path, b"")))

        class FakeFile(io.BytesIO):
            def fileno(self):
                return 42

        def entries(path):
            scan = MagicMock()
            scan.__enter__.return_value = [SimpleNamespace(name=n) for n in self.dirs[path]]
            return scan

        os = MagicMock()
        os.getuid.return_value = os.geteuid.return_value = 1000
        os.getgid.return_value = os.getegid.return_value = 1000
        os.getgroups.return_value = [1000]
        os.scandir.side_effect = entries
        os.open.side_effect = lambda path, flags: path
        os.fdopen.side_effect = lambda path, mode: FakeFile(self.files[path])
        os.path.samestat.return_value = True
        clock = Mock()
        clock.monotonic.return_value = 0
        clock.time.return_value = 1000
        self.main = Mock(return_value=0)
        sig = SimpleNamespace(SIGALRM=14, SIG_DFL=0, SIG_BLOCK=0, ITIMER_REAL=0,
                              pthread_sigmask=Mock(return_value=set()), sigpending=Mock(return_value=set()),
                              getitimer=Mock(return_value=(0, 0)), getsignal=Mock(return_value=0),
                              signal=Mock(), setitimer=Mock())
        self.scope.update(Path=FakePath, os=os, time=clock, signal=sig,
                          sys=SimpleNamespace(platform="linux",
                                              stdin=SimpleNamespace(buffer=io.BytesIO(b"1"))),
                          compile=Mock(), exec=lambda code, scope: scope.update(main=self.main))

    def test_seal_only_after_success_under_same_alarm(self):
        sig = self.scope["signal"]
        wire = b"pod-tenant-install-v2 context " + b"f"*64 + b"\n"
        write = self.scope["os"].write
        write.return_value = len(wire)

        def measure(path):
            self.main.assert_called_once()
            self.assertEqual(str(path), self.argv[0] + "/root/wdv3-venv")
            sig.setitimer.assert_called_once_with(sig.ITIMER_REAL, 79)
            return "f"*64

        self.scope["venv_digest"] = measure
        self.assertEqual(self.scope["run"](self.argv, "context"), 0)
        write.assert_called_once_with(1, wire)

    def test_failure_or_late_measurement_cannot_seal(self):
        measure = self.scope["venv_digest"] = Mock(return_value="f"*64)
        self.main.return_value = 1
        self.assertEqual(self.scope["run"](self.argv, "context"), 1)
        measure.assert_not_called()
        self.main.return_value = 0
        self.scope["sys"].stdin.buffer = io.BytesIO(b"1")
        measure.side_effect = lambda path: setattr(self.scope["time"].time, "return_value", 1079)
        with self.assertRaises(ValueError):
            self.scope["run"](self.argv, "context")
        measure.assert_called_once()
        self.scope["os"].write.assert_not_called()

    def test_verified_bytes_and_absolute_budget(self):
        self.scope["time"].monotonic.side_effect = [0, 0, 1, 9, 10, 11]
        self.assertEqual(self.scope["run"](self.argv), 0)
        self.scope["compile"].assert_called_once_with(
            b"pod_tenant_install.py", str(self.audit / "pod_tenant_install.py"), "exec")
        # 80 s until UTC cutoff - 1 skew - 10 verification - 6 reserve.
        self.main.assert_called_once_with([self.argv[0] + "/root", *self.argv[1:4], "63"])
        sig = self.scope["signal"]
        sig.setitimer.assert_called_with(sig.ITIMER_REAL, 0)
        sig.signal.assert_called_with(sig.SIGALRM, sig.SIG_DFL)

    def test_installer_duration_boundary(self):
        for seconds, duration in ((7205.99, "7199"), (7206, "7200"), (86400, "7200")):
            with self.subTest(seconds=seconds):
                self.scope["sys"].stdin.buffer = io.BytesIO(b"1")
                self.main.reset_mock()
                argv = [*self.argv[:4], str(seconds), "90000", "6"]
                self.assertEqual(self.scope["run"](argv), 0)
                self.main.assert_called_once_with([argv[0] + "/root", *argv[1:4], duration])

    def test_capabilities_rejected_before_compile(self):
        clean = self.caps
        for key in ("CapEff", "CapPrm", "CapAmb", "CapInh"):
            for value in ("", key + ":\t1\n", (key + ":\t0\n") * 2, key + ":\tinvalid\n"):
                with self.subTest(key=key, value=value):
                    self.caps = clean.replace(key + ":\t0\n", value)
                    self.scope["sys"].stdin.buffer = io.BytesIO(b"1")
                    with self.assertRaises(ValueError):
                        self.scope["run"](self.argv)
                    self.scope["os"].open.assert_not_called()
                    self.scope["compile"].assert_not_called()
                    self.main.assert_not_called()

    def test_foreign_or_blocked_alarm_untouched(self):
        sig = self.scope["signal"]
        for method, result in (("pthread_sigmask", {sig.SIGALRM}),
                               ("sigpending", {sig.SIGALRM}), ("getitimer", (2, 0)),
                               ("getitimer", (0, 1)), ("getsignal", 1)):
            with self.subTest(method=method, result=result), patch.object(sig, method, return_value=result):
                with self.assertRaises(ValueError):
                    self.scope["run"](self.argv)
                sig.signal.assert_not_called()
                sig.setitimer.assert_not_called()
                self.scope["compile"].assert_not_called()

    def test_late_remote_start_or_permission(self):
        for ticks in ([0, 73], [0, 0, 73]):
            with self.subTest(ticks=ticks):
                self.scope["time"].monotonic.side_effect = ticks
                with self.assertRaises(ValueError):
                    self.scope["run"](self.argv)
                self.scope["os"].open.assert_not_called()
                self.scope["compile"].assert_not_called()

    def test_each_check_file_required_before_compile(self):
        for path in tuple(self.files):
            with self.subTest(path=path), patch.dict(self.files, {path: b"changed"}):
                self.scope["sys"].stdin.buffer = io.BytesIO(b"1")
                with self.assertRaises(ValueError):
                    self.scope["run"](self.argv)
                self.scope["compile"].assert_not_called()

    def test_check_file_identity_changed_at_open_or_after_read(self):
        os = self.scope["os"]
        for stage, matches in (("open", [False]), ("after_read", [True, False])):
            with self.subTest(stage=stage):
                os.reset_mock()
                os.path.samestat.side_effect = matches
                self.scope["sys"].stdin.buffer = io.BytesIO(b"1")
                data = next(iter(self.files.values()))
                stream = io.BytesIO(data)
                with patch.object(stream, "fileno", return_value=42), \
                        patch.object(stream, "read", wraps=stream.read) as read, \
                        patch.object(os, "fdopen", return_value=stream), \
                        self.assertRaises(ValueError):
                    self.scope["run"](self.argv)
                os.fstat.assert_called_once_with(42)
                self.assertEqual(os.path.samestat.call_count, len(matches))
                if stage == "open":
                    read.assert_not_called()
                else:
                    read.assert_called_once_with(len(data) + 1)
                self.assertTrue(stream.closed)
                self.scope["compile"].assert_not_called()
                self.main.assert_not_called()

    def test_links_extras_and_prior_claim(self):
        for path in (self.audit.parent.parent.parent, self.audit, next(iter(self.files))):
            self.links = {path}
            with self.assertRaises(ValueError):
                self.scope["checked"](self.audit.parent.parent, self.argv[1])
        self.links.clear()
        for folder, extra in ((self.audit, "__init__.py"), (self.audit.parent.parent / "root",
                                                           ".install")):
            with patch.dict(self.dirs, {folder: (*self.dirs[folder], extra)}):
                with self.assertRaises(KeyError) as caught:
                    self.scope["checked"](self.audit.parent.parent, self.argv[1])
                self.assertEqual(caught.exception.args, (extra,))

    def test_verification_consumed_reserve(self):
        self.scope["time"].monotonic.side_effect = [0, 0, 1, 73]
        with self.assertRaises(ValueError):
            self.scope["run"](self.argv)
        self.scope["compile"].assert_not_called()
        self.main.assert_not_called()

    def test_late_installer_entry(self):
        self.scope["time"].monotonic.side_effect = [0, 0, 1, 2, 73]
        with self.assertRaises(ValueError):
            self.scope["run"](self.argv)
        self.scope["compile"].assert_called_once()
        self.main.assert_not_called()
        sig = self.scope["signal"]
        sig.setitimer.assert_called_with(sig.ITIMER_REAL, 0)
        sig.signal.assert_called_with(sig.SIGALRM, sig.SIG_DFL)

"""Synthetic contract tests only. No Linux, GPU, launch or SSH claims."""
from contextlib import contextmanager
from dataclasses import asdict, replace
import io
import json
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

from manager.optimizer_contract import validate_profile
from manager.pod_client import Session
from manager.pod_transport import SSHTransport
from wdv3_server.contract import PROTOCOL, Plan, digest
from wdv3_server.manifest import LIMITS, RESERVE, Original
from wdv3_server.receipts import Environment
from . import pod_tenant_attestation as a
from .pod_session import Portion, Series
from .remote_rental import Blocked


class Observation(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.env = Environment("operator", "gpu ssh-ed25519 AAAA", 8189, "b"*32, digest("volume"))
        self.ssh = SSHTransport("gpu", "operator", 22, 8189, tmp / "key", tmp / "pin", digest("token"))
        self.ssh.known_hosts.write_text(self.env.host_pin, encoding="ascii")
        self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("no processes")))
        release = dict(standalone_sha256=digest("code"), models_sha256=digest("models"),
                       check_sha256=digest("check"))
        self.receipt = dict(schema="pod-tenant-install-v1", ok=True, python="3.11", cuda="12.6",
                            runtime_checked=True, imports_checked=True, **release)
        self.configure_paths("/data", "/data/slot")

    def configure_paths(self, volume, destination):
        release = {k: self.receipt[k] for k in ("standalone_sha256", "models_sha256", "check_sha256")}
        self.approval = dict(destination=destination, expected_node=self.env.node,
                             receiver_sha256=digest("receiver"), expected_manifest_sha256=digest("delivery"),
                             **release)
        root = destination + "/root"
        until = int(time.time()) + 600
        self.binding = dict(instance_id="gpu-1", generation=1, session="f"*32, deadline=until + 10.5)
        profile = validate_profile(dict(schema_version=1, name="ready", detectors=[],
            tagger=dict(model="vit", labels_sha256="d"*64, weights_sha256="c"*64),
            full=dict(gen_threshold=.6, char_threshold=.7)))
        entry = Original("a"*32, digest("image"), 10, "jpg", 2, 2)
        plan = Plan(PROTOCOL, "1"*32, 1, "tag", "ordinary", None, (entry.commitment,),
                    (1,), digest([profile]), LIMITS, "b"*64, "d"*64)
        session = Session(PROTOCOL, self.env.node, plan.session_id, 1, "2"*32, "tag", 10, 1, until)
        parts = (Portion(session, plan, "3"*32),)
        grants = dict(protocol=PROTOCOL, role="tag", session_id=plan.session_id,
                      generation=1, plans=[plan.sha256])
        slot = dict(plan=asdict(plan), entries=[asdict(entry)], grants=grants,
                    token=self.ssh.token, journal_id=session.journal_id, until=until)
        config = dict(directory=root + "/sessions/" + "4"*32, wd_models=root + "/models/wd",
                      yolo_models=root + "/models/yolo", device="cuda", profile=profile,
                      workspace=dict(ram=100, vram=200), max_bytes=1024, max_entries=2,
                      deadline=until, slots=[slot])
        code = release["standalone_sha256"]
        manifest = a.launch_manifest(root, code, self.env, config, parts, RESERVE + 99, 4096)
        self.tenant = a.TenantPython(root=root, installation_sha256=code, environment=self.env,
                                    config=config, manifest=manifest)
        self.series = Series(digest("campaign"), parts, code, digest(config), *a.budget(config),
                             40, 10, 4096, RESERVE + 99, launch_sha256=digest(manifest))
        self.kw = dict(volume=volume, uid=1001, deadline=time.time() + 20,
                       approval=self.approval, receipt=self.receipt)

    def observe(self, **kw):
        return a.attest(self.tenant, self.series, self.binding, self.ssh, **(self.kw | kw))

    def sealed(self, evidence, **kw):
        options = self.kw.copy()
        del options["receipt"]
        return a.attest_sealed(self.tenant, self.series, self.binding, self.ssh,
                               evidence=evidence, **(options | kw))

    def simulated_install(self):
        pins = self.approval
        deadline = time.monotonic() + 60
        report = dict(schema=a.delivery.SCHEMA, manifest_sha256=pins["expected_manifest_sha256"],
                      files=20, wire_bytes=10000,
                      **{k: pins[k] for k in ("check_sha256", "models_sha256", "standalone_sha256")})
        upload = dict(delivery=report, receiver_sha256=pins["receiver_sha256"])
        with patch.object(a.transfer, "transfer", return_value=upload):
            delivered = a.installer.deliver(self.ssh, "code", "models", "check", deadline=deadline,
                                            max_bytes=20000, **pins)
        ack = json.dumps(self.receipt, sort_keys=True) + "\n"
        line = f"pod-tenant-install-v2 {digest(delivered.binding)} {'1'*64} {digest('venv')}\n"
        proc = Mock(stdin=io.BytesIO(), stdout=io.BytesIO((ack + line).encode()), returncode=0)
        proc.wait.return_value = 0

        @contextmanager
        def fake(args, end):
            yield proc

        with patch.object(a.transfer, "_session", fake), patch.object(a.secrets, "token_hex", return_value="1"*64):
            return a.installer.install_sealed(self.ssh, delivered, deadline=deadline, **pins)

    def synthetic(self, transport, request, end):
        self.assertIs(transport, self.ssh)
        self.assertNotIn(self.ssh.token, json.dumps(request))
        reply = dict(request=digest(request), user="operator", uid=request["uid"], boot_id=self.env.boot_id,
                     volume_id=self.env.volume_id, gpu="9"*32, total_vram=500, free_vram=200,
                     free_disk=4096, free_ram=RESERVE + 100, observed=time.time())
        if request["schema"] == "pod-tenant-environment-v2":
            reply["venv_sha256"] = digest("venv")
        return reply

    def test_exact_limits_and_no_replay_or_launch(self):
        with patch.object(a, "_exchange", side_effect=self.synthetic) as channel:
            result = self.observe()
            old = self.synthetic(*channel.call_args.args)
        self.assertEqual(result["environment"], self.env.commitment)
        self.assertEqual(result["binding"], digest(self.binding))
        self.assertEqual(result["launch"], self.series.launch_sha256)
        self.assertEqual(result["schema"], "pod-tenant-environment-v1")
        self.assertNotIn("installation", result)
        self.assertNotIn("venv_sha256", result)
        with patch.object(a, "_exchange", return_value=old):
            with self.assertRaises(ValueError):
                self.observe()
        with self.assertRaisesRegex(Blocked, "not verified"):
            self.tenant.check_launch(self.series)

    def test_sealed_only_with_original_ack_and_independent_binding(self):
        evidence = self.simulated_install()
        with patch.object(a, "_exchange", side_effect=self.synthetic) as channel:
            for wrong in (None, self.receipt, type(evidence)()):
                with self.assertRaises(ValueError):
                    self.sealed(wrong)
            for key in ("receiver_sha256", "expected_manifest_sha256", "models_sha256", "check_sha256"):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    self.sealed(evidence, approval=self.approval | {key: digest("other")})
            with patch.object(a.os, "getpid", return_value=-1), self.assertRaises(ValueError):
                self.sealed(evidence)
            channel.assert_not_called()
            result = self.sealed(evidence)
            request = channel.call_args.args[1]
            self.assertEqual(request["schema"], "pod-tenant-environment-v2")
            self.assertEqual(request["venv_sha256"], digest("venv"))
            self.assertEqual(result["installation"], self.series.image_sha256)
            self.assertEqual(result["venv_sha256"], digest("venv"))
            self.assertLessEqual(len(a.delivery._encode(request)), a._LIMIT)
            with self.assertRaises(ValueError):
                self.sealed(result)
            channel.assert_called_once()
        with self.assertRaisesRegex(Blocked, "not verified"):
            self.tenant.check_launch(self.series)

    def test_sealed_rejects_missing_changed_or_late_measurement(self):
        evidence = self.simulated_install()
        for fault in ("missing", "changed", "challenge", "approval", "late"):
            def corrupt(transport, request, end):
                row = self.synthetic(transport, request, end)
                if fault == "missing":
                    del row["venv_sha256"]
                elif fault == "changed":
                    row["venv_sha256"] = digest("changed")
                elif fault == "challenge":
                    row["request"] = digest(request | {"venv_sha256": digest("changed")})
                elif fault == "approval":
                    approval["receiver_sha256"] = digest("changed")
                else:
                    mono.return_value = end
                return row

            approval = self.approval.copy()
            with self.subTest(fault=fault), patch.object(a.time, "monotonic", return_value=100.) as mono, \
                    patch.object(a, "_exchange", side_effect=corrupt) as channel:
                with self.assertRaises(TimeoutError if fault == "late" else ValueError):
                    self.sealed(evidence, approval=approval)
                channel.assert_called_once()

    def test_operator_source_and_wire_limits(self):
        root = "/" + "a"*254 + ("/" + "b"*254)*2 + "/" + "c"*253 + "/root"
        command = a._command(root, 1234567890.125, 29.5)
        self.assertLessEqual(len(command.encode("ascii")), a._COMMAND)
        args = shlex.split(command)
        self.assertEqual(args[5:8], ["/usr/bin/python3.11", "-ISB", "-c"])
        self.assertIn(a.VENV_DIGEST_SOURCE, args[8])
        with a.transfer._pinned_command(self.ssh, self.env.node, command) as ssh:
            self.assertLess(len(subprocess.list2cmdline(ssh).encode("utf-16-le")) // 2, 32767)
        with patch.object(a, "_COMMAND", len(command.encode("ascii")) - 1), self.assertRaises(ValueError):
            a._command(root, 1234567890.125, 29.5)

    def test_sealed_bound_before_delivery_matches_widest_wire_fields(self):
        paths = dict(root=self.tenant.root, volume=self.kw["volume"],
                     state=self.tenant._config["directory"], node=self.env.node)
        with patch.object(a.installer, "deliver") as deliver, \
                patch.object(a.secrets, "token_hex") as nonce, patch.object(a.time, "time") as clock:
            bound = a.sealed_request_bound(**paths)
            deliver.assert_not_called()
            nonce.assert_not_called()
            clock.assert_not_called()
        evidence = self.simulated_install()
        with patch.object(a, "_exchange", side_effect=self.synthetic) as channel:
            self.sealed(evidence, uid=2**32 - 2)
        request = channel.call_args.args[1]
        self.assertLessEqual(len(a.delivery._encode(request)), bound)
        widest = request | dict(issued=-1.7976931348623157e308, expires=-2.2250738585072014e-308)
        self.assertEqual(len(a.delivery._encode(widest)), bound)

    def test_sealed_bound_requires_matching_paths_and_node(self):
        root = self.tenant.root
        paths = dict(root=root, volume="/data", state=root + "/sessions/" + "4"*32, node=self.env.node)
        for change in (dict(volume="/dat"), dict(volume="/data/slot"), dict(volume=""),
                       dict(state="/data/other/root/sessions/" + "4"*32),
                       dict(state=paths["state"] + "/extra"), dict(state=paths["state"][:-1]),
                       dict(node="z"*64), dict(root="/data/slot/app", state="/data/slot/app/sessions/" + "4"*32)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                a.sealed_request_bound(**(paths | change))

    def test_sealed_bound_rejects_one_byte_over_before_delivery(self):
        # 1024-byte root, 1066-byte state and a 722/723-byte mount.
        for extra in (0, 1):
            volume = ("/" + "a"*229)*3 + "/" + "v"*(31 + extra)
            root = volume + "/" + "s"*199 + "/" + "d"*(96 - extra) + "/root"
            self.assertEqual(len(root), 1024)
            paths = dict(root=root, volume=volume, state=root + "/sessions/" + "4"*32,
                         node=self.env.node)
            if extra:
                with self.assertRaises(ValueError):
                    a.sealed_request_bound(**paths)
            else:
                self.assertEqual(a.sealed_request_bound(**paths), 4096)

    def test_sealed_exchange_wire_boundary_before_ssh(self):
        self.assertEqual(a._LIMIT, 4096)
        # Keep both UTC floats at 14 ASCII bytes. All hashes and the nonce have fixed width.
        self.enterContext(patch.object(a.time, "time", return_value=int(time.time()) + .125))
        prefix = ("/" + "a"*239)*3
        for size in (1335, 4096, 4097):
            with self.subTest(size=size):
                volume, destination = "/data", "/data/slot"
                if size != 1335:
                    # Move one byte from the slot to the mount, keeping root at 1024.
                    extra = size - 4096
                    volume = prefix + "/" + "v"*(27 + extra)
                    destination = volume + "/" + "s"*199 + "/" + "d"*(70 - extra)
                    self.assertEqual(len(destination), 1019)
                self.configure_paths(volume, destination)
                evidence = self.simulated_install()
                proc = Mock(returncode=0)
                proc.wait.return_value = 0

                def respond(data):
                    reply = self.synthetic(self.ssh, json.loads(bytes(data)), None)
                    proc.stdout = io.BytesIO(a.delivery._encode(reply) + b"\n")
                    return len(data)

                proc.stdin.write.side_effect = respond
                with patch.object(a, "_exchange", wraps=a._exchange) as channel, \
                        patch.object(a.transfer, "_pinned_command", wraps=a.transfer._pinned_command) as pin, \
                        patch.object(a.transfer, "_session") as session:
                    session.return_value.__enter__.return_value = proc
                    if size == 4097:
                        with self.assertRaises(ValueError):
                            self.sealed(evidence)
                        pin.assert_not_called()
                        session.assert_not_called()
                    else:
                        self.assertEqual(self.sealed(evidence)["free_disk"], 4096)
                channel.assert_called_once()
                request = channel.call_args.args[1]
                self.assertEqual(request["schema"], "pod-tenant-environment-v2")
                self.assertEqual(request["volume"], volume)
                self.assertEqual(request["root"], destination + "/root")
                self.assertEqual(request["state"], request["root"] + "/sessions/" + "4"*32)
                raw = a.delivery._encode(request)
                self.assertEqual(len(raw), size)
                if size <= 4096:
                    session.assert_called_once()
                    args = session.call_args.args[0]
                    self.assertEqual(shlex.split(args[-1])[4], "HOME=" + request["root"])
                    units = len(subprocess.list2cmdline(args).encode("utf-16-le")) // 2
                    self.assertLessEqual(units + 1, 32767)
                    proc.stdin.write.assert_called_once_with(raw)

    def test_collector_recomputes_pin_before_cuda(self):
        evidence = self.simulated_install()
        with patch.object(a, "_exchange", side_effect=self.synthetic) as channel:
            self.sealed(evidence)
        request = channel.call_args.args[1]
        identity = dict(uid=1001, user="operator", boot_id=self.env.boot_id, volume_id=self.env.volume_id)
        with patch.object(a, "_identity", return_value=identity), \
                patch.object(a, "_check_pin", return_value=request["check_sha256"]), \
                patch.object(a, "_readonly"), patch.object(a, "VERIFY", ""), patch.object(a.sys, "argv", []), \
                patch.object(a, "venv_digest", return_value=digest("different")) as measure, \
                patch.object(a, "_cuda") as gpu:
            with self.assertRaises(ValueError):
                a._collect(request)
            measure.assert_called_once_with(Path(request["root"]) / "wdv3-venv")
            gpu.assert_not_called()

    def test_independent_release_and_deadline_before_ssh(self):
        changes = [dict(receipt=self.receipt | {k: v}) for k, v in (
            ("ok", 1), ("runtime_checked", False), ("imports_checked", 1), ("extra", True),
            ("check_sha256", digest(1)), ("standalone_sha256", digest(2)), ("models_sha256", digest(3)))]
        changes.extend([dict(uid=True), dict(uid=0), dict(deadline=time.time() - 1),
                        dict(deadline=float("nan")), dict(volume="/elsewhere"),
                        dict(approval=self.approval | {"destination": "/data/other"}),
                        dict(approval=self.approval | {"expected_node": digest("wrong")})])
        with patch.object(a, "_exchange") as channel:
            for kw in changes:
                with self.subTest(kw=kw), self.assertRaises(ValueError):
                    self.observe(**kw)
            channel.assert_not_called()

    def test_missing_budget_and_changed_launch(self):
        original = self.series
        with patch.object(a, "_exchange") as channel:
            for key, value in (("install_bytes", original.install_bytes - 1),
                               ("setup_download", original.setup_download - 1),
                               ("launch_sha256", digest("other")), ("setup_s", 14)):
                self.series = replace(original, **{key: value})
                with self.subTest(key=key), self.assertRaises((ValueError, Blocked)):
                    self.observe()
            channel.assert_not_called()

    def test_incomplete_or_wrong_evidence(self):
        for key, value in (("free_disk", 4095), ("free_ram", RESERVE + 99), ("free_vram", 199),
                           ("free_ram", True), ("total_vram", 100), ("gpu", "0"*32),
                           ("user", "root"), ("uid", 0), ("uid", 1001.0), ("boot_id", "1"*32),
                           ("volume_id", digest("other")), ("observed", time.time() + 100),
                           ("observed", time.time() - 100), ("extra", 1), ("request", None)):
            def corrupt(*args):
                row = self.synthetic(*args)
                if value is None:
                    del row[key]
                else:
                    row[key] = value
                return row
            with self.subTest(key=key), patch.object(a, "_exchange", side_effect=corrupt):
                with self.assertRaises((ValueError, Blocked, MemoryError)):
                    self.observe()

    def test_ssh_budget_includes_spawn_io_eof_and_exit(self):
        request = dict(node=self.env.node, root=self.tenant.root, issued=100., expires=120.)
        for stage in ("pin", "spawn", "write", "read", "eof", "wait", "cleanup"):
            with self.subTest(stage=stage), patch.object(a.time, "time", return_value=100.) as utc, \
                    patch.object(a.time, "monotonic", return_value=50.) as mono:
                proc = Mock(returncode=0)

                def advance(where, value=None):
                    if stage == where:
                        if where in ("pin", "write", "eof", "cleanup"):
                            utc.return_value = 120.
                        else:
                            mono.return_value = 70.
                    return value

                @contextmanager
                def pin(transport, node, command):
                    self.assertEqual(shlex.split(command)[-2:], ["120.0", "20.0"])
                    advance("pin")
                    yield []

                @contextmanager
                def session(args, end):
                    self.assertEqual(end, 70.)
                    advance("spawn")
                    yield proc
                    advance("cleanup")

                proc.stdin.write.side_effect = lambda data: advance("write", 1 if stage == "write" else len(data))
                chunks = iter((b"{}\n", b""))

                def read(size):
                    chunk = next(chunks)
                    return advance("read" if chunk else "eof", chunk)

                proc.stdout.read.side_effect = read
                proc.wait.side_effect = lambda timeout: advance("wait", 0)
                with patch.object(a.transfer, "_pinned_command", pin), \
                        patch.object(a.transfer, "_session", session), self.assertRaises(TimeoutError):
                    a._exchange(self.ssh, request, 70.)
                if stage in ("pin", "spawn"):
                    proc.stdin.write.assert_not_called()
                if stage == "write":
                    proc.stdin.write.assert_called_once()
                if stage in ("read", "eof"):
                    proc.wait.assert_not_called()

    def test_pinned_exchange_requires_clean_eof_and_exit(self):
        class Pipe(io.BytesIO):
            def close(self):
                wire = json.loads(self.getvalue())
                reply = case.synthetic(case.ssh, wire, None)
                proc.stdout = io.BytesIO(a.delivery._encode(reply) + b"\n" + suffix)
                super().close()

        class Process:
            def wait(self, timeout):
                return self.returncode

        @contextmanager
        def fake(args, end):
            self.assertIn("-oStrictHostKeyChecking=yes", args)
            self.assertNotIn(self.ssh.token, str(args))
            self.assertIn("-ISB", args[-1])
            yield proc

        case = self
        with patch.object(a.transfer, "_session", side_effect=fake):
            for suffix, code in ((b"", 0), (b"x", 0), (b"", 1), (b"x"*4096, 0)):
                proc = Process()
                proc.stdin, proc.returncode = Pipe(), code
                if not suffix and not code:
                    self.assertEqual(self.observe()["free_disk"], 4096)
                else:
                    with self.assertRaises(ValueError):
                        self.observe()


class Bootstrap(unittest.TestCase):
    def setUp(self):
        self.signal = Mock(SIGALRM=14, SIG_DFL=0, ITIMER_REAL=0)
        self.signal.pthread_sigmask.return_value = set()
        self.signal.sigpending.return_value = set()
        self.signal.getsignal.return_value = 0
        self.signal.getitimer.return_value = (0, 0)
        self.utc = self.enterContext(patch.object(a.time, "time", return_value=105.))
        self.mono = self.enterContext(patch.object(a.time, "monotonic", return_value=50.))
        self.collect = self.enterContext(patch.object(a, "_collect", return_value={"ok": True}))
        self.stream = Mock()
        self.stream.read.return_value = b'{"issued":100,"expires":120}'

    def test_arm_before_read_and_charge_handshake_and_skew(self):
        def read(size):
            self.signal.setitimer.assert_called_once_with(0, 14.)
            return self.stream.read.return_value

        self.stream.read.side_effect = read
        self.assertEqual(a._bootstrap(self.stream, 120., 20., self.signal), {"ok": True})
        self.signal.setitimer.assert_called_once()

    def test_no_read_at_skew_boundary_or_with_blocked_alarm(self):
        self.utc.return_value = 119.
        with self.assertRaises(TimeoutError):
            a._bootstrap(self.stream, 120., 20., self.signal)
        self.utc.return_value = 105.
        self.signal.pthread_sigmask.return_value = {14}
        with self.assertRaises(ValueError):
            a._bootstrap(self.stream, 120., 20., self.signal)
        self.stream.read.assert_not_called()
        self.collect.assert_not_called()

    def test_stdin_cannot_extend_deadline(self):
        self.stream.read.return_value = b'{"issued":100,"expires":121}'
        with self.assertRaises(ValueError):
            a._bootstrap(self.stream, 120., 20., self.signal)
        self.collect.assert_not_called()

    def test_monotonic_expiry_during_read_and_utc_expiry_during_collection(self):
        def slow_read(size):
            self.mono.return_value = 53.
            return self.stream.read.return_value

        self.stream.read.side_effect = slow_read
        with self.assertRaises(TimeoutError):
            a._bootstrap(self.stream, 120., 3., self.signal)
        self.signal.setitimer.assert_called_once_with(0, 3.)
        self.collect.assert_not_called()
        self.stream.read.side_effect = None

        def slow_collect(request):
            self.utc.return_value = 119.
            return {"ok": True}

        self.collect.side_effect = slow_collect
        with self.assertRaises(TimeoutError):
            a._bootstrap(self.stream, 120., 3., self.signal)
        self.collect.assert_called_once()


class Cgroup(unittest.TestCase):
    def test_visible_ancestors_and_missing_counters(self):
        proc = Path(self.enterContext(TemporaryDirectory())).resolve()
        root = proc / "v2"
        leaf = root / "parent/child"
        leaf.mkdir(parents=True)
        (proc / "self").mkdir()
        (proc / "self/cgroup").write_text("0::/parent/child\n")
        (proc / "meminfo").write_text("MemAvailable: 100 kB\n")
        for path, cap in ((root, "max"), (leaf.parent, "8000"), (leaf, "9000")):
            (path / "memory.max").write_text(cap)
            (path / "memory.current").write_text("1000")
        self.assertEqual(a._ram(proc, root), 7000)
        (proc / "meminfo").write_text("MemAvailable: 1 kB\n")
        self.assertEqual(a._ram(proc, root), 1024)
        (leaf.parent / "memory.current").unlink()
        with self.assertRaises(OSError):
            a._ram(proc, root)

    def test_reject_unsafe_membership_before_physical_lookup(self):
        proc = Path(self.enterContext(TemporaryDirectory())).resolve()
        (proc / "self").mkdir()
        (proc / "meminfo").write_text("MemAvailable: 100 kB\n")
        root = proc / "v2"
        root.mkdir()
        for member in ("0::/../escape", "0::/parent/../child", "0::/parent/./child",
                       "0::/parent//child", "0::/parent/", "0:://host/share", "0::///child",
                       "0::parent/child", "1:memory:/child", "0::/parent\n0::/child",
                       r"0::/parent\..\escape", "0::/C:/child", "0::/parent/C:child",
                       "0::/parent/.. /child", "0::/child.", "0::/child\x00"):
            with self.subTest(member=member):
                (proc / "self/cgroup").write_text(member + "\n", encoding="ascii")
                with self.assertRaises(ValueError):
                    a._ram(proc, root)
        (proc / "self/cgroup").write_text("0::/missing\n")
        with self.assertRaises(FileNotFoundError):
            a._ram(proc, root)

"""Temporary offline journals, simulated installation and SSH pipes only."""
from contextlib import closing, nullcontext
from copy import copy, deepcopy
from dataclasses import asdict, replace
import io
import json
import os
from pathlib import Path
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from audit import pod_tenant_journal_ssh as remote
from audit.pod_deploy_tenant import launch_manifest
from audit.test_pod_tenant_journals import fixture
from audit.test_pod_tenant_transfer import _Peer
from manager.optimizer_contract import validate_profile
from manager.pod_transport import SSHTransport
from wdv3_server import tenant_series
from wdv3_server.contract import digest
from wdv3_server.manifest import Original


class JournalSSHTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        hosts = self.base / "known_hosts"
        hosts.write_bytes(b"[owned]:2222 ssh-ed25519 AAAA\n")
        self.ssh = SSHTransport("owned", "operator", 2222, 8189, self.base / "key",
                                hosts, "never-forward-this-token")
        self.root = self.base / "staging"
        self.plans = (fixture(1), fixture(2))
        prepared = remote.journals.prepare(self.root, self.plans)
        self.approval = dict(destination="/home/operator/slot", expected_node=self.ssh.node,
                             receiver_sha256="a"*64, standalone_sha256="b"*64,
                             models_sha256="c"*64, check_sha256="d"*64,
                             expected_manifest_sha256="e"*64, deadline=time.monotonic() + 120)
        self.spawn = self.enterContext(patch.object(subprocess, "Popen"))
        self.install = self.enterContext(patch.object(remote.installer, "install"))
        self.installed = remote.install(self.ssh, object(), **self.approval)
        self.configure(prepared)

    def configure(self, prepared):
        self.pin = prepared.manifest_sha256
        self.size = 88 * len(self.plans) + sum(
            item["bytes"] for item in json.loads(prepared.manifest)["files"].values())
        self.options = dict(**self.approval, expected_journals_sha256=self.pin,
                            expected_journal_ids=prepared.journal_ids, max_bytes=2 << 20)
        self.receipt = dict(schema="pod-tenant-journal-ssh-v1", slots=2, wire_bytes=self.size,
                            manifest_sha256=self.pin, directory="/home/operator/slot/state")
        self.ack = remote._READY + remote.delivery._encode(self.receipt) + b"\n"
        self.spawn.return_value = self.peer = _Peer(self.ack)

    def send(self, installed, **changes):
        return remote.send(self.ssh, installed, self.root, self.plans, **(self.options | changes))

    def sealed_install(self):
        approval = self.approval.copy()
        approval.pop("deadline")
        self.binding = remote.installer._binding(self.ssh, **approval)
        pins = {k: approval[k] for k in ("check_sha256", "standalone_sha256", "models_sha256")}
        report = dict(schema=remote.delivery.SCHEMA, **pins, manifest_sha256="e"*64)
        upload = dict(delivery=report, receiver_sha256=approval["receiver_sha256"])
        with patch.object(remote.transfer, "transfer", return_value=upload):
            self.delivered = remote.installer.deliver(self.ssh, "code", "models", "check",
                                                       max_bytes=20000, **self.approval)
        self.install_receipt = dict(schema="pod-tenant-install-v1", **pins, ok=True, python="3.11",
                                    cuda="12.6", runtime_checked=True, imports_checked=True)
        ack = json.dumps(self.install_receipt, sort_keys=True) + "\n"
        line = f"pod-tenant-install-v2 {digest(self.binding)} {'1'*64} {'f'*64}\n"
        peer = _Peer((ack + line).encode("ascii"))
        with patch.object(remote.installer.secrets, "token_hex", return_value="1"*64), \
                patch.object(remote.transfer, "_session", return_value=nullcontext(peer)) as session:
            handle = remote.install_v2(self.ssh, self.delivered, **self.approval)
            session.assert_called_once()
        self.assertEqual(peer.stdin.data, b"1")
        return handle

    def series(self):
        self.legacy = self.installed
        self.installed = self.sealed_install()
        root = self.approval["destination"] + "/root"
        profile = validate_profile(dict(schema_version=1, name="ready", detectors=[],
            tagger=dict(model="vit", labels_sha256="d"*64, weights_sha256="c"*64),
            full=dict(gen_threshold=.6, char_threshold=.7)))
        self.plans = tuple(replace(p, profiles_sha256=digest([profile]), vocabulary_sha256="d"*64)
                           for p in self.plans)
        self.root = self.base / "v2"
        self.configure(remote.journals.prepare(self.root, self.plans))
        until = int(time.time()) + 600
        slots, parts = [], []
        for i, ((plan, grants), jid) in enumerate(zip(remote.journals._slots(self.plans),
                                                      self.options["expected_journal_ids"]), 1):
            entry = Original(f"{i:032x}", digest(i), 10, "png", 1, 1)
            slots.append(dict(plan=asdict(plan), grants=grants, journal_id=jid,
                              entries=[asdict(entry)], token=digest(["secret", i]), until=until))
            parts.append(SimpleNamespace(plan=plan, ref=f"{i+50:032x}",
                         session=SimpleNamespace(journal_id=jid, deadline=until)))
        slots[0]["until"] = parts[0].session.deadline = until - 540
        path = root + "/sessions/" + "f"*32
        config = dict(directory=path, wd_models=root + "/models/wd", yolo_models=root + "/models/yolo",
                      device="cuda", profile=profile, workspace=dict(ram=100, vram=100),
                      max_bytes=1024, max_entries=2, deadline=until, slots=slots)
        env = SimpleNamespace(node=self.ssh.node, commitment=digest("env"))
        launch = launch_manifest(root, self.approval["standalone_sha256"], env, config, parts, 100, 4096)
        self.v2 = dict(config=config, launch=launch, slot_refs=tuple(p.ref for p in parts),
                       expected_directory=path,
                       expected_launch_sha256=digest(launch))
        self.receipt2 = self.receipt | dict(schema="pod-tenant-journal-ssh-v2", directory=path,
                                            launch=digest(launch))
        self.ack2 = remote._READY_V2 + remote.delivery._encode(self.receipt2) + b"\n"
        self.spawn.return_value = self.peer = _Peer(self.ack2)

    def send_v2(self, installed, **changes):
        return remote.send_v2(self.ssh, installed, self.root, self.plans,
                              **(self.options | self.v2 | changes))

    def test_v2_uses_exact_launch_directory_and_first_lease(self):
        self.series()
        confirmation = self.send_v2(self.installed)
        evidence, receipt = remote.sealed_journal(confirmation, self.binding)
        self.assertEqual(receipt, self.receipt2)
        self.assertEqual(remote.installer.sealed_installation(evidence, self.binding),
                         (self.install_receipt, "f"*64))
        receipt.clear()
        self.assertEqual(remote.sealed_journal(confirmation, self.binding), (evidence, self.receipt2))
        for fake in (copy(confirmation), deepcopy(confirmation), type(confirmation)(),
                     self.receipt2, self.installed, evidence):
            with self.assertRaises(ValueError):
                remote.sealed_journal(fake, self.binding)
        with self.assertRaises(ValueError):
            remote.sealed_journal(confirmation, ("/other", self.binding[1]))
        with patch.object(os, "getpid", return_value=-1), self.assertRaises(ValueError):
            remote.sealed_journal(confirmation, self.binding)
        command = shlex.split(self.spawn.call_args.args[0][-1])
        self.assertEqual(command[-2:], [self.receipt2["directory"], self.receipt2["launch"]])
        self.assertLessEqual(float(command[-3]), self.v2["config"]["slots"][0]["until"] + .01)
        for slot in self.v2["config"]["slots"]:
            self.assertNotIn(slot["token"], self.spawn.call_args.args[0][-1])
            self.assertNotIn(slot["token"].encode(), self.peer.stdin.data)
        with self.assertRaises(ValueError):
            self.send(self.installed)
        with self.assertRaises(ValueError):
            self.send_v2(self.installed)
        self.spawn.assert_called_once()

    def test_v2_install_and_send_cannot_be_reissued(self):
        self.series()
        for delivered in (self.delivered, replace(self.delivered), self.delivered.receipt):
            with self.assertRaises(ValueError):
                remote.install_v2(self.ssh, delivered, **self.approval)
        for fake in (self.legacy, copy(self.installed), deepcopy(self.installed),
                     replace(self.installed), self.install_receipt, self.delivered):
            with self.assertRaises(ValueError):
                self.send_v2(fake)
        with self.assertRaises(ValueError):
            remote.sealed_journal(self.installed, self.binding)
        self.spawn.assert_not_called()
        self.install.assert_called_once()

    def test_first_lease_expires_during_preparation_before_claim(self):
        self.series()
        until = self.v2["config"]["slots"][0]["until"]
        verify = remote.journals.verify
        with patch.object(time, "time", return_value=until - 30) as clock:
            def late(*args, **kwargs):
                result = verify(*args, **kwargs)
                clock.return_value = until
                return result
            with patch.object(remote.journals, "verify", side_effect=late), \
                    patch.object(remote.delivery, "_source") as source:
                with self.assertRaises(TimeoutError):
                    self.send_v2(self.installed)
                source.assert_not_called()
        self.spawn.assert_not_called()
        self.send_v2(self.installed)

    def test_expired_first_lease_after_ack_consumes_claim_without_confirmation(self):
        self.series()
        until = self.v2["config"]["slots"][0]["until"]
        wait = self.peer.wait
        with patch.object(time, "time", return_value=until - 30) as clock:
            def late(timeout):
                result = wait(timeout)
                clock.return_value = until
                return result
            self.peer.wait = late
            with self.assertRaises(TimeoutError):
                self.send_v2(self.installed)
        with self.assertRaises(ValueError):
            self.send_v2(self.installed)
        self.spawn.assert_called_once()

    def test_v2_rejects_unbound_targets_before_claim(self):
        self.series()
        config, launch = self.v2["config"], self.v2["launch"]
        other = config["directory"][:-32] + self.plans[0].session_id
        for change in (dict(expected_directory=other), dict(expected_launch_sha256="0"*64),
                       dict(slot_refs=self.v2["slot_refs"][::-1]), dict(slot_refs=("a"*32,)*2),
                       dict(config=config | dict(directory=other)), dict(max_bytes=self.size),
                       dict(expected_journal_ids=self.options["expected_journal_ids"][::-1])):
            with self.assertRaises(ValueError):
                self.send_v2(self.installed, **change)
        for field in ("root", "node", "installation", "bootstrap", "slots"):
            changed = launch | {field: digest("other")}
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.send_v2(self.installed, launch=changed, expected_launch_sha256=digest(changed))
        with self.assertRaises(ValueError):
            remote.send_v2(self.ssh, self.installed, self.root, self.plans[::-1],
                           **self.options, **self.v2)
        for path in (self.receipt["directory"], other + "/", other[:-32] + "A"*32,
                     other[:-32] + "../" + "a"*32, "/other/root/sessions/" + "a"*32):
            changed = config | dict(directory=path)
            repinned = launch | dict(bootstrap=digest(changed))
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.send_v2(self.installed, config=changed, expected_directory=path,
                             launch=repinned, expected_launch_sha256=digest(repinned))
        self.spawn.assert_not_called()
        self.assertEqual(remote.sealed_journal(self.send_v2(self.installed), self.binding)[1],
                         self.receipt2)

    def test_v2_no_downgrade_or_peer_selected_path(self):
        self.series()
        for answer, status in ((self.ack, 0), (self.ack2 + b"x", 0), (self.ack2, 1),
                               (self.ack2.replace(b"f"*32, b"a"*32), 0),
                               (self.ack2.replace(self.receipt2["launch"].encode(), b"0"*64), 0)):
            installed = self.sealed_install()
            self.spawn.return_value = peer = _Peer(answer, status)
            with self.assertRaises(RuntimeError):
                self.send_v2(installed)
            if answer == self.ack:
                self.assertEqual(peer.stdin.data, b"")
            with self.assertRaises(ValueError):
                self.send(installed)
            with self.assertRaises(ValueError):
                self.send_v2(installed)
            with self.assertRaises(ValueError):
                remote.sealed_journal(installed, self.binding)
        self.spawn.return_value = _Peer(self.ack)
        self.send(self.installed)
        with self.assertRaises(ValueError):
            self.send_v2(self.installed)

    def test_install_failure_gives_no_handle(self):
        self.install.side_effect = RuntimeError("installation unconfirmed")
        with self.assertRaises(RuntimeError):
            remote.install(self.ssh, object(), **self.approval)
        self.spawn.assert_not_called()

    def test_deadline_before_after_verify_and_between_files(self):
        verify, source = remote.journals.verify, remote.delivery._source
        with patch.object(time, "monotonic", return_value=100) as clock:
            def late(operation):
                def call(*args, **kwargs):
                    result = operation(*args, **kwargs)
                    clock.return_value = 110
                    return result
                return call

            with patch.object(remote.journals, "verify", side_effect=late(verify)) as check, \
                    patch.object(remote.delivery, "_source", side_effect=late(source)) as read:
                with self.assertRaises(TimeoutError):
                    self.send(self.installed, deadline=100)
                check.assert_not_called()
                with self.assertRaises(TimeoutError):
                    self.send(self.installed, deadline=110)
                check.assert_called_once()
                read.assert_not_called()
                clock.return_value = 100
                check.side_effect = verify
                with self.assertRaises(TimeoutError):
                    self.send(self.installed, deadline=110)
                read.assert_called_once()
        self.spawn.assert_not_called()

    def test_timeout_after_claim_forbids_retry(self):
        self.peer.stdout.read = Mock(side_effect=TimeoutError)
        with self.assertRaises(TimeoutError):
            self.send(self.installed)
        self.assertTrue(self.peer.killed.is_set())
        self.assertEqual(self.peer.stdin.data, b"")
        with self.assertRaises(ValueError):
            self.send(self.installed)
        self.spawn.assert_called_once()

    def test_exact_receipt_and_one_shot(self):
        self.install.assert_called_once()
        copy = replace(self.installed)
        self.assertEqual(self.send(self.installed), self.receipt)
        with self.assertRaises(ValueError):
            self.send(copy)
        self.spawn.assert_called_once()
        args, = self.spawn.call_args.args
        self.assertNotIn("-W", args)
        self.assertIn("-T", args)
        command = shlex.split(args[-1])
        self.assertEqual(command[:7], ["exec", "/usr/bin/env", "-i", "PATH=/usr/bin:/bin",
                                       "/usr/bin/python3.11", "-ISB", "-c"])
        self.assertNotIn("exec(", command[7])
        self.assertNotIn("sqlite3", command[7])
        wire = self.peer.stdin.data
        self.assertEqual(len(wire), self.size)
        for secret in (self.ssh.token, str(self.root), self.plans[0].session_id):
            self.assertNotIn(secret, args[-1])
            self.assertNotIn(secret.encode(), wire)

    def test_no_attach_or_pin_substitution(self):
        with self.assertRaises(ValueError):
            self.send(self.install.return_value)
        for change in (dict(expected_journals_sha256="0"*64), dict(max_bytes=1),
                       dict(expected_journal_ids=self.options["expected_journal_ids"][::-1]),
                       dict(expected_node="0"*64), dict(destination="/home/operator/other"),
                       dict(models_sha256="0"*64)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.send(self.installed, **change)
        self.ssh.known_hosts.write_bytes(b"[owned]:2222 ssh-ed25519 BBBB\n")
        with self.assertRaises(ValueError):
            self.send(self.installed)
        self.spawn.assert_not_called()

    def test_changed_after_verify_never_sent(self):
        verify = remote.journals.verify

        def changed(*args, **kwargs):
            result = verify(*args, **kwargs)
            (self.root / self.plans[0].sha256 / "jobs.sqlite").write_bytes(b"private")
            return result

        with patch.object(remote.journals, "verify", side_effect=changed), self.assertRaises(ValueError):
            self.send(self.installed)
        self.spawn.assert_not_called()

    def test_unknown_outcome_consumes_install(self):
        for answer, status in ((b"", 0), (self.ack[:-1], 0), (self.ack + b"x", 0),
                               (self.ack.replace(self.pin.encode(), b"0"*64), 0), (self.ack, 1)):
            with self.subTest(length=len(answer), status=status):
                installed = remote.install(self.ssh, object(), **self.approval)
                self.spawn.return_value = peer = _Peer(answer, status)
                with self.assertRaises(RuntimeError):
                    self.send(installed)
                if not answer:
                    self.assertEqual(peer.stdin.data, b"")
                with self.assertRaises(ValueError):
                    self.send(installed)

    def bootstrap(self):
        scope = {}
        exec(remote._BOOTSTRAP, scope)
        return scope

    def test_privileged_host_refused_before_claim(self):
        scope = self.bootstrap()
        system = scope["os"] = Mock()
        scope["sys"] = SimpleNamespace(platform="linux")
        status = scope["Path"] = Mock()
        for uid, gid, groups, cap in ((0, 1000, [], 0), (1000, 0, [], 0),
                                     (1000, 1000, [0], 0), (1000, 1000, [], 1)):
            system.getuid.return_value = system.geteuid.return_value = uid
            system.getgid.return_value = system.getegid.return_value = gid
            system.getgroups.return_value = groups
            status.return_value.read_text.return_value = (
                f"CapEff: {cap}\nCapPrm: 0\nCapAmb: 0\nCapInh: 0\n")
            with self.assertRaises(ValueError):
                scope["reserve"](self.base)
        system.scandir.assert_not_called()

    def slot(self, name):
        slot = self.base / name
        slot.mkdir(mode=0o700)
        for path in ("check", "root", "root/.install", "root/wdv3-venv"):
            (slot / path).mkdir(mode=0o700)
        for path in ("root/standalone", "root/models"):
            (slot / path).mkdir(mode=0o500)
        return slot

    @unittest.skipUnless(os.name == "posix", "POSIX permissions")
    def test_reserve_requires_installed_layout_and_private_modes(self):
        scope = self.bootstrap()
        scope["host"] = Mock()
        slot = self.slot("bad-layout")
        venv = slot / "root/wdv3-venv"
        venv.rmdir()
        with self.assertRaises(ValueError):
            scope["reserve"](slot)
        venv.mkdir()
        venv.chmod(0o755)
        with self.assertRaises(ValueError):
            scope["reserve"](slot)
        venv.chmod(0o700)
        (slot / "state").mkdir()
        with self.assertRaises((KeyError, ValueError)):
            scope["reserve"](slot)
        self.assertFalse((slot / ".journal-claim").exists())

    def simulate(self, slot, wire, *, before_publish=None, expire=False, target=()):
        scope = self.bootstrap()
        # Isolate host credentials, alarm, umask and descriptors. Exercise
        # reserve, receive, publish and the receipt encoder on the real tree.
        scope["host"] = Mock()
        alarm = scope["signal"] = Mock()
        alarm.pthread_sigmask.return_value = set()
        alarm.sigpending.return_value = set()
        alarm.getitimer.return_value = (0, 0)
        alarm.getsignal.return_value = alarm.SIG_DFL
        system = scope["os"] = Mock(wraps=os)
        system.umask = Mock()
        for name in ("O_RDWR", "O_CREAT", "O_EXCL", "O_NOFOLLOW"):
            setattr(system, name, getattr(os, name))
        self.output = io.BytesIO()
        system.write = lambda fd, data: self.output.write(data)
        state = Path(target[0]) if target else slot / "state"

        class Input(io.BytesIO):
            def read(stream, n=-1):
                self.assertTrue(0 < n <= 65536)
                self.assertFalse(state.exists())
                return super().read(n)

        scope["sys"] = SimpleNamespace(stdin=SimpleNamespace(buffer=Input(wire)))
        if expire:
            scope["time"] = Mock(wraps=time)
            scope["time"].monotonic.side_effect = (0, 1, 61)
        if before_publish:
            publish = scope["publish"]

            def race(pending, target):
                before_publish(target)
                publish(pending, target)

            scope["publish"] = race
        scope["run"](str(slot), self.pin, "2", str(self.size), "60", str(time.time() + 60), *target)

    @unittest.skipUnless(sys.platform == "linux", "Linux renameat2")
    def test_v2_private_atomic_publication_and_no_replace(self):
        self.series()
        self.send_v2(self.installed)
        for race in (False, True):
            slot = self.slot(f"v2-{race}")
            state = slot / "root/sessions" / ("f"*32)
            target = (str(state), self.receipt2["launch"])
            if race:
                with self.assertRaises(FileExistsError):
                    self.simulate(slot, self.peer.stdin.data, target=target,
                                  before_publish=lambda path: path.mkdir())
                self.assertEqual(list(state.iterdir()), [])
                self.assertEqual(self.output.getvalue(), remote._READY_V2)
            else:
                self.simulate(slot, self.peer.stdin.data, target=target)
                expected = self.receipt2 | dict(directory=str(state))
                self.assertEqual(self.output.getvalue(),
                                 remote._READY_V2 + remote.delivery._encode(expected) + b"\n")
                remote.journals.verify(state, self.plans, expected_manifest_sha256=self.pin)
            self.assertEqual(state.parent.stat().st_mode & 0o7777, 0o700)
            self.assertFalse((slot / "state").exists())
            with self.assertRaises((ValueError, KeyError)):
                self.simulate(slot, self.peer.stdin.data)

    @unittest.skipUnless(os.name == "posix", "POSIX permissions and O_NOFOLLOW")
    def test_v2_receiver_checks_target_before_claim(self):
        slot = self.slot("unbound")
        path = str(slot / "root/sessions" / ("a"*32))
        for target in ((path + "/..", self.pin), (str(slot / "state"), self.pin),
                       (path, self.pin[:-1]), (path,)):
            with self.assertRaises(ValueError):
                self.simulate(slot, b"", target=target)
            self.assertEqual(self.output.getvalue(), b"")
            self.assertFalse((slot / ".journal-claim").exists())
            self.assertFalse((slot / "root/sessions").exists())

    @unittest.skipUnless(os.name == "posix", "POSIX permissions and O_NOFOLLOW")
    def test_v2_refuses_existing_sessions_bad_wire_and_expiry(self):
        self.series()
        self.send_v2(self.installed)
        wire = self.peer.stdin.data
        for i, data in enumerate((wire, wire + b"x", wire[:-1] + bytes([wire[-1] ^ 1]), wire)):
            slot = self.slot(f"bad-v2-{i}")
            sessions = slot / "root/sessions"
            state = sessions / ("f"*32)
            if not i:
                sessions.mkdir(mode=0o700)
            with self.assertRaises(TimeoutError if i == 3 else (KeyError, ValueError)):
                self.simulate(slot, data, target=(str(state), self.receipt2["launch"]), expire=i == 3)
            self.assertEqual(self.output.getvalue(), remote._READY_V2 if i else b"")
            self.assertFalse(state.exists())
            self.assertEqual((slot / ".journal-claim").exists(), bool(i))

    def large_database(self):
        # Allocate pages then free them, retaining a valid empty jobs table.
        path = self.root / self.plans[0].sha256 / "jobs.sqlite"
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA auto_vacuum=NONE")
            db.execute("PRAGMA page_size=65536")
            db.execute("VACUUM")
            pages = db.execute("PRAGMA page_count").fetchone()[0]
            for i in range(pages, 16):
                db.execute(f"CREATE TABLE spare{i}(n)")
            for i in range(pages, 16):
                db.execute(f"DROP TABLE spare{i}")
            db.commit()
        self.assertEqual(path.stat().st_size, 1 << 20)
        self.configure(remote.journals._inspect(self.root, remote.journals._slots(self.plans)))

    def test_one_mib_sender_uses_bounded_writes(self):
        self.large_database()
        self.assertEqual(self.send(self.installed), self.receipt)
        self.assertEqual(len(self.peer.stdin.data), self.size)

    @unittest.skipUnless(sys.platform == "linux", "Linux renameat2")
    def test_run_publishes_pristine_series_once(self):
        self.large_database()
        self.send(self.installed)
        slot = self.slot("good")
        self.simulate(slot, self.peer.stdin.data)
        state = slot / "state"
        expected = self.receipt | dict(directory=str(state))
        self.assertEqual(self.output.getvalue(), remote._READY + remote.delivery._encode(expected) + b"\n")
        self.assertTrue((slot / ".journal-claim").is_dir())
        self.assertFalse((slot / ".journal-claim/pending").exists())
        result = remote.journals.verify(state, self.plans, expected_manifest_sha256=self.pin)
        self.assertEqual(result.journal_ids, self.options["expected_journal_ids"])
        for (plan, grants), jid in zip(remote.journals._slots(self.plans), result.journal_ids):
            pins = tenant_series._pristine(state, state / plan.sha256 / "jobs.sqlite",
                                           dict(grants=grants, journal_id=jid))
            self.assertEqual(len(pins), 2)
        with self.assertRaises((ValueError, KeyError)):
            self.simulate(slot, self.peer.stdin.data)

    @unittest.skipUnless(sys.platform == "linux", "Linux renameat2")
    def test_racing_empty_directory_is_not_replaced(self):
        self.send(self.installed)
        slot = self.slot("race")
        with self.assertRaises(FileExistsError):
            self.simulate(slot, self.peer.stdin.data, before_publish=lambda path: path.mkdir())
        self.assertEqual(list((slot / "state").iterdir()), [])
        self.assertTrue((slot / ".journal-claim/pending").is_dir())
        self.assertEqual(self.output.getvalue(), remote._READY)

    @unittest.skipUnless(os.name == "posix", "POSIX permissions and O_NOFOLLOW")
    def test_deadline_after_receive_blocks_publication(self):
        self.send(self.installed)
        slot = self.slot("late")
        with self.assertRaises(TimeoutError):
            self.simulate(slot, self.peer.stdin.data, expire=True)
        self.assertFalse((slot / "state").exists())
        self.assertTrue((slot / ".journal-claim/pending").is_dir())
        self.assertEqual(self.output.getvalue(), remote._READY)

    @unittest.skipUnless(os.name == "posix", "POSIX permissions and O_NOFOLLOW")
    def test_bad_stream_never_publishes_but_keeps_claim(self):
        self.send(self.installed)
        wire = self.peer.stdin.data
        for i, bad in enumerate((wire[:-1], wire + b"x", wire[:-1] + bytes([wire[-1] ^ 1]),
                                 wire[:80] + (1048577).to_bytes(4, "big") + wire[84:])):
            slot = self.slot(str(i))
            with self.assertRaises(ValueError):
                self.simulate(slot, bad)
            self.assertEqual(self.output.getvalue(), remote._READY)
            self.assertFalse((slot / "state").exists())
            self.assertTrue((slot / ".journal-claim").is_dir())
            with self.assertRaises((ValueError, KeyError)):
                self.simulate(slot, wire)

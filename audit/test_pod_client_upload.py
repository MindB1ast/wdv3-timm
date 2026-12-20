"""Offline binary upload boundary: real client/journal and stdio transport."""

import hashlib
import io
import time
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from Scripts.low_ram_monitor import LowRamMonitor
from manager.pod_client import Denied, Plan, PodClient, Session, provision
from manager.pod_transport import CHUNK, INPUT_BYTES, SSHTransport
from manager.pod_upload import upload
from wdv3_server import contract
from wdv3_server.manifest import LIMITS, Original


class Upload(unittest.TestCase):
    def setUp(self):
        LowRamMonitor().preflight()
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.data = b"synthetic" * 16000
        self.path = self.root / "private-name.jpg"
        self.path.write_bytes(self.data)
        self.entry = Original("a"*32, hashlib.sha256(self.data).hexdigest(),
                              len(self.data), "jpg", 100, 100)
        self.plan = contract.Plan(contract.PROTOCOL, "b"*32, 1, "tag", "ordinary", None,
                                  (self.entry.commitment,), (1,), "c"*64, LIMITS, "d"*64, "e"*64)
        hosts = self.root / "hosts"
        hosts.write_text("test.invalid ssh-ed25519 AAAA")
        self.ssh = SSHTransport("test.invalid", "user", 22, 8000, self.root / "key", hosts, "fixture")
        self.session = Session(contract.PROTOCOL, self.ssh.node, self.plan.session_id, 1, "f"*32,
                               "tag", 20, 10, int(time.time()) + 300)
        self.ledger = self.root / "ledger"
        self.ref, = provision(self.ledger, self.session, [Plan(self.plan.sha256, 10)])
        self.guard = Mock()
        self.guard.active.return_value = True
        self.client = PodClient(self.ledger, self.session, self.guard, self.ssh)
        self.popen = self.enterContext(patch("manager.pod_transport.subprocess.Popen"))
        self.proc = self.popen.return_value.__enter__.return_value
        self.proc.stdin = io.BytesIO()
        self.proc.stdout = io.BytesIO(b"HTTP/1.1 204 No Content\r\n\r\n")
        self.health = self.enterContext(patch.object(SSHTransport, "request", return_value=dict(
            **self.session.identity(), protocol=contract.PROTOCOL, ready=True)))

    def send(self):
        upload(self.client, self.ref, self.plan, self.entry, self.path)

    def test_partial_tag_and_lost_put_and_post_ack(self):
        from audit.test_pod_client import Fake
        second = replace(self.entry, ref="2"*32)
        plan = replace(self.plan, inputs=(self.entry.commitment, second.commitment), ends=(2,))
        path = self.root / "two"
        ref, = provision(path, self.session, [Plan(plan.sha256, 10)])
        wire = Fake()
        wire.node = self.session.node
        wire.health.update(self.session.identity())
        wire.put = Mock(side_effect=[None, OSError("ACK lost"), None])
        client = PodClient(path, self.session, wire, wire)
        def pending():
            self.assertEqual(client.call(ref, "submit")["state"], "awaiting_inputs")
            self.assertNotIn(("POST", "/v1/jobs"), wire.calls)
        pending()
        upload(client, ref, plan, self.entry, self.path)
        pending()
        with self.assertRaises(Denied):
            upload(client, ref, plan, second, self.path)
        pending()
        upload(client, ref, plan, second, self.path)
        wire.lost_ack = True
        self.assertEqual(client.call(ref, "submit")["link"], "offline")
        with self.assertRaises(Denied):
            upload(client, ref, plan, second, self.path)
        self.assertEqual(client.call(ref, "submit")["state"], "running")
        self.assertEqual(len(wire.started), 1)

    def test_submit_racing_put_and_conflict_after_ack(self):
        import sqlite3
        from audit.test_pod_client import Fake
        from manager.pod_transport import Conflict

        wire = Fake()
        wire.node = self.session.node
        wire.health.update(self.session.identity())
        client = PodClient(self.ledger, self.session, wire, wire)

        def put(*args):
            with self.assertRaises(sqlite3.OperationalError):
                client.call(self.ref, "submit")
            self.assertNotIn(("POST", "/v1/jobs"), wire.calls)

        wire.put = put
        upload(client, self.ref, self.plan, self.entry, self.path)
        with patch.object(wire, "request", side_effect=[wire.health, Conflict]) as send:
            for _ in range(2):
                self.assertEqual(client.call(self.ref, "submit")["link"], "blocked")
            self.assertEqual(send.call_count, 2)
        with self.assertRaises(Denied):
            upload(client, self.ref, self.plan, self.entry, self.path)

    def test_wire_and_bounded_reads(self):
        class Reader(io.BytesIO):
            def fileno(inner):
                return handle.fileno()

            def read(inner, size=-1):
                self.assertTrue(0 < size <= CHUNK)
                return super().read(size)

        with self.path.open("rb") as handle, patch.object(Path, "open", autospec=True,
                side_effect=lambda path, *a, **kw: Reader(self.data) if path == self.path
                else io.StringIO("test.invalid ssh-ed25519 AAAA")):
            self.send()
        head, body = self.proc.stdin.getvalue().split(b"\r\n\r\n")
        self.assertIn(f"PUT /v1/inputs/{self.entry.ref} HTTP/1.1".encode(), head)
        self.assertIn(f"X-Plan-SHA256: {self.plan.sha256}".encode(), head)
        self.assertIn(f"Content-Length: {len(self.data)}".encode(), head)
        self.assertIn(b"Authorization: Bearer fixture", head)
        self.assertNotIn(self.path.name.encode(), head)
        self.assertEqual(body, self.data)

    def test_reject_before_network(self):
        for plan, entry in ((replace(self.plan, profiles_sha256="1"*64), self.entry),
                            (self.plan, replace(self.entry, ref="2"*32)),
                            (self.plan, replace(self.entry, cdn_md5="3"*32))):
            with self.assertRaises(Denied):
                upload(self.client, self.ref, plan, entry, self.path)
        for data in (self.data[:-1], self.data + b"0", b"!" + self.data[1:]):
            self.path.write_bytes(data)
            with self.assertRaises(Denied):
                self.send()
        self.path.unlink()
        with self.assertRaises(Denied) as error:
            self.send()
        self.assertNotIn(self.path.name, str(error.exception))
        with self.assertRaises(ValueError):
            self.ssh.put(self.entry.ref, self.plan.sha256, INPUT_BYTES+1, (), time.monotonic()+1)
        self.health.assert_not_called()
        self.popen.assert_not_called()

    def test_change_after_hash(self):
        def mutate(*args):
            self.path.write_bytes(b"!" + self.data[1:])
            return self.health.return_value
        self.health.side_effect = mutate
        with self.assertRaises(Denied):
            self.send()
        self.assertEqual(self.proc.stdin.getvalue().split(b"\r\n\r\n")[1], b"")

    def test_lease_or_deadline(self):
        self.guard.active.return_value = False
        with self.assertRaises(Denied):
            self.send()
        self.guard.active.return_value = True
        with patch("manager.pod_upload.time.time", return_value=self.session.deadline):
            with self.assertRaises(Denied):
                self.send()
        self.popen.assert_not_called()

    def test_redirect(self):
        self.proc.stdout = io.BytesIO(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /other\r\n\r\n")
        with self.assertRaises(Denied):
            self.send()
        self.popen.assert_called_once()


if __name__ == "__main__":
    unittest.main()

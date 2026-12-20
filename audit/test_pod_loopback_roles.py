"""Manager role checks with a real loopback transport and no sockets."""
from contextlib import closing, nullcontext
from hashlib import sha256
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

from manager.pod_api import Approval
from manager.pod_archive_wire import confirm
from manager.pod_client import Denied, Plan, PodClient, Session, provision
from manager.pod_loopback import LoopbackTransport
from manager.pod_preparation import LiveSearchEnvironment
from manager.pod_preview_client import PreviewPermit, receive
from manager.pod_upload import upload
from wdv3_server import contract
from wdv3_server.manifest import LIMITS, Original


class LoopbackRoles(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.wire = LoopbackTransport(port=8181, token="fixture", node="a" * 64, verify=Mock())
        self.exchange = self.enterContext(patch.object(LoopbackTransport, "response",
                                                       side_effect=AssertionError("unexpected I/O")))
        self.lease = Mock()
        self.lease.active.return_value = True
        self.approve = self.enterContext(patch.object(Approval, "check"))

    def client(self, role):
        session = Session(contract.PROTOCOL, self.wire.node, "b" * 32, 1, "c" * 32,
                          role, 20, 5, int(time.time()) + 300)
        return PodClient(self.root / role, session, self.lease, self.wire,
                         approval=Approval(None, None, (), {}))

    def test_denied_before_permission_health_or_job_exchange(self):
        for role in ("prepare", "search", "evaluate"):
            with self.subTest(role=role):
                client = self.client(role)
                ref = "1" * 32
                with self.assertRaises(Denied), client.permission(ref, ""):
                    self.fail("unexpected permission")
                with self.assertRaises(Denied):
                    client.ready()
                for action in ("submit", "status", "cancel", "result"):
                    with self.assertRaises(Denied):
                        client.call(ref, action)
        self.approve.assert_not_called()
        self.exchange.assert_not_called()

    def test_evaluate_stays_denied_after_replacing_loopback(self):
        client = self.client("evaluate")
        synthetic = Mock(node=self.wire.node)
        client.transport = synthetic
        with self.assertRaises(Denied):
            client.ready()
        with self.assertRaises(Denied):
            client._sync(None, {"remote": "d" * 32}, "cancel", checked=True)
        synthetic.request.assert_not_called()
        self.exchange.assert_not_called()

    def test_swap_during_lease_check_and_after_health(self):
        client = self.client("search")
        synthetic = Mock(node=self.wire.node)
        synthetic.request.return_value = dict(**client.session.identity(),
                                              protocol=contract.PROTOCOL, ready=True)
        client.transport = synthetic
        self.assertTrue(client.ready())

        def swap(session):
            client.transport = self.wire
            return True

        self.lease.active.side_effect = swap
        with self.assertRaises(Denied):
            client.ready()
        client.transport = synthetic
        with self.assertRaises(Denied):
            client._sync(None, {"remote": "d" * 32}, "cancel", checked=True)
        self.exchange.assert_not_called()

    def test_archive_and_standalone_environment(self):
        client = self.client("search")
        with self.assertRaises(Denied):
            LiveSearchEnvironment(client.session, self.wire).observe(self.wire.node)
        with self.assertRaises(Denied):
            confirm(client, "d" * 32, {"archive": "e" * 64}, lambda: None)
        self.exchange.assert_not_called()

    def test_preview_before_live_probe(self):
        client = self.client("search")
        plan = Plan("d" * 64, 5, "owner", "e" * 32)
        path = self.root / "search"
        ref, = provision(path, client.session, [plan])
        token, job = "f" * 64, "1" * 32
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("UPDATE jobs SET sent=1, remote=?, state='completed'", (job,))
        permit = PreviewPermit(client.session, ref, plan.grant, plan.run, job, plan.plan_sha256,
                               sha256(token.encode()).hexdigest(), 100, time.monotonic() + 30)
        with self.assertRaises(Denied):
            receive(client, permit, token=token)
        self.approve.assert_not_called()
        self.exchange.assert_not_called()

    def test_prepare_upload_denied_and_ordinary_tag_allowed(self):
        source = self.root / "original.jpg"
        source.write_bytes(b"fixture")
        entry = Original("1" * 32, sha256(b"fixture").hexdigest(), 7, "jpg", 100, 100)
        for role in ("prepare", "tag"):
            client = self.client(role)
            session = client.session
            plan = contract.Plan(session.protocol, session.session_id, 1, role, contract.PARTITIONS[role],
                                 None, (entry.commitment,), (1,), "d" * 64, LIMITS, "e" * 64, "f" * 64)
            ref, = provision(self.root / role, session, [Plan(plan.sha256, 5)])
            if role == "prepare":
                self.approve.return_value = nullcontext(("", plan, (entry,)))
                with self.assertRaises(Denied):
                    upload(client, ref, plan, entry, source)
                self.approve.assert_not_called()
                self.exchange.assert_not_called()
            else:
                health = dict(**session.identity(), protocol=session.protocol, ready=True)
                with patch.object(LoopbackTransport, "_exchange", side_effect=[health, None]) as wire:
                    upload(client, ref, plan, entry, source)
                self.assertEqual([c.args[:2] for c in wire.call_args_list],
                                 [("GET", "/v1/health"), ("PUT", "/v1/inputs/" + entry.ref)])

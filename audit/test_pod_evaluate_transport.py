"""A provisioned evaluation ledger is not permission to contact a worker."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock

from manager.pod_client import Denied, Plan, PodClient, Session, provision


class EvaluateTransport(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "synthetic.sqlite"
        self.session = Session("pod-compute-v1", "a" * 64, "b" * 32, 1, "c" * 32,
                               "evaluate", 20, 5, int(time.time()) + 300)
        self.plan = Plan("d" * 64, 1)
        self.ref, = provision(self.path, self.session, [self.plan])
        self.lease = Mock()
        self.lease.active.return_value = True
        self.wire = Mock(node=self.session.node)
        self.wire.request.side_effect = AssertionError("unexpected worker request")
        self.client = PodClient(self.path, self.session, self.lease, self.wire)

    def job(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT * FROM jobs").fetchone()

    def test_denied_before_health_permission_or_sent(self):
        before = self.job()
        with self.assertRaises(Denied), self.client.permission(self.ref, ""):
            self.fail("evaluation permission granted")
        with self.assertRaises(Denied):
            self.client.ready()
        for action in ("submit", "status", "cancel", "result"):
            with self.subTest(action=action), self.assertRaises(Denied):
                self.client.call(self.ref, action)
        self.assertEqual(self.job(), before)
        self.lease.active.assert_not_called()
        self.wire.request.assert_not_called()

    def test_attaching_transport_after_offline_check_cannot_resume_or_fetch(self):
        self.client.transport = None
        self.client.check_owner(self.ref, "", "", self.plan.plan_sha256)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE jobs SET sent=1, remote=?, state='running'", ("e" * 32,))
        self.assertEqual(self.client.call(self.ref, "status")["link"], "paused")
        self.client.transport = self.wire
        with self.assertRaises(Denied):
            _ = self.client.transport
        for action in ("status", "cancel", "submit"):
            with self.subTest(action=action), self.assertRaises(Denied):
                self.client.call(self.ref, action)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE jobs SET state='completed', completed=1, total=1")
        with self.assertRaises(Denied):
            self.client.call(self.ref, "result")
        self.lease.active.assert_not_called()
        self.wire.request.assert_not_called()

    def test_cached_result_only_offline(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE jobs SET sent=1, remote=?, state='completed', result=?",
                       ("e" * 32, b'{"synthetic":true}'))
        with self.assertRaises(Denied):
            self.client.call(self.ref, "result")
        self.client.transport = None
        view = self.client.call(self.ref, "result")
        self.assertEqual(view["link"], "cached")
        self.assertEqual(view["result"], {"synthetic": True})

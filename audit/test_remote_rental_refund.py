import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from manager.locking import locked

from .remote_rental import Blocked, GPU, Rental, StaleObservation, digest
from .test_remote_rental import Fake, P


class FailedHost(Fake):
    def __call__(self, path, body=None, key=None):
        if path == "/api/v1/instances/next":
            return self.nodes[1].copy()
        result = super().__call__(path, body, key)
        if path == "/api/v1/balance":
            result["burn_kop_h"] = 0
        if path == "/api/v1/instances":
            if len(self.nodes) == 1:
                self.nodes[0].update(status="creating", cost_so_far_kop=68)
            else:
                self.nodes[1]["id"] = "next"
            return self.nodes[-1].copy()
        return result


class Refund(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.fake = FailedHost()
        self.gpu = GPU(self.fake, prefix_matches=lambda value: value == "fixture")
        self.r = Rental(self.gpu, Path(tmp.name) / "test.sqlite", lambda: 100)
        self.watch("old")
        self.original = self.r.terms("create", P)
        self.apply(self.original)
        with self.r.locked() as s:
            s.update(pending="stop", reason="tariff")
        self.node = self.fake.nodes[0]
        self.node["desired_state"] = "stopped"
        self.r.reconcile()
        self.node.update(status="failed", desired_state="destroyed", started_at=None,
                         failure=dict(code="host_offline", retry_elsewhere=True), cost_so_far_kop=0)
        self.assertTrue(self.r.reconcile()["billing_unverified"])

    def watch(self, nonce):
        self.enterContext(locked(self.r.path.with_suffix("." + nonce + ".lock")))
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            self.r._watch_cycle(nonce)

    def apply(self, terms):
        return self.r.apply(terms, "create " + digest(terms))

    def refund(self):
        return self.r.reconcile_refund("n", 1)

    def history(self):
        with closing(sqlite3.connect(self.r.path)) as db:
            return [json.loads(row[0]) for row in db.execute("SELECT state FROM journal ORDER BY rowid")]

    def test_creating_through_stop_and_host_failure(self):
        phases = [(s.get("observed"), s.get("desired"), s.get("pending"))
                  for s in self.history() if s.get("generation") == 1]
        self.assertEqual(list(dict.fromkeys(phases)), [
            (None, None, "create"),
            ("creating", "running", "create"),
            ("creating", "running", "stop"),
            ("creating", "stopped", "stop"),
            ("failed", "destroyed", "stop"),
        ])
        self.assertEqual(self.refund()["status"], "failed")

    def test_only_new_supervised_create_after_explicit_refund(self):
        with self.assertRaises(Blocked):
            self.r.terms("create", P)
        before = self.history()
        closed = self.refund()
        self.assertEqual(self.history(), before + [closed])
        self.assertEqual(closed["status"], "failed")
        self.assertIsNone(closed["pending"])
        self.assertEqual(closed["reason"], "tariff")
        self.assertEqual(closed["cost_kop"], 68)
        self.assertEqual(closed["refund"]["peak_kop"], 68)
        self.assertEqual(closed["refund"]["cost_so_far_kop"], 0)
        self.assertNotIn("watch", closed)
        self.assertEqual(self.r.tick(), closed)
        self.assertEqual(self.r.finish("cancel"), closed)
        for action in ("start", "destroy"):
            with self.assertRaises(Blocked):
                self.r.terms(action)
        with self.assertRaises(Blocked):
            self.refund()
        with self.assertRaises(Blocked):
            self.apply(self.original)
        terms = self.r.terms("create", P)
        with self.assertRaises(Blocked):
            self.apply(terms)
        self.watch("new")
        with self.assertRaises(Blocked):
            self.r.apply(terms, "create " + digest(self.original))
        with patch.object(self.gpu, "_active", return_value=[self.node]), self.assertRaises(Blocked):
            self.apply(terms)
        self.assertEqual(self.fake.calls, ["create"])
        fresh = self.apply(terms)
        self.assertEqual((fresh["id"], fresh["generation"]), ("next", 2))
        self.assertNotEqual(fresh["session"], closed["session"])
        self.assertIn(closed, self.history())

    def test_ambiguous_evidence_preserves_pending_stop(self):
        before = self.history()
        for change in (dict(status="destroyed"), dict(desired_state="running"),
                       dict(replaces="x"), dict(replaced_by="x"), dict(started_at="now"),
                       dict(cost_so_far_kop=False), dict(cost_so_far_kop=1), dict(currency="USD"),
                       dict(name="foreign"), dict(id="foreign"), dict(failure=None),
                       dict(failure=dict(code="other", retry_elsewhere=True)),
                       dict(failure=dict(code="host_offline", retry_elsewhere=1))):
            with self.subTest(change=change), patch.dict(self.node, change), self.assertRaises(Blocked):
                self.refund()
        with patch.dict(self.node), self.assertRaises(Blocked):
            del self.node["started_at"]
            self.refund()
        for method, result in (("account", "other"), ("_active", None), ("_active", [{}]),
                               ("balance", {}), ("balance", dict(currency="RUB", burn_kop_h=1)),
                               ("balance", dict(currency="RUB", burn_kop_h=False)),
                               ("balance", dict(currency="USD", burn_kop_h=0))):
            with patch.object(self.gpu, method, return_value=result), self.assertRaises(Blocked):
                self.refund()
        for args in (("other", 1), ("n", 2), ("n", True)):
            with self.assertRaises(Blocked):
                self.r.reconcile_refund(*args)
        with locked(self.r.path.with_suffix(".watch")), self.assertRaises(Blocked):
            self.refund()
        self.assertEqual(self.history(), before)
        self.assertEqual(self.fake.calls, ["create"])

    def test_prior_running_masked_by_pending_stop_blocks_refund(self):
        with patch.dict(self.node, status="running", desired_state="running", cost_so_far_kop=68):
            state = self.r.reconcile()
        self.assertEqual((state["status"], state["pending"], state["observed"]),
                         ("unknown", "stop", "running"))
        self.assertEqual(self.r.reconcile()["observed"], "failed")
        before = self.history()
        with self.assertRaisesRegex(Blocked, "Conflicting provider history"):
            self.refund()
        self.assertEqual(self.history(), before)

    def test_prior_claim_even_if_removed(self):
        with self.r.locked() as s:
            s["claimed"] = s["session"]
        with self.r.locked() as s:
            del s["claimed"]
        with self.assertRaises(Blocked):
            self.refund()

    def test_concurrent_write_and_restore_invalidates_observation(self):
        def active():
            with self.r.locked() as s:
                s["reason"] = "cancel"
            with self.r.locked() as s:
                s["reason"] = "tariff"
            return []

        with patch.object(self.gpu, "_active", active), self.assertRaises(StaleObservation):
            self.refund()
        self.assertEqual(self.history()[-1]["pending"], "stop")

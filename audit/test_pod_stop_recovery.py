"""3.2: lose the Stop response after a tag receipt has been committed."""
import json
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import pod_session as pod
from . import test_pod_rental_matrix as matrix
from .remote_rental import Rental


class LostAck(matrix.BillingProvider):
    stale = False

    def __call__(self, path, body=None, key=None):
        response = super().__call__(path, body, key)
        if path == "/mcp" and body["method"] == "tools/call" and self.calls[-1] == "stop":
            # The mutation and final charge have already happened.
            raise TimeoutError("lost Stop ACK")
        if self.stale and path == "/api/v1/instances/n" and response["status"] == "stopped":
            return dict(response, status="running", cost_so_far_kop=7)
        return response


class StopRecovery(unittest.TestCase):
    def setUp(self):
        # Compose the existing tag fixture without inheriting its test matrix.
        case = self.case = matrix.PythonStandalone()
        case.addCleanup = self.addCleanup
        with patch.object(matrix, "BillingProvider", LostAck):
            case.setUp()
        case.create()
        self.path = case.root / ("pod-" + case.series.campaign)

    def lost_ack(self):
        case = self.case
        # Only advance the reconciliation loop after its first failed read.
        clock = SimpleNamespace(time=time.time, monotonic=time.monotonic)

        def expire(delay):
            clock.monotonic = lambda: time.monotonic() + matrix.QUOTE.stop_s + 1

        clock.sleep = expire
        with patch("audit.remote_cohort_session.time", clock), self.assertRaisesRegex(pod.Blocked, "Stop unknown"):
            case.execute()
        self.summary = self.path / ("summary-" + case.approval)
        report = json.loads(self.summary.read_bytes())
        claim = json.loads((self.path / "claim-0").read_bytes())
        receipt = json.loads((self.path / "receipt-0").read_bytes())
        self.assertEqual(receipt, dict(claim=pod.digest(claim), imported=pod.digest("receipt")))
        self.assertEqual(report["confirmed"], [pod.digest(receipt)])
        self.assertEqual(report["guard_error"], "Blocked")
        self.assertNotIn("original_error", report)
        self.assertFalse(report["success"])
        self.assertEqual(case.fake.nodes[0]["status"], "stopped")
        lease = pod.GuardLease(case.root / "pod-lease.json")
        self.assertTrue(lease.revoked(case.part.session))
        self.assertFalse(lease.active(case.part.session))
        return report

    def check_once(self):
        self.assertEqual(self.case.fake.calls, ["create", "stop"])
        self.assertEqual(self.case.events, ["deliver", "submit", "status", "result", "export"])

    def check_cost(self, facts):
        self.assertEqual((facts["initial_cost"], facts["cost_kop"]), (0, 13))
        self.assertEqual(facts["cost_kop"], self.case.fake.nodes[0]["cost_so_far_kop"])
        self.assertEqual((facts["disk_kop_h"], facts["disk_kop_day"]), (10, 240))

    def test_ack_lost_but_reconciled_within_reserve(self):
        report = self.lost_ack()
        self.assertTrue(report["stopped"] and report["billing_verified"])
        self.assertNotIn("stop_error", report)
        self.check_cost(report)
        self.assertTrue(pod.next_position(self.path, report["confirmed"]))
        with self.assertRaisesRegex(pod.Blocked, "stale prefix"):
            pod.next_position(self.path, ())
        self.check_once()

    def test_stale_stop_then_late_billing_after_reopen(self):
        case = self.case
        case.fake.stale = True
        report = self.lost_ack()
        self.assertEqual(report["stop_error"], "TimeoutError")
        self.assertEqual((report["observed"], report["desired"]), ("running", "stopped"))
        self.assertFalse(report["stopped"])
        self.assertFalse(report["billing_verified"])
        saved = {p: p.read_bytes() for p in (self.summary, self.path / "claim-0", self.path / "receipt-0")}
        rental = Rental(matrix.provider(case.fake), case.r.path, lambda: case.now)
        binding = Rental._binding(case.initial)
        with rental.locked() as state:
            self.assertEqual((state["status"], state["pending"], state["stop_tries"]), ("unknown", "stop", 1))
            self.assertEqual(state["cost_kop"], 7)
        with self.assertRaisesRegex(pod.Blocked, "confirmed stopped state"):
            rental.terms("start")
        with self.assertRaises(pod.Blocked):
            case.execute()  # same approval must not reach delivery or submit again
        with self.assertRaisesRegex(pod.Blocked, "changed prefix"):
            pod.next_position(self.path, report["confirmed"])

        case.fake.stale = False
        case.fake.nodes[0]["cost_so_far_kop"] = 6  # below the last observation
        with self.assertRaisesRegex(pod.Blocked, "Unverified cumulative cost"):
            rental.terms("start")
        with rental.locked() as state:
            self.assertTrue(state["billing_unverified"])
            self.assertEqual(state["cost_kop"], 7)

        case.fake.nodes[0]["cost_so_far_kop"] = case.fake.final_cost
        state = rental.reconcile(expected=binding)
        self.assertEqual((state["status"], state["observed"], state["desired"]), ("stopped",) * 3)
        self.assertIsNone(state["pending"])
        self.assertFalse(state.get("billing_unverified"))
        self.check_cost(state)
        self.assertEqual(rental.terms("start")["id"], case.initial["id"])
        # A fresh quote cannot retroactively attest the failed series.
        with self.assertRaisesRegex(pod.Blocked, "changed prefix"):
            pod.next_position(self.path, report["confirmed"])
        for path, data in saved.items():
            self.assertEqual(path.read_bytes(), data)
        self.check_once()

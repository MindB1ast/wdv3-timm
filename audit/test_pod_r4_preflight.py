"""Offline rental-to-model handoff. The SSH peer simulates CUDA results."""
from contextlib import nullcontext
from dataclasses import replace
import time
import unittest
from unittest.mock import patch

from manager.locking import locked
from . import pod_model_probe as probe, pod_python_live as live
from . import remote_cohort_session, remote_rental as rental
from . import test_pod_python_live as fixture
from .test_pod_rental_matrix import BillingProvider, QUOTE, provider


class R4Preflight(unittest.TestCase):
    def setUp(self):
        f = self.peer = fixture.PythonLive()
        self.addCleanup(f.doCleanups)
        f.setUp()
        f.model_fixture()
        # Keep the byte pack and SSH peer, restore production reconciliation.
        self.enterContext(patch.object(live, "stopped", remote_cohort_session.stopped))
        f.after_ack(probe._wire(dict(success=True, stage="passed", probe=probe._SUCCESS)) + b"\n")
        self.gpu = BillingProvider()
        self.now = time.time()
        self.enterContext(patch.object(live.time, "time", return_value=self.now))
        self.owner = rental.Rental(provider(self.gpu), f.args.models.parent / "journal.db", lambda: self.now)
        self.enterContext(locked(self.owner.path.with_suffix(".nonce.lock")))
        self.watch()
        plan = replace(QUOTE, prepare_s=3000, budget_kop=1000, download_bytes=4 * live.MODEL_REPLY)
        self.terms = self.owner.terms("create", plan)
        self.confirm = "create " + rental.digest(self.terms)
        f.args.offer, f.args.ssh_key_id = plan.offer_id, plan.ssh_key_id

    def watch(self):
        with patch.object(rental.os, "getpid", return_value=999999):
            return self.owner._watch_cycle("nonce")

    def handoff(self):
        f = self.peer
        self.gpu.nodes[0]["ssh"].update(ready=True, user="tenant")
        self.gpu.nodes[0]["cost_so_far_kop"] = 7
        initial = self.watch()
        self.assertEqual(initial["status"], "running")
        f.args.node, f.args.session = initial["id"], initial["session"]

        def execute(cmd, **kwargs):
            with self.owner.locked() as state:
                self.assertEqual(state["claimed"], initial["session"])
                self.assertEqual(state["installation"]["session"], initial["session"])
                self.assertGreaterEqual(state["installation"]["bytes"], len(f.payload) + len(cmd.encode()))
            return nullcontext(f.proc)

        f.conn.create_process.side_effect = execute
        report = live.run(self.owner, f.args)
        f.conn.create_process.assert_called_once()
        self.assertEqual(self.gpu.calls, ["create", "stop"])
        self.assertTrue(report["stopped"] and report["billing_verified"], report)
        self.assertEqual(report["cost_kop"], self.gpu.final_cost)
        with self.owner.locked() as state:
            self.assertEqual(state["status"], "stopped")
            self.assertEqual(state["installation"]["bytes"], report["upload_reserved"])
        return report

    def test_watch_recovers_lost_create_before_model_claim(self):
        self.gpu.lose = "create"
        with self.assertRaisesRegex(rental.Blocked, "Unknown outcome"):
            self.owner.apply(self.terms, self.confirm)
        self.assertEqual(self.gpu.calls, ["create"])
        report = self.handoff()
        self.assertTrue(report["success"], report)
        self.assertEqual(report["receiver"]["probe"], probe._SUCCESS)
        self.assertEqual(report["uploaded"], len(self.peer.payload))

    def test_unknown_write_after_ack_consumes_claim_without_retry(self):
        self.owner.apply(self.terms, self.confirm)
        self.peer.proc.stdin.drain.side_effect = TimeoutError
        report = self.handoff()
        self.assertFalse(report["success"])
        self.assertEqual(report["stdin_error"], "timeout")
        self.peer.proc.stdin.write.assert_called_once()
        self.peer.proc.stdin.write_eof.assert_not_called()
        retry = live.run(self.owner, self.peer.args)
        self.assertEqual(retry["failed_at"], "guard")
        self.peer.connect.assert_called_once()
        self.assertEqual(self.gpu.calls, ["create", "stop"])

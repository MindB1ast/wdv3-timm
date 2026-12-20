"""Provider-free failure paths for a single guarded generation."""
import asyncio
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, Mock, patch

from . import remote_cohort_session as session, remote_ssh as ssh


class Supervision(unittest.TestCase):
    def setUp(self):
        self.initial = dict(id="n", generation=3, session="test", account="a", status="running",
                            initial_cost=1, cost_kop=2, deadline=time.time()+180,
                            quote=dict(plan=dict(stop_s=100)))
        self.rental = Mock()
        self.rental.locked.side_effect = lambda: nullcontext(self.initial.copy())
        self.rental.guard = session.Rental.guard.__get__(self.rental)
        self.rental._binding = session.Rental._binding
        self.rental._claim.return_value = self.initial
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())) / "new"

    def test_guard_failure_before_entry_still_verifies_own_stop(self):
        self.rental._claim.side_effect = OSError("lost supervision")
        self.rental.reconcile.return_value = dict(
            self.initial, status="stopped", observed="stopped", desired="stopped",
            compatible=True, currency="RUB", disk_kop_h=1, disk_kop_day=24)
        with patch.object(session, "execute") as execute, self.assertRaisesRegex(OSError, "lost supervision"):
            session.run_batch(self.rental, self.initial, work=self.work)
        execute.assert_not_called()
        self.rental.finish.assert_called_once_with("failure", "test")
        self.rental.reconcile.assert_called_once_with(expected=session.Rental._binding(self.initial))
        report = json.loads((self.work / "summary.json").read_bytes())
        self.assertTrue(report["stopped"] and report["billing_verified"])
        self.assertFalse(report["success"])

    def test_failure_and_stale_stop(self):
        self.rental.reconcile.side_effect = [
            session.StaleObservation("old"),
            dict(self.initial, status="stopped", observed="stopped", desired="stopped",
                 compatible=True, currency="RUB", disk_kop_h=1, disk_kop_day=24)]
        with patch.object(session, "execute", AsyncMock(side_effect=ConnectionError("private"))), \
                patch.object(session.time, "sleep"), self.assertRaises(ConnectionError):
            session.run_batch(self.rental, self.initial, work=self.work, pin="1"*64)
        result = json.loads((self.work / "summary.json").read_bytes())
        self.assertTrue(result["stopped"] and result["billing_verified"])
        self.assertFalse(result["success"])
        self.assertEqual(result["original_error"], "ConnectionError")
        self.assertEqual(result["observation_error"], "StaleObservation")
        self.assertEqual(result["observed"], "stopped")
        self.assertNotIn("private", str(result))
        self.rental.finish.assert_called_once_with("failure", "test")

    def test_double_failure_preserves_cause(self):
        self.rental.finish.side_effect = OSError()
        with patch.object(session, "execute", AsyncMock(side_effect=TimeoutError())), \
                patch.object(session, "stopped", side_effect=ValueError()), self.assertRaises(TimeoutError):
            session.run_batch(self.rental, self.initial, work=self.work, pin="1"*64)
        result = json.loads((self.work / "summary.json").read_bytes())
        self.assertEqual((result["original_error"], result["guard_error"], result["stop_error"]),
                         ("TimeoutError", "OSError", "ValueError"))
        self.assertFalse(result["success"] or result["stopped"])

    def test_reconnect_only_pulls_and_obeys_deadline(self):
        diagnostics = {}
        options = dict(rental=self.rental, expires=time.time()+10)
        args = Mock(), options, dict(key="fixture"), "a"*64, diagnostics
        with patch.object(session, "recover", AsyncMock(side_effect=[
                session.StaleObservation("old"), dict(complete=True, read_only=True)])) as pull, \
                patch.object(session.controller, "control", AsyncMock()) as start:
            self.assertTrue(asyncio.run(session.pull_after_loss(*args)))
            options["expires"] = time.time()-1
            self.assertFalse(asyncio.run(session.pull_after_loss(*args)))
            self.assertEqual(pull.await_count, 2)
            start.assert_not_awaited()

    def test_traffic_includes_progress_and_recovery(self):
        capacity = ssh.capacity(dict(limits=dict(max_model_calls=200), files={"input":dict(bytes=200)}))
        self.assertGreaterEqual(capacity["download"], (195*4+2*(2*33+2)) << 20)
        self.assertGreater(capacity["disk"], capacity["payload"] + (195*4 << 20))
        budget = dict(disk_bytes=10**10, download_bytes=10**9, upload_bytes=10**9)
        with self.assertRaises(PermissionError):
            ssh.check_capacity(capacity["disk"]-1, budget, capacity)
        with self.assertRaises(PermissionError):
            ssh.check_capacity(10**10, dict(budget, download_bytes=195*4 << 20), capacity)

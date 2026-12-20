"""Synthetic same-account exposure and a separate, transport-type-only gate.

Neither check establishes positive role isolation or exercises a service.
"""

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from audit import pod_role_canary as canary
from manager.pod_client import Denied, Session, require_role_transport
from manager.pod_loopback import LoopbackTransport


class RoleCanary(unittest.TestCase):
    def cli(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = canary.main([])
        report = json.loads(output.getvalue())
        self.assertIs(report["isolation_proven"], False)
        return code, report

    def test_unsupported_is_not_success(self):
        with patch.object(sys, "platform", "linux"), patch.object(canary, "_measure") as measure:
            code, report = self.cli()
        measure.assert_not_called()
        self.assertNotEqual(code, 0)
        self.assertEqual(report["status"], "unsupported")

    def test_failures_are_redacted_and_fail_closed(self):
        for error, status in (
            (subprocess.TimeoutExpired("private", 10), "timeout"),
            (subprocess.CalledProcessError(2, "private"), "error"),
            (PermissionError("private"), "error"),
            (ValueError("private"), "error"),
        ):
            with self.subTest(status=status), patch.object(sys, "platform", "win32"), \
                    patch.object(canary, "_measure", side_effect=error):
                code, report = self.cli()
                self.assertNotEqual(code, 0)
                self.assertEqual(report["status"], status)
                self.assertNotIn("private", str(report))

    def test_denial_never_proves_isolation_or_completes_negative_control(self):
        for key in ("controls_read", "manager_read", "extra_read", "foreign_stores_read"):
            def partial(report, deadline):
                report.update(same_account_processes=4, controls_read=4, manager_read=4,
                              extra_read=4, foreign_stores_read=12,
                              cleanup="confirmed", parent_marker_absent=4)
                report[key] -= 1

            with self.subTest(key=key), patch.object(sys, "platform", "win32"), \
                    patch.object(canary, "_measure", partial):
                code, report = self.cli()
                self.assertNotEqual(code, 0)
                self.assertEqual(report["status"], "inconclusive")

    def test_identity_mismatch_stops_before_reading(self):
        payload = json.dumps(["tag", "01" * 32, "parent", {}])
        with patch.object(sys, "stdin", io.StringIO(payload)), \
                patch.object(canary, "_identity", return_value="other"), \
                patch.object(Path, "open") as opened:
            self.assertNotEqual(canary._child(), 0)
        opened.assert_not_called()

    def test_child_rejects_inherited_marker_before_reading(self):
        nonce = bytes(32)
        payload = json.dumps(["tag", nonce.hex(), "parent", {}])
        with patch.dict(os.environ, {canary._marker(nonce): "synthetic"}), \
                patch.object(sys, "stdin", io.StringIO(payload)), \
                patch.object(canary, "_identity", return_value="parent"), \
                patch.object(Path, "open") as opened:
            self.assertNotEqual(canary._child(), 0)
        opened.assert_not_called()

    def test_child_protocol_requires_complete_results(self):
        for reply in ([], ["read"] * 5, ["read"] * 5 + ["skipped"], "read"):
            with patch.object(canary, "_supervise", return_value=reply):
                with self.assertRaises(ValueError):
                    canary._probe(Path("."), "tag", bytes(32), "fixture", {}, 1, {})

    def test_invalid_budget_and_unconfirmed_shutdown(self):
        for timeout in (0, -1, float("inf"), float("nan"), 121):
            with self.assertRaises(ValueError):
                canary.audit(timeout)

        def unconfirmed(report, deadline):
            report["cleanup"] = "unknown"
            raise subprocess.TimeoutExpired("private", 1)

        with patch.object(sys, "platform", "win32"), patch.object(canary, "_measure", unconfirmed):
            code, report = self.cli()
        self.assertNotEqual(code, 0)
        self.assertEqual(report["status"], "unknown")

    @unittest.skipUnless(sys.platform == "win32", "requires Windows Job Objects")
    def test_real_same_account_children_one_deadline_and_minimal_environment(self):
        deadlines = []
        original = subprocess.Popen

        def launch(*args, **kwargs):
            self.assertEqual(set(kwargs["env"]), {"SystemRoot", "WINDIR", "TEMP", "TMP"})
            self.assertEqual(kwargs["creationflags"], 4)
            return original(*args, **kwargs)

        supervise = canary._supervise

        def observe(command, root, request, deadline, report):
            deadlines.append(deadline)
            self.assertIn(canary._marker(bytes.fromhex(request[1])), os.environ)
            return supervise(command, root, request, deadline, report)

        with patch.object(canary, "_supervise", observe), patch.object(subprocess, "Popen", launch):
            code, report = self.cli()
        self.assertEqual(report, dict(
            status="same_account_exposure_reproduced", isolation_proven=False,
            cleanup="confirmed", parent_marker_absent=4,
            same_account_processes=4, controls_read=4, manager_read=4,
            extra_read=4, foreign_stores_read=12,
        ))
        self.assertEqual(code, 0)
        self.assertEqual(len(deadlines), 4)
        self.assertEqual(len(set(deadlines)), 1)

    @unittest.skipUnless(sys.platform == "win32", "requires Windows supervisor")
    def test_failed_job_drain_cannot_be_reported_as_timeout_or_success(self):
        with patch("manager.pod_local._WindowsJob") as job, \
                patch("audit.pod_stage_memory._arm_job"), \
                patch("audit.pod_stage_memory._stop", return_value=False) as stop, \
                patch.object(subprocess, "Popen") as launch:
            launch.return_value.wait.side_effect = subprocess.TimeoutExpired("private", 1)
            code, report = self.cli()
        stop.assert_called_once_with(job.return_value, launch.return_value)
        job.return_value.close.assert_called_once()
        self.assertEqual(report["cleanup"], "unknown")
        self.assertEqual(report["status"], "unknown")
        self.assertNotEqual(code, 0)

    @unittest.skipUnless(sys.platform == "win32", "requires Windows Job Objects")
    def test_real_hang_with_live_descendant_has_bounded_confirmed_shutdown(self):
        from audit.pod_stage_memory import CLEANUP

        root = Path(tempfile.mkdtemp(dir=canary._local_temp()))
        self.addCleanup(root.rmdir)
        marker = root / "descendant-started"
        self.addCleanup(marker.unlink, missing_ok=True)
        descendant = (
            "import time; from pathlib import Path; "
            "Path('descendant-started').write_bytes(b'ready'); time.sleep(60)"
        )
        worker = (
            "import subprocess, sys, time; "
            f"child = subprocess.Popen([sys.executable, '-I', '-S', '-B', '-c', {descendant!r}]); "
            "time.sleep(60)"
        )
        command = [sys.executable, "-I", "-S", "-B", "-c", worker]
        report = {}
        start = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired):
            canary._supervise(command, root, [], start + 5, report)
        self.assertLess(time.monotonic() - start, 5 + CLEANUP + 2)
        self.assertEqual(marker.read_bytes(), b"ready")
        self.assertEqual(report["cleanup"], "confirmed")

    def test_real_loopback_role_gate_without_exchange(self):
        """Only require_role_transport's role/type decision, not tag execution or ACLs."""
        verify = Mock(side_effect=AssertionError("unexpected verification"))
        wire = LoopbackTransport(port=8181, token="fixture", node="a" * 64, verify=verify)
        with patch.object(LoopbackTransport, "response", side_effect=AssertionError("I/O")):
            for role in ("prepare", "search", "evaluate", "tag"):
                with self.subTest(role=role):
                    session = Session("pod-compute-v1", wire.node, "b" * 32, 1, "c" * 32,
                                      role, 20, 5, 2**40)
                    if role == "tag":
                        require_role_transport(session, wire)
                    else:
                        with self.assertRaises(Denied):
                            require_role_transport(session, wire)
        verify.assert_not_called()

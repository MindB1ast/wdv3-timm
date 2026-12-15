"""Regression checks for the verification command without model dependencies."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from audit import verify_change as verify


class VerificationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.report = Path(directory.name) / "report.json"
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))

    def check_report(self, row, expected):
        with patch.object(verify, "checks", return_value=[dict(row, retry="repeat")]):
            code = verify.main(["--report", str(self.report)])
        data = json.loads(self.report.read_bytes())
        self.assertEqual(code, int(expected != "pass"))
        self.assertEqual(data["status"], "pass" if not code else "fail")
        self.assertEqual(data["checks"][0]["status"], expected)

    def test_commands_and_report(self):
        for script, expected in [("pass", "pass"), ("raise SystemExit(2)", "fail")]:
            self.check_report(verify.run("tool", [sys.executable, "-c", script]), expected)
        self.check_report(verify.run("tool", ["missing-openspec-for-test"]), "unavailable")
        row = verify.run("tool", [sys.executable, "-c", "import time; time.sleep(10)"], timeout=.1)
        self.assertIn("Timeout", row["reason"])
        self.check_report(row, "fail")

    def test_empty_and_skipped(self):
        for suite in (unittest.TestSuite(), unittest.TestSuite([
                unittest.FunctionTestCase(lambda: self.skipTest("missing dependency"))])):
            output = self.report.with_suffix(".counts")
            with patch.object(unittest.defaultTestLoader, "loadTestsFromName", return_value=suite):
                self.assertEqual(verify.worker("example", output), 1)
            self.check_report(verify.run("example", [sys.executable, "-V"], counts=output), "fail")

    def test_report_write_error(self):
        with patch.object(verify, "checks", return_value=[]):
            self.assertNotEqual(verify.main(["--report", str(self.report.parent)]), 0)

    def test_missing_comfy_preserves_base(self):
        baseline = dict(name="baseline", status="pass", reason="OK", retry="repeat")
        with patch.object(verify, "checks", return_value=[baseline]):
            code = verify.main(["--profile", "comfy", "--report", str(self.report),
                                "--comfy-root", str(self.report.parent / "missing comfy")])
        self.assertNotEqual(code, 0)
        rows = json.loads(self.report.read_bytes())["checks"]
        self.assertEqual([r["status"] for r in rows[:3]], ["pass", "unavailable", "unavailable"])

    def test_explicit_real_runner_only(self):
        root = self.report.parent
        (root / "main.py").touch()
        args = ["--report", str(self.report), "--comfy-root", str(root)]
        with patch.object(verify, "checks", return_value=[]), \
                patch.object(verify.os, "killpg", create=True), \
                patch.object(verify, "tempfile", wraps=tempfile) as paths, \
                patch.object(verify, "run") as runner:
            paths.mkdtemp.return_value = str(root)
            self.assertEqual(verify.main(args), 0)
            runner.assert_not_called()
            self.assertEqual(json.loads(self.report.read_bytes())["checks"][-1]["status"], "not_requested")
            for scenario in verify.SCENARIOS:
                runner.return_value = dict(name="real", status="fail", reason="Exit 2")
                self.assertEqual(verify.main([*args, "--scenario", scenario]), 1)
                self.assertEqual(runner.call_args.args[1][3:5], ["audit.run_comfy_cpu", scenario])
                self.assertEqual(json.loads(self.report.read_bytes())["checks"][-1]["reason"], "Exit 2")

    def test_validation_failure_does_not_cancel_tests(self):
        with patch.object(verify, "BASE", ("test_result_package",)), \
                patch.object(verify.shutil, "which", return_value="missing-openspec-for-test"):
            validation, package = verify.checks()
        self.assertEqual(validation["status"], "unavailable")
        self.assertEqual(package["status"], "pass")
        self.assertGreater(package["tests"], 0)

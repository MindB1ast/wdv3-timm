import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dot_bridge.config import BridgeConfig
from dot_bridge.store import BridgeStore
from manager.dot_research_sender import (
    SenderError,
    SenderToolError,
    SenderUnavailable,
    DotResearchSender,
)

TARGET = "auth0|synthetic-target-0001"
SMOKE = "dot-bridge synthetic smoke seedNonce123"


class SenderTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "bridge.sqlite3"
        store = BridgeStore(BridgeConfig(db_path=str(self.db), default_target_subject=TARGET))
        del store  # schema created on init/open
        self.sender = DotResearchSender(
            db_path=self.db,
            target_subject=TARGET,
            sender_python=sys.executable,
            repo_root=REPO,
        )

    def arun(self, coro):
        return asyncio.run(coro)

    def jobs_count(self):
        import sqlite3

        conn = sqlite3.connect(str(self.db))
        try:
            return conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        finally:
            conn.close()


class LazyImportTest(unittest.TestCase):
    def test_mcp_not_imported_at_module_load(self):
        # Fresh interpreter (venv-manager python has no mcp): importing the
        # adapter must succeed and must not pull in mcp.
        import subprocess

        py = REPO / ".venv-manager" / "Scripts" / "python.exe"
        if not py.is_file():
            import manager.dot_research_sender as mod

            self.assertTrue(hasattr(mod, "DotResearchSender"))
            return
        code = (
            "import sys; sys.path.insert(0, r'%s');"
            "import manager.dot_research_sender;"
            "print('mcp_loaded=' + str('mcp' in sys.modules))" % str(REPO)
        )
        out = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr[-500:])
        self.assertIn("mcp_loaded=False", out.stdout)


class ConfigValidationTest(SenderTestBase):
    def test_missing_db_rejected(self):
        with self.assertRaises(SenderError):
            DotResearchSender(
                db_path=Path(self.tmp.name) / "nope.sqlite3",
                target_subject=TARGET,
                sender_python=sys.executable,
                repo_root=REPO,
            )

    def test_child_env_isolation(self):
        old = os.environ.get("CONTROL_PLANE_API_KEY")
        os.environ["CONTROL_PLANE_API_KEY"] = "should-not-propagate"
        try:
            env = self.sender._child_env()
        finally:
            if old is None:
                os.environ.pop("CONTROL_PLANE_API_KEY", None)
            else:
                os.environ["CONTROL_PLANE_API_KEY"] = old
        self.assertNotIn("CONTROL_PLANE_API_KEY", env)
        self.assertEqual(env["DOT_BRIDGE_TARGET_SUBJECT"], TARGET)
        self.assertEqual(env["DOT_BRIDGE_ALLOWED_SUBJECTS"], TARGET)
        self.assertNotIn("DOT_BRIDGE_ALLOW_PROJECT_MATERIALS", env)
        optin = DotResearchSender(
            db_path=self.db,
            target_subject=TARGET,
            sender_python=sys.executable,
            repo_root=REPO,
            allow_project_materials=True,
        )
        self.assertEqual(optin._child_env()["DOT_BRIDGE_ALLOW_PROJECT_MATERIALS"], "1")

    def test_strict_bool_and_finite_timeout(self):
        for bad in ("false", "true", 1, None):
            with self.assertRaises(SenderError):
                DotResearchSender(
                    db_path=self.db, target_subject=TARGET, sender_python=sys.executable,
                    repo_root=REPO, allow_project_materials=bad,
                )
        for bad_timeout in (float("inf"), float("nan"), "30", True, 0, -1):
            with self.assertRaises(SenderError):
                DotResearchSender(
                    db_path=self.db, target_subject=TARGET, sender_python=sys.executable,
                    repo_root=REPO, timeout_s=bad_timeout,
                )

    def test_synthetic_template_not_bypassed_by_optin(self):
        sender = DotResearchSender(
            db_path=self.db, target_subject=TARGET, sender_python=sys.executable,
            repo_root=REPO, allow_project_materials=True,
        )
        with self.assertRaises(SenderError):
            self.arun(sender.submit("arbitrary text", idempotency_key="bypass-1", kind="synthetic"))
        self.assertEqual(self.jobs_count(), 0)

    def test_pre_spawn_rejections(self):
        with self.assertRaises(SenderError):
            self.arun(self.sender.submit(SMOKE, idempotency_key="k1", target_subject="auth0|someone-else"))
        with self.assertRaises(SenderError):
            self.arun(self.sender.submit("x" * 70000, idempotency_key="k2"))
        with self.assertRaises(SenderError):
            self.arun(self.sender.submit("arbitrary research text", idempotency_key="k3", kind="research"))
        with self.assertRaises(SenderError):
            self.arun(self.sender.submit(SMOKE, idempotency_key="k4", kind="bogus"))
        with self.assertRaises(SenderError):
            self.arun(self.sender.submit(SMOKE, idempotency_key=""))
        self.assertEqual(self.jobs_count(), 0)


class LiveSenderTest(SenderTestBase):
    def test_synthetic_submit_status_cancel(self):
        sub = self.arun(self.sender.submit(SMOKE, idempotency_key="smoke-1"))
        self.assertEqual(sub["state"], "queued")
        self.assertTrue(sub["task_id"])
        st = self.arun(self.sender.status(sub["task_id"]))
        self.assertEqual(st["state"], "queued")
        self.assertEqual(st["target_principal"], TARGET)
        can = self.arun(self.sender.cancel(sub["task_id"]))
        self.assertEqual(can["state"], "cancelled")
        st2 = self.arun(self.sender.status(sub["task_id"]))
        self.assertEqual(st2["state"], "cancelled")

    def test_synthetic_template_enforced_by_bridge(self):
        # Adapter rejects pre-spawn (bridge template check remains as backstop).
        with self.assertRaises(SenderError):
            self.arun(self.sender.submit("arbitrary text", idempotency_key="bad-1"))
        self.assertEqual(self.jobs_count(), 0)

    def test_research_kind_requires_and_uses_optin(self):
        sender = DotResearchSender(
            db_path=self.db,
            target_subject=TARGET,
            sender_python=sys.executable,
            repo_root=REPO,
            allow_project_materials=True,
        )
        sub = self.arun(sender.submit("arbitrary research text", idempotency_key="rev-1", kind="research"))
        self.assertEqual(sub["state"], "queued")
        res = self.arun(sender.result(sub["task_id"]))
        self.assertEqual(res["state"], "queued")
        self.assertIsNone(res["result"])
        self.arun(sender.cancel(sub["task_id"]))

    def test_research_roundtrip_via_real_stdio(self):
        sender = DotResearchSender(
            db_path=self.db, target_subject=TARGET, sender_python=sys.executable,
            repo_root=REPO, allow_project_materials=True,
        )
        sub = self.arun(sender.submit("arbitrary research text", idempotency_key="rt-1", kind="research"))
        # Simulated Dot side on the isolated DB only (store claim/report).
        store = BridgeStore(BridgeConfig(db_path=str(self.db), default_target_subject=TARGET, allow_project_materials=True))
        claimed = store.claim(TARGET, task_id=sub["task_id"])
        store.report(TARGET, sub["task_id"], claimed["lease_token"], "research result text")
        st = self.arun(sender.status(sub["task_id"]))
        self.assertEqual(st["state"], "reported")
        res = self.arun(sender.result(sub["task_id"]))
        self.assertEqual(res["result"], "research result text")
        self.assertEqual(res["target_principal"], TARGET)

    def test_response_size_limit(self):
        sender = DotResearchSender(
            db_path=self.db, target_subject=TARGET, sender_python=sys.executable,
            repo_root=REPO, max_response_bytes=10,
        )
        with self.assertRaises(SenderError):
            self.arun(sender.submit(SMOKE, idempotency_key="big-resp-1"))

    def test_idempotent_resubmit_same_key(self):
        first = self.arun(self.sender.submit(SMOKE, idempotency_key="idem-1"))
        second = self.arun(self.sender.submit(SMOKE, idempotency_key="idem-1"))
        self.assertEqual(first["task_id"], second["task_id"])
        self.assertEqual(self.jobs_count(), 1)
        self.arun(self.sender.cancel(first["task_id"]))


class UnavailableTest(SenderTestBase):
    def test_sender_without_mcp_is_unavailable(self):
        py = REPO / ".venv-manager" / "Scripts" / "python.exe"
        if not py.is_file():
            self.skipTest("no .venv-manager python")
        sender = DotResearchSender(
            db_path=self.db,
            target_subject=TARGET,
            sender_python=py,
            repo_root=REPO,
        )
        try:
            ready = self.arun(sender.status("task_whatever"))
            self.fail(f"expected unavailable, got {ready}")
        except SenderUnavailable:
            pass
        except SenderToolError:
            # A python without mcp cannot answer at all; a tool error here
            # would mean some other process answered -- treat as failure.
            self.fail("expected SenderUnavailable, got SenderToolError")


if __name__ == "__main__":
    unittest.main()

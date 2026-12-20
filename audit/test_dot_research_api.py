import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from audit.test_dot_research_policy import NOW, Fixture
from manager.api import create_app
from manager.dot_research_store import DotResearchStore

URL = "http://127.0.0.1:8765"
BASE = "/api/optimizer/operator/research"
DIGEST_E = "e" * 64


class ResearchApiTests(unittest.TestCase):
    def setUp(self):
        self.work = TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.fx = Fixture(Path(self.work.name))
        self.http = TestClient(
            create_app(self.fx.catalog.data), base_url=URL, headers={"Origin": URL}
        )

    def req(self, method, path, *, token=None, body=None):
        headers = {} if token is None else {"Authorization": "Bearer " + token}
        return self.http.request(method, path, headers=headers, json=body)

    def policy_body(self, **over):
        body = self.fx.policy().to_dict()
        body.pop("versions_digest", None)
        body["deadline_at"] = time.time() + 1800
        body.update(over)
        return body

    def create_cycle(self):
        response = self.req("POST", BASE + "/cycles", token=self.fx.operator, body=self.policy_body())
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_agent_and_anonymous_denied_operator_allowed(self):
        self.assertEqual(self.req("GET", BASE + "/cycles").status_code, 403)
        self.assertEqual(
            self.req("GET", BASE + "/cycles", token=self.fx.tokens[0]).status_code, 403
        )
        self.assertEqual(
            self.req("POST", BASE + "/cycles", token=self.fx.tokens[0], body=self.policy_body()).status_code,
            403,
        )
        response = self.req("GET", BASE + "/cycles", token=self.fx.operator)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["cycles"], [])

    def test_create_preview_and_remaining(self):
        created = self.create_cycle()
        self.assertEqual(created["state"], "prepared")
        self.assertEqual(created["remaining"]["turns"], 6)
        preview = self.req(
            "GET", BASE + f"/cycles/{created['id']}", token=self.fx.operator
        )
        self.assertEqual(preview.status_code, 200, preview.text)
        body = preview.json()
        self.assertEqual(len(body["permissions"]), 2)
        self.assertEqual(body["remaining"]["series"], 2)
        self.assertIn("events", body)

    def test_create_rejects_secrets_in_body_and_invented_run(self):
        body = self.policy_body()
        body["token_sha256"] = "f" * 64
        response = self.req("POST", BASE + "/cycles", token=self.fx.operator, body=body)
        self.assertEqual(response.status_code, 409, response.text)
        body = self.policy_body()
        body["permissions"][0]["run_id"] = "run-invented-1"
        response = self.req("POST", BASE + "/cycles", token=self.fx.operator, body=body)
        self.assertEqual(response.status_code, 409, response.text)

    def test_start_stop_and_revoke(self):
        created = self.create_cycle()
        started = self.req(
            "POST", BASE + f"/cycles/{created['id']}/start", token=self.fx.operator, body={}
        )
        self.assertEqual(started.status_code, 200, started.text)
        # start is a launch command only: no ownership capture, same generation
        self.assertEqual(started.json()["generation"], created["generation"])
        self.assertEqual(started.json()["state"], "awaiting_dot")
        self.assertEqual(started.json()["command"]["status"], "applied")
        # repeat start is rejected without touching generation
        repeat = self.req(
            "POST", BASE + f"/cycles/{created['id']}/start", token=self.fx.operator, body={}
        )
        self.assertEqual(repeat.status_code, 409, repeat.text)
        stopped = self.req(
            "POST", BASE + f"/cycles/{created['id']}/stop", token=self.fx.operator,
            body={"reason": "operator_stop"},
        )
        self.assertEqual(stopped.status_code, 200, stopped.text)
        # stop is a request until the coordinator confirms: paused, not terminal
        self.assertEqual(stopped.json()["state"], "paused")
        self.assertEqual(stopped.json()["stop_reason"], "stop_requested")
        self.assertEqual(stopped.json()["command"]["status"], "pending")
        # second cycle on fresh fixture state is not possible (runs busy);
        # revoke is exercised on a new cycle in its own test below via preview.

    def test_revoke_terminates(self):
        created = self.create_cycle()
        revoked = self.req(
            "POST", BASE + f"/cycles/{created['id']}/revoke", token=self.fx.operator, body={}
        )
        self.assertEqual(revoked.status_code, 200, revoked.text)
        self.assertEqual(revoked.json()["state"], "stopped")
        self.assertEqual(revoked.json()["stop_reason"], "revoked")

    def test_reconcile_is_read_only_and_resume_from_pause(self):
        created = self.create_cycle()
        started = self.req(
            "POST", BASE + f"/cycles/{created['id']}/start", token=self.fx.operator, body={}
        ).json()
        journal = DotResearchStore(self.fx.catalog)
        journal.record_intent(
            created["id"], "operator", started["generation"],
            "submit_question", DIGEST_E, now=NOW + 10,
        )
        before = self.req(
            "GET", BASE + f"/cycles/{created['id']}", token=self.fx.operator
        ).json()
        rec = self.req(
            "GET", BASE + f"/cycles/{created['id']}/reconcile", token=self.fx.operator
        )
        self.assertEqual(rec.status_code, 200, rec.text)
        body = rec.json()
        # cycle is still prepared (no pending state) -> intent alone does not
        # force reconciliation, and reconcile never mutates anything
        after = self.req(
            "GET", BASE + f"/cycles/{created['id']}", token=self.fx.operator
        ).json()
        self.assertEqual(after["generation"], before["generation"])
        self.assertEqual(after["state"], before["state"])
        self.assertIn("needs_reconciliation", body)
        # pause then resume through the API
        journal.transition(
            created["id"], "operator", started["generation"], "paused", now=NOW + 20
        )
        resumed = self.req(
            "POST", BASE + f"/cycles/{created['id']}/resume", token=self.fx.operator, body={}
        )
        # pending submit intent -> reconciliation needed -> resume blocked
        self.assertEqual(resumed.status_code, 409, resumed.text)

    def test_expired_resume_reports_deadline_without_clearing_timeout(self):
        created = self.create_cycle()
        cycle_id = created["id"]
        journal = DotResearchStore(self.fx.catalog)
        deadline = journal.get_cycle(cycle_id)["deadline_at"]
        journal.transition(cycle_id, "operator", created["generation"], "paused",
                           reason="cache_timeout", now=deadline-1)
        with patch("manager.dot_research_store.time.time", return_value=deadline+1):
            response = self.req("POST", BASE + f"/cycles/{cycle_id}/resume",
                                token=self.fx.operator, body={})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"], "deadline")
        status = self.req("GET", BASE + f"/cycles/{cycle_id}", token=self.fx.operator).json()
        self.assertEqual((status["state"], status["stop_reason"]), ("paused", "cache_timeout"))

    def test_resume_clean_pause(self):
        created = self.create_cycle()
        journal = DotResearchStore(self.fx.catalog)
        journal.transition(created["id"], "operator", created["generation"], "paused", now=NOW + 5)
        resumed = self.req(
            "POST", BASE + f"/cycles/{created['id']}/resume", token=self.fx.operator, body={}
        )
        self.assertEqual(resumed.status_code, 200, resumed.text)
        self.assertEqual(resumed.json()["state"], "prepared")
        self.assertEqual(resumed.json()["generation"], created["generation"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

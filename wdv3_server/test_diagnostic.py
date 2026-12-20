import sqlite3
import sys
import time
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .bench import fixture
from .journal import _diagnostic_code, binding_path, initialize
from .simulation import accept


class DiagnosticTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "jobs.db"
        self.plans, self.grants = fixture("tag")
        self.jid = initialize(self.path, self.plans, self.grants)
        self.calls = []

    def client(self, error):
        from fastapi.testclient import TestClient
        from .app import create_app

        def fail(plan, progress, cancelled):
            self.calls.append(plan)
            progress(1)
            raise error

        token = "a" * 64
        app = create_app(path=self.path, token=token, journal_id=self.jid, plans=self.plans,
                         grants=self.grants, executor=fail, acceptance=accept)
        return TestClient(app, headers={"Authorization": "Bearer " + token})

    def submit(self, client):
        reply = client.post("/v1/jobs", json=self.plans[0].request(self.jid),
                            headers={"Idempotency-Key": "b" * 32})
        url = "/v1/jobs/" + reply.json()["job_id"]
        deadline = time.monotonic() + 3
        while client.get(url).json()["state"] != "failed":
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.01)
        return url

    def test_memory_persistent_read_only(self):
        with self.client(MemoryError("private")) as client:
            url = self.submit(client)
            job = url.rsplit("/", 1)[1]
            status = dict(job_id=job, state="failed", completed=1, total=len(self.plans[0].inputs))
            self.assertEqual(client.get(url).json(), status)
            replay = client.post("/v1/jobs", json=self.plans[0].request(self.jid),
                                 headers={"Idempotency-Key": "b" * 32})
            self.assertEqual(replay.status_code, 200)
            self.assertEqual(replay.json(), status)
            self.assertEqual(client.get(url + "/result").status_code, 409)
            self.assertEqual(client.get(url + "/diagnostic", headers={"Authorization": "bad"}).status_code, 401)
            self.assertEqual(client.get(url + "/diagnostic?detail=1").status_code, 400)
            self.assertEqual(client.get("/v1/jobs/invalid/diagnostic").status_code, 404)
        with self.client(RuntimeError()) as client:
            response = client.get(url + "/diagnostic")
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertEqual(response.json(), dict(job_id=job, plan_sha256=self.plans[0].sha256, code="memory"))
            self.assertEqual(client.get(url).json(), status)
        with closing(sqlite3.connect(binding_path(self.path))) as db:
            self.assertEqual(db.execute("SELECT id,consumed FROM bindings").fetchall(), [(job, 1)])
        self.assertEqual(self.calls, [self.plans[0]])

    def test_legacy_failed_without_diagnostics(self):
        with self.client(RuntimeError()) as client:
            url = self.submit(client)
            status = client.get(url).json()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DROP TABLE job_diagnostics")
        with self.client(MemoryError()) as client:
            self.assertEqual(client.get(url + "/diagnostic").status_code, 404)
            self.assertEqual(client.get(url).json(), status)
            self.assertEqual(client.get(url + "/result").status_code, 409)
        self.assertEqual(self.calls, [self.plans[0]])

    def test_diagnostic_rejects_body(self):
        with self.client(MemoryError()) as client:
            path = self.submit(client) + "/diagnostic"
            for body in (b"payload", iter([b"first", b"second"])):
                self.assertEqual(client.request("GET", path, content=body).status_code, 400)
            self.assertEqual(client.get(path, headers={"Content-Length": "0"}).status_code, 200)

    def test_low_ram_requires_memory_limit_reason(self):
        from Scripts import low_ram_monitor as ram

        for reason in (ram.REASON_RESERVE, ram.REASON_RSS_LIMIT, ram.REASON_PRIVATE_LIMIT):
            with self.subTest(reason=reason):
                self.assertEqual(_diagnostic_code(ram.LowRamRefusal(reason, "private", {})), "low_ram")
        for reason in (ram.REASON_TELEMETRY, ram.REASON_TIMEOUT, ram.REASON_CANCELLED,
                       ram.REASON_LAUNCH_FAILED, "private", None):
            with self.subTest(reason=reason):
                self.assertIsNone(_diagnostic_code(ram.LowRamRefusal(reason, ram.REASON_RESERVE, {})))

    def test_low_ram_and_unknown_after_interruption(self):
        from Scripts.low_ram_monitor import REASON_RESERVE, LowRamRefusal

        with self.client(LowRamRefusal(REASON_RESERVE, "secret", {"path": "private"})) as client:
            url = self.submit(client)
            self.assertEqual(client.get(url + "/diagnostic").json(), dict(
                job_id=url.rsplit("/", 1)[1], plan_sha256=self.plans[0].sha256, code="low_ram"))
        # Even a stale diagnostic cannot override recovery of an interrupted job.
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE jobs SET state='running'")
        with self.client(RuntimeError()) as client:
            self.assertEqual(client.get(url + "/diagnostic").status_code, 409)
            self.assertEqual(client.get(url).json()["state"], "unknown")
        self.assertEqual(self.calls, [self.plans[0]])

    def test_no_inference_from_name_or_message(self):
        fake = type("LowRamRefusal", (RuntimeError,), {})
        with self.client(fake("MemoryError low_ram private")) as client:
            url = self.submit(client)
            self.assertEqual(client.get(url + "/diagnostic").status_code, 404)
            self.assertEqual(client.get(url).json()["state"], "failed")
        with patch.dict(sys.modules, {"Scripts": None, "Scripts.low_ram_monitor": None}):
            self.assertIsNone(_diagnostic_code(fake()))
            self.assertEqual(_diagnostic_code(MemoryError()), "memory")

    def test_transport_only_allows_empty_get(self):
        from manager.pod_loopback import _validate
        from manager.pod_transport import HTTPProtocol

        path = "/v1/jobs/" + "c" * 32 + "/diagnostic"
        protocol = HTTPProtocol()
        with patch.object(protocol, "_exchange") as exchange:
            protocol.request("GET", path)
            method, url, headers, _, size, _ = exchange.call_args.args
            _validate(method, url, headers, size)
            for method, url in (("POST", path), ("GET", path + "/extra"), ("GET", path + "?detail=1")):
                with self.assertRaises(ValueError):
                    protocol.request(method, url)
                with self.assertRaises(ValueError):
                    _validate(method, url, headers, 0)
            with self.assertRaises(ValueError):
                protocol.request("GET", path, b"{}")
            with self.assertRaises(ValueError):
                _validate("GET", path, headers, 2)
            exchange.assert_called_once()

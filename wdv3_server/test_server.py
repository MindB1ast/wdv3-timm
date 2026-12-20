import json
import secrets
import sqlite3
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .bench import fixture
from .contract import PARTITIONS, PROTOCOL, accept_result, authorize, digest
from .journal import RESULT_LIMIT, Conflict, Journal, binding_path, encode_result, initialize
from .simulation import accept, execute


class ContractTest(unittest.TestCase):
    def test_pins(self):
        for role in PARTITIONS:
            plans, grants = fixture(role)
            first, second = plans
            self.assertEqual(len(authorize(plans, grants)), 2)
            for old in ("wdv3-remote-v1", "wdv3-search-batch-v2", "remote-cuda-v1", "remote-search-cuda-repeat-v1"):
                with self.assertRaises(ValueError):
                    authorize(plans, dict(grants, protocol=old))
                with self.assertRaises(ValueError):
                    replace(first, protocol=old)
            for bad in (dict(grants, generation=True), dict(grants, role="pilot"),
                        dict(grants, budget=42), dict(grants, plans=grants["plans"][::-1])):
                with self.assertRaises(ValueError):
                    authorize(plans, bad)
            for change in (dict(inputs=first.inputs[::-1]), dict(ends=(16,)),
                           dict(profiles_sha256=digest("other")), dict(partition="analysis")):
                with self.assertRaises(ValueError):
                    authorize((replace(first, **change), second), grants)
            with self.assertRaises(ValueError):
                authorize((first, first), dict(grants, plans=[first.sha256] * 2))

    def test_executor_and_acceptance(self):
        plan = fixture()[0][0]
        counts = []
        raw = execute(plan, counts.append, lambda: False)
        self.assertEqual(counts, list(range(1, 17)))
        job = "e" * 32
        data = dict(job_id=job, plan_sha256=plan.sha256, result=raw)
        self.assertEqual(accept_result(plan, job, data, accept), raw)
        for bad in (dict(data, job_id="f" * 32), dict(data, plan_sha256="0" * 64),
                    dict(data, result=dict(raw, count=15)), dict(data, result=dict(raw, path="private"))):
            with self.assertRaises(ValueError):
                accept_result(plan, job, bad, accept)


class JournalTest(unittest.TestCase):
    def test_resume_queued_in_fifo_order(self):
        plans, grants = fixture()
        calls = []

        def run(plan, progress, cancelled):
            calls.append(plan)
            return execute(plan, progress, cancelled)

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "jobs.db"
            jid = initialize(path, plans, grants)
            journal = Journal(path, jid, plans, grants, run, accept)
            with patch.object(journal, "_work", return_value=None), journal.serve():
                for plan in reversed(plans):
                    journal.submit(secrets.token_hex(16), plan.request(jid))
            with journal.serve():
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    with journal.transaction() as db:
                        if db.execute("SELECT COUNT(*) FROM jobs WHERE state='completed'").fetchone()[0] == 2:
                            break
                    time.sleep(.01)
                else:
                    self.fail("queue did not drain")
            self.assertEqual(calls, list(reversed(plans)))

    def test_independent_bindings_and_rollback(self):
        plans, grants = fixture()
        key = secrets.token_hex(16)
        calls = []

        def run(plan, progress, cancelled):
            calls.append(plan)
            return execute(plan, progress, cancelled)

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "jobs.db"
            jid = initialize(path, plans, grants)
            snapshot = path.read_bytes()
            journal = Journal(path, jid, plans, grants, run, accept)
            a, b = [plan.request(jid) for plan in plans]
            with journal.serve():
                with ThreadPoolExecutor(4) as pool:
                    ids = {x["job_id"] for x in pool.map(lambda _: journal.submit(key, a), range(8))}
                self.assertEqual(len(ids), 1)
                job = ids.pop()
                deadline = time.monotonic() + 3
                while journal.read(job)["state"] != "completed":
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.01)
            with journal.serve():
                self.assertEqual(journal.submit(key, a)["job_id"], job)
                with self.assertRaises(Conflict):
                    journal.submit(key, b)
            path.write_bytes(snapshot)
            for data in (b, a):
                recovered = Journal(path, jid, plans, grants, run, accept)
                with self.assertRaises(RuntimeError), recovered.serve():
                    self.fail(str(recovered.submit(key, data)))
            self.assertEqual(calls, [plans[0]])

    def test_fault_between_commits(self):
        plans, grants = fixture()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "jobs.db"
            jid = initialize(path, plans, grants)
            journal = Journal(path, jid, plans, grants, execute, accept)
            with journal.serve():
                with journal.transaction() as db:
                    db.execute("CREATE TRIGGER fault BEFORE INSERT ON jobs BEGIN SELECT RAISE(FAIL,'fault'); END")
                with self.assertRaises(RuntimeError):
                    journal.submit("c" * 32, plans[0].request(jid))
            with self.assertRaises(RuntimeError), Journal(path, jid, plans, grants, execute, accept).serve():
                self.fail()

    def test_utf8_envelope(self):
        job, plan = "a" * 32, "b" * 64
        prefix = "ю🐈\n\""
        size = len(encode_result(job, plan, {"text": prefix}))
        value = prefix + "x" * (RESULT_LIMIT - size)
        self.assertEqual(len(encode_result(job, plan, {"text": value})), 61440)
        with self.assertRaises(ValueError):
            encode_result(job, plan, {"text": value + "!"})


class ServerTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "jobs.sqlite"
        self.token = secrets.token_hex(32)
        self.prepare("tag")

    def prepare(self, role):
        self.path = self.path.with_name(secrets.token_hex(8) + ".db")
        self.plans, self.grants = fixture(role)
        self.jid = initialize(self.path, self.plans, self.grants)
        self.data = self.plans[0].request(self.jid)
        self.key = secrets.token_hex(16)

    def client(self, executor=execute, acceptance=accept):
        from fastapi.testclient import TestClient
        from .app import create_app
        app = create_app(path=self.path, token=self.token, plans=self.plans, grants=self.grants,
                         journal_id=self.jid, executor=executor, acceptance=acceptance)
        return TestClient(app, headers={"Authorization": "Bearer " + self.token})

    def post(self, client, data=None, key=None):
        return client.post("/v1/jobs", json=self.data if data is None else data,
                           headers={"Idempotency-Key": key or self.key})

    def finish(self, client, url, expected="completed"):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            row = client.get(url).json()
            if row["state"] == expected:
                return row
            time.sleep(.01)
        self.fail(str(row))

    def test_roles(self):
        for role in PARTITIONS:
            self.prepare(role)
            with self.client() as c:
                self.assertEqual(c.get("/v1/health").json(), dict(protocol=PROTOCOL, ready=True,
                                 session_id=self.data["session_id"], journal_id=self.jid, generation=1))
                url = "/v1/jobs/" + self.post(c).json()["job_id"]
                self.assertEqual(self.finish(c, url)["completed"], 16)
                self.assertEqual(c.get(url + "/result").json()["result"], {"simulated": True, "count": 16})

    def test_lost_ack_and_conflict(self):
        calls = []

        def run(plan, progress, cancelled):
            calls.append(plan.sha256)
            return execute(plan, progress, cancelled)

        with self.client(run) as c:
            with ThreadPoolExecutor(4) as pool:
                ids = list(pool.map(lambda _: self.post(c).json()["job_id"], range(8)))
            self.assertEqual(len(set(ids)), 1)
            self.assertEqual(self.post(c, self.plans[1].request(self.jid)).status_code, 409)
            self.assertEqual(self.post(c, key="a" * 32).status_code, 409)
            self.finish(c, "/v1/jobs/" + ids[0])
        with self.client(run) as c:
            self.assertEqual(self.post(c).json()["job_id"], ids[0])
            self.assertEqual(c.get("/v1/jobs/" + ids[0] + "/result").status_code, 200)
        self.assertEqual(calls, [self.plans[0].sha256])

    def test_cancel(self):
        started = threading.Event()
        release = threading.Event()
        calls = []

        def run(plan, progress, cancelled):
            calls.append(plan)
            progress(1)
            started.set()
            release.wait(5)
            return execute(plan, progress, cancelled)

        with self.client(run) as c:
            try:
                url = "/v1/jobs/" + self.post(c).json()["job_id"]
                self.assertTrue(started.wait(3))
                self.assertEqual(c.get(url).json()["completed"], 1)
                next_job = self.post(c, self.plans[1].request(self.jid), "b" * 32).json()
                self.assertEqual(next_job["state"], "queued")
                self.assertEqual(c.post("/v1/jobs/" + next_job["job_id"] + "/cancel").json()["state"], "cancelled")
                self.assertEqual(c.post(url + "/cancel").json()["state"], "cancel_requested")
                self.assertEqual(c.get(url + "/result").status_code, 409)
            finally:
                release.set()
            self.assertEqual(self.finish(c, url, "cancelled")["completed"], 1)
        self.assertEqual(calls, [self.plans[0]])

    def test_crash_and_loss(self):
        journal = Journal(self.path, self.jid, self.plans, self.grants, execute, accept)
        with patch.object(journal, "_work", return_value=None), journal.serve():
            job = journal.submit(self.key, self.data)["job_id"]
            with journal.transaction() as db:
                journal._consume(job)
                db.execute("UPDATE jobs SET state='running',completed=2")
        with self.client() as c:
            self.assertEqual(self.post(c).json()["state"], "unknown")
            self.assertEqual(self.post(c, self.plans[1].request(self.jid), "c" * 32).status_code, 409)
            with self.assertRaises(sqlite3.OperationalError), self.client():
                self.fail()
        self.path.unlink()
        with self.assertRaises(FileNotFoundError), self.client():
            self.fail()
        with self.assertRaises(FileExistsError):
            initialize(self.path, self.plans, self.grants)
        binding_path(self.path).unlink()
        self.assertNotEqual(initialize(self.path, self.plans, self.grants), self.jid)
        with self.assertRaises(RuntimeError), self.client():
            self.fail()

    def test_rolled_back_queue_does_not_dispatch_twice(self):
        snapshot = self.path.read_bytes()
        calls = []

        def run(plan, progress, cancelled):
            calls.append(plan)
            return execute(plan, progress, cancelled)

        with self.client(run) as c:
            self.finish(c, "/v1/jobs/" + self.post(c).json()["job_id"])
        self.path.write_bytes(snapshot)
        with self.assertRaises(RuntimeError), self.client(run):
            self.fail()
        self.assertEqual(calls, [self.plans[0]])

    def test_actual_result_bytes(self):
        size = len(encode_result("0" * 32, "1" * 64, {"text": "Я"}))
        value = "Я" + "x" * (RESULT_LIMIT - size)
        with self.client(acceptance=lambda plan, raw: {"text": value}) as c:
            url = "/v1/jobs/" + self.post(c).json()["job_id"]
            self.finish(c, url)
            response = c.get(url + "/result")
            self.assertEqual(len(response.content), 61440)
            self.assertEqual(response.json()["result"]["text"], value)
            value += "!"
            url = "/v1/jobs/" + self.post(c, self.plans[1].request(self.jid), "e" * 32).json()["job_id"]
            self.finish(c, url, "failed")
            self.assertEqual(c.get(url + "/result").status_code, 409)

    def test_rejections_and_secrets(self):
        def run(*args):
            raise ValueError(self.token)

        with self.client(run) as c:
            self.assertEqual(c.get("/v1/health", headers={"Authorization": "Bearer wrong"}).status_code, 401)
            self.assertEqual(c.get("/v1/jobs/" + "f" * 32).status_code, 404)
            for changes in (dict(role="search"), dict(session_id="f" * 32), dict(generation=2),
                            dict(plan_sha256="0" * 64), dict(journal_id="f" * 32)):
                self.assertEqual(self.post(c, dict(self.data, **changes)).status_code, 403)
            for changes in (dict(role="pilot"), dict(generation=True), dict(path=self.token),
                            dict(generation=1.0), dict(plan_sha256="A" * 64)):
                r = self.post(c, dict(self.data, **changes))
                self.assertEqual(r.status_code, 400)
                self.assertNotIn(self.token, r.text)
            duplicate = json.dumps(self.data)[:-1] + ',"generation":1}'
            self.assertEqual(c.post("/v1/jobs", content=duplicate, headers={
                "Content-Type": "application/json", "Idempotency-Key": self.key}).status_code, 400)
            url = "/v1/jobs/" + self.post(c).json()["job_id"]
            self.finish(c, url, "failed")
            self.assertNotIn(self.token, c.get(url + "/result").text)
        self.assertNotIn(self.token.encode(), self.path.read_bytes())

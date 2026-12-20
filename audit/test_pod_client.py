"""Synthetic ledger and wire only. No live Manager, provider or OpenSSH."""

import io
import json
import sqlite3
import sys
import time
import unittest
from contextlib import closing, nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from Scripts.low_ram_monitor import LowRamMonitor
from dot_bridge.pod import pod_request
from manager.catalog import Catalog
from manager.pod_api import GuardLease, dispatch
from manager.pod_client import Denied, Plan, PodClient, Session, provision
from manager.pod_transport import Conflict, SSHTransport


SESSION = Session("pod-compute-v1", "a"*64, "b"*32, 1, "c"*32, "search",
                  100, 10, int(time.time()) + 600)
PLAN = Plan("d"*64, 90, "alice", "e"*32)


class Fake:
    node = SESSION.node
    ready = True
    lost_ack = False
    state = "running"
    digest = PLAN.plan_sha256

    def __init__(self):
        self.started = {}
        self.calls = []
        self.health = dict(**SESSION.identity(), ready=True, protocol=SESSION.protocol)

    def active(self, session):
        return self.ready

    def request(self, method, path, body=b"", key=""):
        self.calls.append((method, path))
        if path in ("/v1/health", "/v1/inputs/health"):
            return self.health
        job = "1"*32
        if path == "/v1/jobs":
            if self.started.setdefault(key, body) != body:
                raise Conflict
            if self.lost_ack:
                self.lost_ack = False
                raise OSError("private diagnostic")
        elif path == f"/v1/jobs/{job}/result":
            return dict(job_id=job, plan_sha256=self.digest, result={"private": "closed"})
        elif path.endswith("/cancel"):
            self.state = "cancel_requested"
        return dict(job_id=job, state=self.state, completed=2 if self.state == "completed" else 1,
                    total=2)


class Tests(unittest.TestCase):
    def setUp(self):
        LowRamMonitor().preflight()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "jobs.db"
        self.ref, = provision(self.path, SESSION, [PLAN])
        self.fake = Fake()

    def call(self, action, session=SESSION, grant="alice", run=PLAN.run):
        api = PodClient(self.path, session, self.fake, self.fake)
        with patch.object(api, "permission", return_value=nullcontext((run, PLAN.plan_sha256, ()))):
            return api.call(self.ref, action, grant=grant, run=run)

    def test_no_proof_no_submission(self):
        with self.assertRaises(Denied):
            PodClient(self.path, SESSION, self.fake, self.fake).call(
                self.ref, "submit", grant=PLAN.grant, run=PLAN.run)
        self.assertFalse(self.fake.calls)

    def test_ack_and_cache(self):
        with closing(sqlite3.connect(self.path)) as db:
            key, body = db.execute("SELECT request_key,body FROM jobs").fetchone()
        self.fake.lost_ack = True
        self.assertEqual(self.call("submit")["link"], "offline")
        self.assertEqual(self.call("submit")["completed"], 1)
        self.assertEqual(self.fake.started, {key: body})
        self.assertEqual(json.loads(body), dict(**SESSION.identity(), role="search",
                                               plan_sha256=PLAN.plan_sha256))
        self.fake.ready = False
        self.assertEqual(self.call("status")["state"], "running")
        self.fake.ready = True
        self.fake.state = "completed"
        self.call("status")
        result = self.call("result")
        self.assertEqual(result["result"], {"processed": 2})
        self.assertNotIn("closed", str(result))
        self.fake.ready = False
        self.assertEqual(self.call("result"), dict(result, link="cached"))

    def test_cancel(self):
        self.call("submit")
        self.assertEqual(self.call("cancel")["state"], "cancel_requested")
        self.fake.state = "cancelled"
        self.assertEqual(self.call("status")["state"], "cancelled")
        self.assertNotIn("result", self.call("result"))

    def test_restart_unknown_is_sticky(self):
        self.call("submit")
        self.call("cancel")
        self.fake.state = "unknown"
        status = self.call("status")
        self.assertEqual((status["state"], status["link"]), ("unknown", "blocked"))
        count = len(self.fake.calls)
        self.assertEqual(self.call("submit"), status)
        self.assertEqual(len(self.fake.calls), count)

    def test_queued_unknown_fences_entire_series(self):
        path = self.path.with_suffix(".series")
        refs = provision(path, SESSION, [replace(PLAN, cost=45),
                                       replace(PLAN, plan_sha256="0"*64, cost=45)])
        def call(index, action):
            api = PodClient(path, SESSION, self.fake, self.fake)
            with patch.object(api, "permission", return_value=nullcontext((PLAN.run, None, ()))):
                return api.call(refs[index], action, grant=PLAN.grant, run=PLAN.run)
        self.fake.state = "queued"
        self.assertEqual(call(0, "submit")["state"], "queued")
        self.fake.state = "unknown"
        status = call(0, "status")
        self.assertEqual((status["state"], status["link"]), ("unknown", "blocked"))
        with self.assertRaises(Denied):
            call(1, "submit")
        self.assertEqual(call(0, "submit"), status)
        self.assertEqual(self.fake.calls.count(("POST", "/v1/jobs")), 1)

    def test_running_unknown_and_cost_reservation(self):
        self.call("submit")
        self.fake.state = "unknown"
        self.assertEqual(self.call("status")["state"], "unknown")
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT cost FROM jobs").fetchone()[0], PLAN.cost)
            for cost in (91, 89):
                db.execute("UPDATE jobs SET cost=?", (cost,))
                db.commit()
                with self.assertRaises(Denied):
                    self.call("submit")

    def test_pin_and_ownership(self):
        for kwargs in (dict(grant="bob"), dict(run="f"*32), dict(grant="", run=""),
                       dict(session=replace(SESSION, generation=2)),
                       dict(session=replace(SESSION, role="evaluate"))):
            with self.assertRaises(Denied):
                self.call("submit", **kwargs)
        with self.assertRaises(Denied):
            provision(self.path.with_suffix(".new"), SESSION, [replace(PLAN, cost=91)])
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE jobs SET body=x'00'")
        with self.assertRaises(Denied):
            self.call("submit")
        self.assertFalse(self.fake.calls)

    def test_loss(self):
        self.fake.lost_ack = True
        self.call("submit")
        self.fake.health["journal_id"] = "0"*32
        self.assertEqual(self.call("submit")["link"], "blocked")
        self.assertEqual(self.fake.calls.count(("POST", "/v1/jobs")), 1)
        self.path.unlink()
        with self.assertRaises(sqlite3.OperationalError):
            self.call("submit")
        self.assertFalse(self.path.exists())

    def test_node(self):
        self.fake.node = "0"*64
        self.assertEqual(self.call("submit")["link"], "blocked")
        self.assertFalse(self.fake.calls)

    def test_not_ready_and_disconnect(self):
        self.fake.health["ready"] = False
        self.assertEqual(self.call("submit")["link"], "paused")
        self.assertFalse(self.fake.started)
        self.fake.health["ready"] = True
        self.call("submit")
        with patch.object(self.fake, "request", side_effect=OSError("private")):
            status = self.call("status")
        self.assertEqual(status["link"], "offline")
        self.assertEqual(status["completed"], 1)
        self.assertNotIn("private", str(status))

    def test_conflict(self):
        with closing(sqlite3.connect(self.path)) as db:
            key, = db.execute("SELECT request_key FROM jobs").fetchone()
        self.fake.started[key] = b"other"
        self.assertEqual(self.call("submit")["link"], "blocked")

    def test_wrong_result(self):
        self.fake.state = "completed"
        self.call("submit")
        self.fake.digest = "0"*64
        self.assertEqual(self.call("result")["link"], "blocked")

    def test_prepare_envelope_operator_only(self):
        session = replace(SESSION, role="prepare")
        path = self.path.with_suffix(".prepare")
        ref, = provision(path, session, [Plan(PLAN.plan_sha256, 50)])
        api = PodClient(path, session, self.fake, self.fake)
        self.fake.state = "completed"
        with patch.object(api, "permission", return_value=nullcontext(("", PLAN.plan_sha256, ()))):
            api.call(ref, "submit")
        api.call(ref, "result")
        self.assertEqual(api.preparation_envelope(ref), dict(
            job_id="1"*32, plan_sha256=PLAN.plan_sha256, result={"private": "closed"}))
        with self.assertRaises(Denied):
            api.call(ref, "result", grant=PLAN.grant, run=PLAN.run)
        with self.assertRaises(Denied):
            PodClient(path, SESSION, self.fake, self.fake).preparation_envelope(ref)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("UPDATE jobs SET digest=?", ("a"*32,))
        with self.assertRaises(Denied):
            api.preparation_envelope(ref)

    def test_access(self):
        catalog = Catalog(self.path.parent)
        with catalog.open(write=True) as db:
            db.execute("CREATE TABLE optimizer_api_runs (run TEXT PRIMARY KEY, grant_name TEXT, policy TEXT)")
            db.executemany("INSERT INTO optimizer_api_runs VALUES (?, ?, ?)", [
                (PLAN.run, PLAN.grant, "current"),
                ("f"*32, PLAN.grant, "other"),
                ("a"*32, "bob", "current"),
            ])
        access = Mock(catalog=catalog)
        access.grants = {name: {"pod_only": True, "split_id": "fixture"} for name in (PLAN.grant, "bob")}
        access._policy.return_value = "current"

        def run_access(db, name, run, surface, *, search):
            self.assertTrue(db.in_transaction)
            self.assertEqual(Path(db.execute("PRAGMA database_list").fetchone()[2]).resolve(), catalog.file)
            return name, Mock(split_id="fixture")

        access.run_access.side_effect = run_access
        client = PodClient(self.path, SESSION, self.fake, self.fake)
        with self.assertRaises(Denied):
            dispatch(access, "alice", self.ref, "submit", client)
        self.call("submit")
        with patch.object(catalog, "open", wraps=catalog.open) as opened:
            status = dispatch(access, PLAN.grant, self.ref, "status", client)
            opened.assert_called_once_with(write=False)
        self.assertEqual(status["state"], "running")
        access.run_access.assert_called_once_with(unittest.mock.ANY, PLAN.grant, PLAN.run, "api", search=True)
        calls = list(self.fake.calls)
        for name, policy, run in (("bob", "current", "a"*32), (PLAN.grant, "other", "f"*32)):
            access._policy.return_value = policy
            with self.assertRaises(Denied):
                dispatch(access, name, self.ref, "cancel", client)
            access.run_access.assert_called_with(unittest.mock.ANY, name, run, "api", search=True)
        access._policy.return_value = "current"
        access.run_access.side_effect = Denied
        with self.assertRaises(Denied):
            dispatch(access, "alice", self.ref, "cancel", client)
        self.assertEqual(self.fake.calls, calls)
        self.assertEqual(self.fake.state, "running")

    def test_dot(self):
        with patch("dot_bridge.pod.http.client.HTTPConnection") as conn, \
                patch.dict("os.environ", DOT_POD_GRANT_TOKEN="fixture", WDV3_MANAGER_PORT="8765"):
            response = conn.return_value.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = b'{"link":"paused"}'
            self.assertEqual(pod_request(self.ref, "submit"), {"link": "paused"})
            self.assertEqual(conn.return_value.request.call_args.args[:3],
                             ("POST", "/api/optimizer/pod/submit/" + self.ref, b"{}"))
            with self.assertRaises(ValueError):
                pod_request("../", "status")
            conn.assert_called_once_with("127.0.0.1", 8765, timeout=25)

    def test_lease(self):
        path = self.path.with_suffix(".lease")
        lease = GuardLease(path)
        self.assertFalse(lease.active(SESSION))
        path.write_text(json.dumps(dict(active=True, session=asdict(SESSION),
                                        until=int(time.time()) + 30)))
        self.assertTrue(lease.active(SESSION))
        self.assertFalse(lease.active(replace(SESSION, generation=2)))

    def test_transport(self):
        hosts = self.path.with_suffix(".hosts")
        hosts.write_text("test.invalid ssh-ed25519 AAAA\n")
        ssh = SSHTransport("test.invalid", "test", 22, 8000, self.path, hosts, "fake-token")
        args = ssh.command()
        self.assertIn("-oStrictHostKeyChecking=yes", args)
        self.assertIn("127.0.0.1:8000", args)
        self.assertFalse(set(args) & {"-L", "-R", "-D", "-g"})
        self.assertNotIn("fake-token", str(args) + repr(ssh))
        with patch("manager.pod_transport.subprocess.Popen") as popen:
            proc = popen.return_value.__enter__.return_value
            proc.stdin = io.BytesIO()
            proc.stdout = io.BytesIO(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
            self.assertEqual(ssh.request("POST", "/v1/jobs", b"{}", "1"*32), {})
            self.assertIn(b"Authorization: Bearer fake-token\r\n", proc.stdin.getvalue())
            self.assertIn(b"Idempotency-Key: " + b"1"*32, proc.stdin.getvalue())
        hosts.write_text("* ssh-ed25519 AAAA")
        with self.assertRaises(ValueError):
            _ = ssh.node

    def test_submit_budget_includes_environment_health_and_post(self):
        from manager.pod_transport import remaining, submit_budget
        with patch("manager.pod_transport.time.monotonic", side_effect=[100, 100, 109, 118, 121]), \
                submit_budget(SESSION):
            self.assertEqual([remaining(10) for _ in range(3)], [10, 10, 2])
            with self.assertRaises(TimeoutError):
                remaining(10)

    def test_elapsed_outer_budget_and_slow_popen_cannot_write(self):
        from manager.pod_transport import submit_budget
        ssh = SSHTransport("test.invalid", "test", 22, 8000, self.path, self.path, "fixture")
        with patch("manager.pod_transport.time.monotonic") as clock, \
                patch("manager.pod_transport.subprocess.Popen") as popen:
            clock.return_value = 100
            with submit_budget():
                clock.return_value = 121  # config/threadpool already spent the budget
                with submit_budget(SESSION), self.assertRaises(TimeoutError):
                    ssh.request("POST", "/v1/jobs", b"{}", "1"*32)
                popen.assert_not_called()
            proc = popen.return_value.__enter__.return_value
            proc.stdin = io.BytesIO()
            def slow(*args, **kwargs):
                clock.return_value += 11
                return popen.return_value
            popen.side_effect = slow
            with submit_budget(SESSION), self.assertRaises(TimeoutError):
                ssh.request("POST", "/v1/jobs", b"{}", "1"*32)
            self.assertEqual(proc.stdin.getvalue(), b"")
            proc.kill.assert_called_once()

    def test_unbound_precondition_is_not_missing_input_proof(self):
        from manager.pod_transport import InvalidResult
        ssh = SSHTransport("test.invalid", "test", 22, 8000, self.path, self.path, "fixture")
        with patch("manager.pod_transport.subprocess.Popen") as popen:
            proc = popen.return_value.__enter__.return_value
            proc.stdin = io.BytesIO()
            raw = json.dumps(dict(not_submitted="0"*64)).encode()
            proc.stdout = io.BytesIO(f"HTTP/1.1 412 Precondition Failed\r\nContent-Length: {len(raw)}\r\n\r\n".encode()+raw)
            with self.assertRaises(InvalidResult):
                ssh.request("POST", "/v1/jobs", json.dumps(dict(**SESSION.identity(),
                            plan_sha256=PLAN.plan_sha256)).encode(), "a"*32)

    def test_limit_counts_utf8_envelope_before_parsing(self):
        from manager.pod_transport import InvalidResult

        ssh = SSHTransport("test.invalid", "test", 22, 8000, self.path, self.path, "fixture")
        envelope = dict(job_id="1" * 32, plan_sha256=PLAN.plan_sha256, result={"text": "я"})
        raw = json.dumps(envelope, ensure_ascii=False).encode("utf-8").ljust(61440)
        path = "/v1/jobs/" + envelope["job_id"] + "/result"
        with patch("manager.pod_transport.subprocess.Popen") as popen:
            proc = popen.return_value.__enter__.return_value
            proc.stdin = io.BytesIO()
            for data in (raw, raw + b" "):
                header = f"HTTP/1.1 200 OK\r\nContent-Length: {len(data)}\r\n\r\n"
                proc.stdout = io.BytesIO(header.encode() + data)
                if data == raw:
                    self.assertEqual(ssh.request("GET", path), envelope)
                else:
                    with self.assertRaises(InvalidResult):
                        ssh.request("GET", path)


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        for name in ("test_transport", "test_lease"):
            start = time.perf_counter()
            Tests(name).debug()
            print(name, round((time.perf_counter() - start) * 1000, 2), "ms incl. fixture")
    else:
        unittest.main()

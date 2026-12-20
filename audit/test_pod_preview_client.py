"""Synthetic operator journal and in-memory HTTP only."""
from contextlib import closing, contextmanager, nullcontext
from dataclasses import replace
from hashlib import sha256
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
import socket
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from manager.pod_api import Approval
from manager.pod_client import Denied, Plan, PodClient, Session, provision
from manager.pod_loopback import LoopbackTransport, _validate
from manager.pod_preview_client import MAX_PACKAGE, PreviewPermit, receive
from manager.pod_transport import HTTPProtocol, _deadline, remaining


TOKEN = "a" * 64
BEARER = "b" * 64
BODY = b"x" * (64 * 1024 + 7)
MEDIA = "Content-Type: application/octet-stream\r\n"


class MemoryHTTP(HTTPProtocol):
    token = BEARER
    node = "c" * 64
    status = 200
    headers = MEDIA + f"Content-Length: {len(BODY)}\r\n"
    body = BODY

    def __init__(self, *, environment_body=b"{}"):
        self.environment_body = environment_body
        self.calls = []
        self.reads = []
        self.after_read = lambda: None
        self.environment_seconds = []

    @contextmanager
    def response(self, method, path, headers, blocks, size, seconds):
        self.calls.append((method, path, headers, blocks, size, seconds))
        if (method, path) == ("POST", "/v1/environment"):
            self.environment_seconds.append(remaining(seconds))
            body = self.environment_body
            wire = (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
        else:
            wire = f"HTTP/1.1 {self.status} test\r\n{self.headers}\r\n".encode("ascii") + self.body
        sock = Mock()
        sock.makefile.return_value = BytesIO(wire)
        with HTTPResponse(sock) as reply:
            reply.begin()
            read = reply.read

            def tracked(n):
                self.reads.append(n)
                block = read(n)
                self.after_read()
                return block

            reply.read = tracked
            yield reply


class PreviewClient(unittest.TestCase):
    def setUp(self):
        self.clock = self.enterContext(patch("manager.pod_preview_client.time"))
        self.enterContext(patch("manager.pod_transport.time", self.clock))
        self.enterContext(patch("manager.pod_loopback.time", self.clock))
        self.clock.time.return_value = 100
        self.clock.monotonic.return_value = 20
        self.path = Path(self.enterContext(TemporaryDirectory())) / "operator.db"
        self.http = MemoryHTTP()
        self.lease = Mock()
        self.lease.active.return_value = True
        session = Session("pod-compute-v1", self.http.node, "1" * 32, 1, "2" * 32,
                          "search", 100, 10, 110)
        plan = Plan("3" * 64, 5, "owner", "4" * 32)
        other = replace(plan, plan_sha256="7" * 64)
        ref, second = provision(self.path, session, [plan, other])
        job = "5" * 32
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE jobs SET sent=1, remote=?, state='completed' WHERE ref=?", (job, ref))
            db.execute("UPDATE jobs SET sent=1, remote=?, state='completed' WHERE ref=?", ("6" * 32, second))
        self.approval = Approval(None, None, (), {})
        self.client = PodClient(self.path, session, self.lease, self.http, approval=self.approval)
        self.permit = PreviewPermit(session, ref, plan.grant, plan.run, job, plan.plan_sha256,
                                     sha256(TOKEN.encode()).hexdigest(), len(BODY), 24)
        self.second = replace(self.permit, ref=second, job="6" * 32, plan_sha256=other.plan_sha256)
        # Exercise PodClient.permission and the real ledger; replace only the
        # catalog/live-environment boundary, which would otherwise probe a node.
        plans = {ref: plan, second: other}
        self.approve = self.enterContext(patch.object(Approval, "check"))
        self.approve.side_effect = lambda client, ref, owner, run: nullcontext(
            (plans[ref].run, SimpleNamespace(sha256=plans[ref].plan_sha256), (object(),)))

    def rejected(self, token=TOKEN, **changes):
        with self.assertRaises(Denied) as error:
            receive(self.client, replace(self.permit, **changes), token=token)
        self.assertIsNone(error.exception.__context__)
        for secret in (token, BEARER):
            self.assertNotIn(secret, repr(error.exception))

    def test_exact_request_and_durable_single_use(self):
        self.assertEqual(receive(self.client, self.permit, token=TOKEN), BODY)
        self.assertEqual(self.http.calls, [
            ("GET", f"/v1/jobs/{self.permit.job}/report-preview",
             f"X-WDV3-Preview: {TOKEN}\r\n", (), 0, 4)])
        self.assertEqual(self.http.reads, [65536, 7, 1])
        self.approve.assert_called_once_with(self.client, self.permit.ref, "owner", self.permit.run)
        self.client = PodClient(self.path, self.client.session, self.lease, self.http, approval=self.approval)
        self.rejected()
        self.approve.assert_called_once()
        self.assertEqual(len(self.http.calls), 1)

    def test_token_cannot_cross_jobs(self):
        receive(self.client, self.permit, token=TOKEN)
        self.permit = self.second
        self.rejected()
        self.approve.assert_called_once()
        fresh = "e" * 64
        permit = replace(self.second, token_sha256=sha256(fresh.encode()).hexdigest())
        self.assertEqual(receive(self.client, permit, token=fresh), BODY)
        self.assertEqual(len(self.http.calls), 2)

    def test_permission_before_claim(self):
        normal = self.approve.side_effect
        self.approve.side_effect = Denied
        self.rejected()
        self.approve.side_effect = None
        for run, plan in (("9" * 32, self.permit.plan_sha256), (self.permit.run, "9" * 64)):
            self.approve.return_value = nullcontext((run, SimpleNamespace(sha256=plan), (object(),)))
            self.rejected()
        self.assertFalse(self.http.calls)
        self.approve.side_effect = normal
        self.assertEqual(receive(self.client, self.permit, token=TOKEN), BODY)

    def permission_with_probe(self, elapsed):
        normal = self.approve.side_effect

        def probe(client, ref, owner, run):
            headers = "Content-Type: application/json\r\nContent-Length: 2\r\n"
            client.transport._exchange("POST", "/v1/environment", headers, (b"{}",), 2, 10)
            self.clock.monotonic.return_value += elapsed
            self.clock.time.return_value += elapsed
            return normal(client, ref, owner, run)

        self.approve.side_effect = probe

    def test_permission_spends_shared_budget(self):
        self.addCleanup(_deadline.reset, _deadline.set(23))
        self.permission_with_probe(2)
        self.assertEqual(receive(self.client, self.permit, token=TOKEN), BODY)
        self.assertEqual(self.http.environment_seconds, [3])
        self.assertEqual([(c[0], c[1]) for c in self.http.calls], [
            ("POST", "/v1/environment"), ("GET", f"/v1/jobs/{self.permit.job}/report-preview")])
        self.assertEqual(self.http.calls[1][-1], 1)
        self.assertEqual(_deadline.get(), 23)

    def test_permission_exhaustion_restores_outer_deadline_without_claim(self):
        self.addCleanup(_deadline.reset, _deadline.set(29))
        self.permission_with_probe(4)
        self.rejected()
        self.assertEqual(self.http.environment_seconds, [4])
        self.assertEqual([c[:2] for c in self.http.calls], [("POST", "/v1/environment")])
        self.assertEqual(_deadline.get(), 29)
        # A renewed cutoff alone must suffice for the same job and token.
        renewed = replace(self.permit, deadline=29)
        self.assertEqual(receive(self.client, renewed, token=TOKEN), BODY)
        self.assertEqual([c[0] for c in self.http.calls], ["POST", "POST", "GET"])
        self.assertEqual(self.http.calls[-1][-1], 1)

    def test_ledger_rechecked_after_permission(self):
        normal = self.approve.side_effect

        def revoke(*args):
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("UPDATE jobs SET blocked=1 WHERE ref=?", (self.permit.ref,))
            return normal(*args)

        self.approve.side_effect = revoke
        self.rejected()
        self.approve.assert_called_once()
        self.assertFalse(self.http.calls)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE jobs SET blocked=0 WHERE ref=?", (self.permit.ref,))
        self.approve.side_effect = normal
        self.assertEqual(receive(self.client, self.permit, token=TOKEN), BODY)

    def test_substitution_before_io(self):
        for changes in (dict(job="6" * 32), dict(plan_sha256="7" * 64), dict(owner="other"),
                        dict(run="8" * 32), dict(ref="9" * 32), dict(token="d" * 64),
                        dict(token=BEARER, token_sha256=sha256(BEARER.encode()).hexdigest()),
                        dict(session=replace(self.client.session, generation=2))):
            self.rejected(**changes)
        injected = TOKEN + "\r\nX-Test: value"
        self.rejected(injected, token_sha256=sha256(injected.encode()).hexdigest())
        self.http.token = TOKEN.upper()
        self.rejected()
        self.http.token = BEARER
        self.http.node = "0" * 64
        self.rejected()
        self.approve.assert_not_called()
        self.assertFalse(self.http.calls)

    def test_loopback_preview_wire_only(self):
        path = f"/v1/jobs/{self.permit.job}/report-preview"
        header = f"X-WDV3-Preview: {TOKEN}\r\n"
        _validate("GET", path, header, 0, bearer=BEARER)
        for method, target, headers, size in (
                ("POST", path, header, 0), ("GET", path, header, 1),
                ("GET", path.replace(self.permit.job, "f" * 31), header, 0),
                ("GET", path + "?x", header, 0), ("GET", path, "", 0),
                ("GET", path, header * 2, 0), ("GET", path, header.rstrip(), 0),
                ("GET", path, header + "Content-Length: 0\r\n", 0),
                ("GET", path, header.replace(TOKEN, TOKEN[:-1]), 0),
                ("GET", path, header.replace(TOKEN, "g" * 64), 0)):
            with self.assertRaises(ValueError):
                _validate(method, target, headers, size)
        with self.assertRaises(ValueError):
            _validate("GET", path, header, 0, blocks=(b"x",))
        with self.assertRaises(ValueError):
            _validate("GET", path, header, 0, bearer=TOKEN.upper())
        with self.assertRaises(ValueError):
            self.http.request("GET", path)
        self.assertFalse(self.http.calls)

    def test_search_rejects_loopback_before_probe_or_claim(self):
        verify = Mock()
        self.client.transport = LoopbackTransport(port=8181, token=BEARER, node=self.http.node,
                                                  verify=verify)
        with patch("manager.pod_loopback.http.client.HTTPConnection") as connection:
            self.rejected()
            connection.assert_not_called()
        verify.assert_not_called()
        self.approve.assert_not_called()
        self.client.transport = self.http
        self.assertEqual(receive(self.client, self.permit, token=TOKEN), BODY)

    def swap_to_loopback(self, session):
        self.client.transport = LoopbackTransport(port=8181, token=BEARER, node=session.node,
                                                  verify=Mock())
        return True

    def test_lease_swaps_to_loopback_before_claim(self):
        normal = self.approve.side_effect
        swap = Mock(side_effect=self.swap_to_loopback)

        def arm_swap(*args):
            self.lease.active.side_effect = swap
            return normal(*args)

        self.approve.side_effect = arm_swap
        self.rejected()
        self.approve.assert_called_once()
        swap.assert_called_once_with(self.permit.session)
        self.assertFalse(self.http.calls)
        self.client.transport = self.http
        self.lease.active.side_effect = None
        self.approve.side_effect = normal
        self.assertEqual(receive(self.client, self.permit, token=TOKEN), BODY)

    def test_last_lease_callback_swaps_to_loopback_after_download(self):
        normal = self.approve.side_effect
        swap = Mock(side_effect=self.swap_to_loopback)

        @contextmanager
        def arm_on_exit(*args):
            with normal(*args) as permission:
                yield permission
            self.lease.active.side_effect = swap

        self.approve.side_effect = arm_on_exit
        self.rejected()
        swap.assert_called_once_with(self.permit.session)
        self.assertEqual(self.http.reads, [65536, 7, 1])
        self.client.transport = self.http
        self.lease.active.side_effect = None
        self.approve.side_effect = normal
        self.rejected()
        self.assertEqual(len(self.http.calls), 1)

    def test_loopback_stall_before_response_headers(self):
        transport = LoopbackTransport(port=8181, token=BEARER, node=self.http.node, verify=Mock())
        conn = self.enterContext(patch("manager.pod_loopback.http.client.HTTPConnection")).return_value
        interrupted = Event()
        conn.sock.shutdown.side_effect = lambda how: interrupted.set()

        def stall():
            interrupted.wait(1)
            raise TimeoutError

        conn.getresponse.side_effect = stall
        path = f"/v1/jobs/{self.permit.job}/report-preview"
        header = f"X-WDV3-Preview: {TOKEN}\r\n"
        with self.assertRaises(TimeoutError), transport.response("GET", path, header, (), 0, 0.05):
            self.fail("unexpected response headers")
        conn.getresponse.assert_called_once()
        self.assertTrue(interrupted.is_set())
        conn.sock.shutdown.assert_called_once_with(socket.SHUT_RDWR)
        conn.putheader.assert_has_calls([call("Authorization", "Bearer " + BEARER),
                                        call("Connection", "close"), call("X-WDV3-Preview", TOKEN)])
        conn.send.assert_not_called()
        conn.close.assert_called_once()

    def test_limits_and_session(self):
        for maximum in (0, True, MAX_PACKAGE + 1):
            with self.assertRaises(Denied):
                replace(self.permit, maximum=maximum)
        self.rejected(deadline=20)
        self.lease.active.return_value = False
        self.rejected()
        self.lease.active.return_value = True
        self.clock.time.return_value = 110
        self.rejected()
        self.assertFalse(self.http.calls)

    def test_revoke_after_first_block(self):
        self.http.after_read = lambda: setattr(self.lease.active, "return_value", False)
        self.rejected()
        self.assertEqual(self.http.reads, [65536])

    def test_deadline_after_last_block(self):
        def expire():
            if len(self.http.reads) == 2:
                self.clock.monotonic.return_value = 24

        self.http.after_read = expire
        self.rejected()
        self.assertEqual(self.http.reads, [65536, 7])

    def test_truncation_consumes_attempt(self):
        self.http.body = BODY[:-1]
        self.rejected()
        self.rejected()
        self.assertEqual(len(self.http.calls), 1)

    def test_over_approved_limit(self):
        self.rejected(maximum=len(BODY) - 1)
        self.assertFalse(self.http.reads)

    def test_secret_in_transport_failure(self):
        self.http.after_read = Mock(side_effect=OSError(TOKEN + BEARER))
        self.rejected()
        self.assertNotIn(TOKEN, repr(self.permit))
        self.assertNotIn(BEARER, repr(self.permit))

    def test_invalid_framing_before_body(self):
        from manager.pod_preview_client import _body

        length = f"Content-Length: {len(BODY)}\r\n"
        for status, headers in (
                (302, MEDIA + length), (206, MEDIA + length), (200, length), (200, MEDIA),
                (200, MEDIA + MEDIA + length), (200, MEDIA + length * 2),
                (200, MEDIA + "Content-Length: +1\r\n"), (200, MEDIA + "Content-Length: 0\r\n"),
                (200, MEDIA + length + "Transfer-Encoding: chunked\r\n"),
                (200, MEDIA + length + "Content-Encoding: gzip\r\n")):
            with self.subTest(status=status, headers=headers):
                self.http.status, self.http.headers = status, headers
                with self.http.response("GET", "/", "", (), 0, 1) as response:
                    with self.assertRaises(Denied):
                        _body(response, MAX_PACKAGE, lambda: None)
                self.assertFalse(self.http.reads)

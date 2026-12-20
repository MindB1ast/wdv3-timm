"""Synthetic traffic only, on a private ephemeral IPv4 loopback listener."""

import http.client
import json
import socket
import threading
import time
import unittest
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import Mock, patch

from manager.pod_loopback import LoopbackTransport
from manager.pod_transport import (CHUNK, INPUT_BYTES, RESULT_BYTES, Conflict, InputsMissing,
                                   InvalidResult, SSHTransport)
from wdv3_server.contract import digest


JOB = "a" * 32
PLAN = "b" * 64
KEY = "c" * 32
ARCHIVE = f"/v1/jobs/{JOB}/archive"
HEADERS = (f"X-Journal-Id: {JOB}\r\nX-Archive-Offset: 0\r\n"
           f"X-Archive-SHA256: {'d' * 64}\r\nX-Plan-SHA256: {PLAN}\r\n")


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def handle(self):
        self.connection.settimeout(2)
        try:
            super().handle()
        finally:
            self.server.first_lines.append(getattr(self, "raw_requestline", None))
            self.server.finished.set()

    def do_GET(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.server.requests.append((self.command, self.path, self.headers, body))
        if self.headers.get("Authorization") != "Bearer " + self.server.token:
            status, data = 401, b""
        else:
            status, data = self.server.reply
        if status == 412:
            proof = digest([JOB, PLAN, KEY, self.headers["X-Input-Probe"]])
            data = json.dumps({"not_submitted": proof}).encode()
        self.send_response(status)
        if status == 302:
            self.send_header("Location", "/v1/health")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_POST = do_PUT = do_GET


class Loopback(unittest.TestCase):
    def setUp(self):
        server = self.server = self.enterContext(HTTPServer(("127.0.0.1", 0), _Handler))
        server.token = "synthetic-token"
        server.requests = []
        server.first_lines = []
        server.finished = threading.Event()
        server.reply = 200, b'{"ready":true}'
        worker = threading.Thread(target=server.serve_forever, args=(0.01,))
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        self.verify = Mock(return_value=None)
        self.client = LoopbackTransport(port=server.server_port, token=server.token,
                                        node=PLAN, verify=self.verify)

    def test_owner_checks_bracket_connect_and_fail_closed(self):
        events = []
        connect = http.client.HTTPConnection.connect

        def opened(conn):
            connect(conn)
            events.append((conn.host, conn.port))

        def verify(sock=None, *, deadline):
            events.append("verify")
            if len(events) == 3:
                self.assertEqual(sock.getpeername(), self.server.server_address)
                raise PermissionError

        with patch.object(http.client.HTTPConnection, "connect", opened):
            with self.assertRaises(PermissionError):
                replace(self.client, verify=Mock(side_effect=PermissionError)).request("GET", "/v1/health")
            self.assertEqual(events, [])
            with self.assertRaises(PermissionError):
                replace(self.client, verify=verify).request("POST", "/v1/jobs", b"private", KEY)
        self.assertEqual(events, ["verify", ("127.0.0.1", self.server.server_port), "verify"])
        self.assertTrue(self.server.finished.wait(2))
        self.assertEqual(self.server.first_lines, [b""])

    def test_valid_listener_but_foreign_established_peer_receives_nothing(self):
        foreign = self.enterContext(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
        foreign.bind(("127.0.0.1", 0))
        foreign.listen()
        foreign.settimeout(2)
        pairs = []

        def diverted(conn):
            self.assertEqual((conn.host, conn.port), self.server.server_address)
            conn.sock = socket.create_connection(foreign.getsockname(), timeout=2)

        def verify(sock=None, *, deadline):
            self.assertEqual(self.server.socket.getsockname(), ("127.0.0.1", self.client.port))
            if sock is not None:
                pairs.append((sock.getsockname(), sock.getpeername()))
                if sock.getpeername() != self.server.server_address:
                    raise PermissionError

        with patch.object(http.client.HTTPConnection, "connect", diverted):
            with self.assertRaises(PermissionError):
                replace(self.client, verify=verify).request("POST", "/v1/jobs", b"private", KEY)
        peer, address = foreign.accept()
        with peer:
            peer.settimeout(2)
            self.assertEqual(pairs, [(address, peer.getsockname())])
            self.assertEqual(peer.recv(1), b"")
        self.assertEqual(self.server.requests, [])

    def test_protocol_and_authorization(self):
        self.assertNotIn(self.server.token, repr(self.client))
        for name in ("request", "put", "_exchange"):
            self.assertIs(getattr(LoopbackTransport, name), getattr(SSHTransport, name))
        self.assertEqual(self.client.request("GET", "/v1/health"), {"ready": True})
        self.assertEqual(self.verify.call_count, 2)
        with self.assertRaises(OSError):
            replace(self.client, token="old").request("GET", "/v1/health")
        self.server.reply = 302, b""
        with self.assertRaises(OSError):
            self.client.request("GET", "/v1/health")
        self.assertEqual(len(self.server.requests), 3)
        self.server.reply = 409, b""
        with self.assertRaises(Conflict):
            self.client._exchange("GET", f"/v1/jobs/{JOB}/first-caption", "", (), 0, 10)
        self.server.reply = 412, b""
        body = json.dumps(dict(journal_id=JOB, plan_sha256=PLAN)).encode()
        for method, path in (("GET", "/v1/inputs/health"), ("POST", "/v1/jobs")):
            with self.assertRaises(InputsMissing):
                self.client.request(method, path, body, KEY)
            _, _, headers, sent = self.server.requests[-1]
            self.assertEqual(headers["Idempotency-Key"], KEY)
            self.assertEqual(sent, body if method == "POST" else b"")
        self.server.reply = 200, b"x" * (RESULT_BYTES + 1)
        with self.assertRaises(InvalidResult):
            self.client.request("GET", f"/v1/jobs/{JOB}/result")

    def test_expired_listener_check_prevents_connect(self):
        with patch("manager.pod_loopback.time") as clock, patch.object(http.client.HTTPConnection, "connect") as connect:
            clock.monotonic.return_value = 100

            def verify(*, deadline):
                self.assertEqual(deadline, 110)
                clock.monotonic.return_value = 111

            with self.assertRaises(TimeoutError):
                replace(self.client, verify=verify).request("GET", "/v1/health")
            connect.assert_not_called()

    def test_deadline_includes_second_owner_check(self):
        with patch("manager.pod_loopback.time") as clock:
            clock.monotonic.return_value = 100

            def verify(sock=None, *, deadline):
                self.assertEqual(deadline, 110)
                clock.monotonic.return_value = 104 if sock is None else 111

            self.verify.side_effect = verify
            with self.assertRaises(TimeoutError):
                self.client.request("GET", "/v1/health")
        self.assertTrue(self.server.finished.wait(2))
        self.assertEqual(self.server.first_lines, [b""])

    def test_late_iterator_block_is_not_sent(self):
        with patch("manager.pod_loopback.time") as clock, patch.object(http.client.HTTPConnection, "send") as send:
            clock.monotonic.return_value = 100

            def blocks():
                yield b"a"
                clock.monotonic.return_value = 111
                yield b"b"

            headers = f"Content-Type: application/octet-stream\r\nContent-Length: 2\r\nX-Plan-SHA256: {PLAN}\r\n"
            with self.assertRaises(TimeoutError):
                with self.client.response("PUT", "/v1/inputs/" + JOB, headers, blocks(), 2, 10):
                    self.fail("Unexpected response")
            self.assertEqual([call.args[0] for call in send.call_args_list[1:]], [b"a"])

    def test_streams_upload_and_archive(self):
        self.server.reply = 204, b""
        data = b"x" * CHUNK + b"tail"
        self.client.put(JOB, PLAN, len(data), iter((data[:CHUNK], data[CHUNK:])), time.monotonic() + 5)
        method, path, headers, body = self.server.requests[-1]
        self.assertEqual((method, path, headers["X-Plan-SHA256"], body),
                         ("PUT", "/v1/inputs/" + JOB, PLAN, data))
        self.server.reply = 200, data
        with self.client.response("GET", ARCHIVE, HEADERS, (), 0, 5) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.getheader("Content-Length"), str(len(data)))
            for size in (-1, CHUNK + 65):
                with self.assertRaises(ValueError):
                    response.read(size)
            self.assertEqual(response.read(CHUNK), data[:CHUNK])
            self.assertEqual(response.length, 4)
            self.assertEqual(response.read(4), b"tail")
            self.assertEqual(response.read(1), b"")

    def test_invalid_wire_forms_rejected_before_connect(self):
        for changes in (dict(port=True), dict(port=65536), dict(token=""), dict(token="a\r\nX: b"),
                        dict(node=""), dict(verify=None)):
            with self.assertRaises(ValueError):
                replace(self.client, **changes)
        for path, headers, seconds in (
                ("http://127.0.0.1" + ARCHIVE, HEADERS, 1), (ARCHIVE + "?x", HEADERS, 1),
                (ARCHIVE, HEADERS + "Host: other\r\n", 1), (ARCHIVE, HEADERS.replace("\r", ""), 1),
                (ARCHIVE, HEADERS.replace(": 0", ": -1"), 1), (ARCHIVE, HEADERS, float("nan")),
                (ARCHIVE, HEADERS, 0), (ARCHIVE, HEADERS, 61)):
            with self.assertRaises((ValueError, TimeoutError)):
                with self.client.response("GET", path, headers, (), 0, seconds):
                    self.fail("Unexpected response")
        for deadline in (time.monotonic() - 1, float("nan"), float("inf")):
            with self.assertRaises((ValueError, TimeoutError)):
                self.client.put(JOB, PLAN, 1, (), deadline)
        with self.assertRaises(ValueError):
            self.client.put(JOB, PLAN, INPUT_BYTES + 1, (), time.monotonic() + 2)
        self.verify.assert_not_called()

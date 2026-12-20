"""Offline tests for dot_bridge.webhooks (task 5.2).

Every network seam is faked: resolver, dialer and TLS wrap are injected, and
the dialer returns an in-memory socket. No real callback, secret, DNS or
socket connection is used.
"""

import base64
import hashlib
import hmac
import json
import socket
import ssl
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dot_bridge.webhooks import WebhookError, deliver_event, verify_callback

PUBLIC_IP = "93.184.216.34"
URL = "https://receiver.example.com:8443/callback?x=1"


def make_secret(raw: bytes) -> str:
    return "whsec_" + base64.b64encode(raw).decode("ascii")


SECRET = make_secret(bytes(range(32)))
PREVIOUS_SECRET = make_secret(bytes(range(32, 64)))
EVENT_BODY = b'{"eventId":"evt_1","name":"task.created","data":{"task_id":"t1"}}'


def expected_signature(secret: str, message_id: str, timestamp: str, body: bytes) -> str:
    key = base64.b64decode(secret[len("whsec_") :], validate=True)
    signed = f"{message_id}.{timestamp}.".encode("utf-8") + body
    return "v1," + base64.b64encode(hmac.digest(key, signed, hashlib.sha256)).decode("ascii")


class FakeSocket:
    """In-memory socket: records what was sent, serves a canned response."""

    def __init__(self, response=b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n", handler=None):
        self._response = response
        self._handler = handler
        self._computed = False
        self._pos = 0
        self.sent = bytearray()
        self.timeouts = []
        self.closed = False

    def settimeout(self, value):
        self.timeouts.append(value)

    def sendall(self, data):
        self.sent.extend(data)

    def recv(self, count):
        if self._handler is not None and not self._computed:
            self._response = self._handler(bytes(self.sent))
            self._computed = True
        if self._pos >= len(self._response):
            return b""
        chunk = self._response[self._pos : self._pos + count]
        self._pos += len(chunk)
        return chunk

    def close(self):
        self.closed = True


def parse_request(raw: bytes):
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode("iso-8859-1").split("\r\n")
    headers = {}
    for line in lines[1:]:
        name, _, value = line.partition(":")
        headers[name.strip().lower()] = value.strip()
    return lines[0], headers, body


def echo_challenge(sent: bytes) -> bytes:
    _, _, body = parse_request(sent)
    challenge = json.loads(body)["challenge"]
    payload = json.dumps({"challenge": challenge}).encode("ascii")
    return (
        f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n\r\n"
    ).encode("ascii") + payload


class FakeTransport:
    def __init__(self, sock=None, ips=(PUBLIC_IP,)):
        self.sock = sock or FakeSocket(handler=echo_challenge)
        self.ips = list(ips)
        self.resolved = []
        self.dialed = []
        self.tls_hosts = []

    def resolver(self, host, port):
        self.resolved.append((host, port))
        return list(self.ips)

    def dialer(self, ip, port, timeout):
        self.dialed.append((ip, port, timeout))
        return self.sock

    def tls_wrap(self, sock, hostname, timeout):
        self.tls_hosts.append(hostname)
        return sock

    def kwargs(self):
        return {"resolver": self.resolver, "dialer": self.dialer, "tls_wrap": self.tls_wrap}


class WebhookTransportTest(unittest.TestCase):
    def assert_reason(self, reason, func, *args, **kwargs):
        with self.assertRaises(WebhookError) as caught:
            func(*args, **kwargs)
        self.assertEqual(caught.exception.reason, reason)
        return caught.exception

    # -- verification success path ------------------------------------------

    def test_verify_success_sends_signed_single_use_challenge_to_validated_ip(self):
        fake = FakeTransport()
        verify_callback(URL, SECRET, **fake.kwargs())
        self.assertEqual(fake.resolved, [("receiver.example.com", 8443)])
        # Dialled the validated IP, never the hostname (anti-rebinding).
        self.assertEqual(fake.dialed[0][0], PUBLIC_IP)
        self.assertEqual(fake.dialed[0][1], 8443)
        self.assertGreater(fake.dialed[0][2], 0)
        self.assertLessEqual(fake.dialed[0][2], 10.0)
        self.assertEqual(fake.tls_hosts, ["receiver.example.com"])
        request_line, headers, body = parse_request(bytes(fake.sock.sent))
        self.assertEqual(request_line, "POST /callback?x=1 HTTP/1.1")
        self.assertEqual(headers["host"], "receiver.example.com:8443")
        payload = json.loads(body)
        self.assertEqual(payload["type"], "verification")
        self.assertGreaterEqual(len(payload["challenge"]), 32)
        self.assertTrue(headers["webhook-id"].startswith("msg_verification_"))
        self.assertTrue(headers["webhook-timestamp"].isdigit())
        self.assertEqual(
            headers["webhook-signature"],
            expected_signature(SECRET, headers["webhook-id"], headers["webhook-timestamp"], body),
        )
        self.assertTrue(fake.sock.closed)

    def test_verify_challenges_and_ids_are_fresh_each_call(self):
        seen = []
        for _ in range(2):
            fake = FakeTransport()
            verify_callback(URL, SECRET, **fake.kwargs())
            _, headers, body = parse_request(bytes(fake.sock.sent))
            seen.append((headers["webhook-id"], json.loads(body)["challenge"]))
        self.assertNotEqual(seen[0][0], seen[1][0])
        self.assertNotEqual(seen[0][1], seen[1][1])

    def test_verify_chunked_response(self):
        challenge_holder = {}

        def handler(sent):
            _, _, body = parse_request(sent)
            challenge = json.loads(body)["challenge"]
            challenge_holder["value"] = challenge
            payload = json.dumps({"challenge": challenge}).encode("ascii")
            chunk = f"{len(payload):x}".encode("ascii")
            return (
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
                + chunk + b"\r\n" + payload + b"\r\n0\r\n\r\n"
            )

        fake = FakeTransport(FakeSocket(handler=handler))
        verify_callback(URL, SECRET, **fake.kwargs())
        self.assertIn("value", challenge_holder)

    def test_verify_accepts_secret_length_boundaries(self):
        for size in (24, 64):
            fake = FakeTransport()
            verify_callback(URL, make_secret(b"k" * size), **fake.kwargs())

    # -- verification failures ----------------------------------------------

    def test_verify_challenge_mismatch_is_categorized_and_leak_free(self):
        wrong = FakeSocket(
            response=b'HTTP/1.1 200 OK\r\nContent-Length: 25\r\n\r\n{"challenge":"nope-nope"}'
        )
        fake = FakeTransport(wrong)
        exc = self.assert_reason("challenge_failed", verify_callback, URL, SECRET, **fake.kwargs())
        self.assertNotIn(SECRET, str(exc))
        self.assertNotIn("receiver.example.com", str(exc))

    def test_verify_malformed_and_missing_challenge(self):
        for response in (
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nxxxxx",
            b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}',
            b'HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\n[]\r\n',
        ):
            fake = FakeTransport(FakeSocket(response=response))
            self.assert_reason("challenge_failed", verify_callback, URL, SECRET, **fake.kwargs())

    def test_verify_non_2xx_and_redirect(self):
        fake = FakeTransport(FakeSocket(response=b"HTTP/1.1 500 Broken\r\nContent-Length: 0\r\n\r\n"))
        exc = self.assert_reason("http_error", verify_callback, URL, SECRET, **fake.kwargs())
        self.assertEqual(exc.status, 500)

        fake = FakeTransport(
            FakeSocket(response=b"HTTP/1.1 302 Found\r\nLocation: https://elsewhere.example/\r\n\r\n")
        )
        exc = self.assert_reason("redirect", verify_callback, URL, SECRET, **fake.kwargs())
        self.assertEqual(exc.status, 302)

    def test_verify_response_too_large(self):
        fake = FakeTransport(
            FakeSocket(response=b"HTTP/1.1 200 OK\r\nContent-Length: 20000\r\n\r\n" + b"x" * 64)
        )
        self.assert_reason("response_too_large", verify_callback, URL, SECRET, **fake.kwargs())

    def test_malformed_http_response(self):
        fake = FakeTransport(FakeSocket(response=b"HELLO\r\n\r\n"))
        self.assert_reason("protocol_error", verify_callback, URL, SECRET, **fake.kwargs())

    # -- URL / secret / timeout validation (before any DNS) ------------------

    def test_invalid_urls_rejected_before_dns(self):
        bad_urls = [
            "http://receiver.example.com/callback",
            "https://user:pass@receiver.example.com/callback",
            "https://receiver.example.com/callback#fragment",
            "https:///callback",
            "https://receiver.example.com:99999/callback",
            "https://receiver.example.com/call back",
            "https://receiver.example.com\\callback",
            "",
            "receiver.example.com/callback",
        ]
        for url in bad_urls:
            fake = FakeTransport()
            self.assert_reason("invalid_url", verify_callback, url, SECRET, **fake.kwargs())
            self.assertEqual(fake.resolved, [])

    def test_invalid_secrets_rejected_before_dns(self):
        bad_secrets = [
            base64.b64encode(b"k" * 32).decode("ascii"),  # no whsec_ prefix
            make_secret(b"k" * 23),
            make_secret(b"k" * 65),
            "whsec_!!!not-base64!!!",
            "whsec_" + base64.b64encode(b"k" * 32).decode("ascii").rstrip("="),
            "whsec_",
            "whsec_" + base64.urlsafe_b64encode(b"\xfb\xff" * 16).decode("ascii"),
        ]
        for secret in bad_secrets:
            fake = FakeTransport()
            exc = self.assert_reason("invalid_secret", verify_callback, URL, secret, **fake.kwargs())
            self.assertEqual(fake.resolved, [])
            if secret:
                self.assertNotIn(secret, str(exc))

    def test_invalid_timeouts_rejected_before_dns(self):
        for timeout in (0, -1, float("inf"), float("nan"), 121.0, "10", True):
            fake = FakeTransport()
            self.assert_reason(
                "invalid_timeout", verify_callback, URL, SECRET, timeout=timeout, **fake.kwargs()
            )
            self.assertEqual(fake.resolved, [])

    def test_invalid_subscription_id_rejected(self):
        fake = FakeTransport()
        self.assert_reason(
            "invalid_subscription",
            verify_callback,
            URL,
            SECRET,
            subscription_id="sub\r\nInjected: 1",
            **fake.kwargs(),
        )
        self.assertEqual(fake.resolved, [])

    # -- DNS / connection / TLS failures -------------------------------------

    def test_non_public_addresses_rejected_before_dial(self):
        bad_ips = [
            "10.0.0.5",
            "127.0.0.1",
            "169.254.169.254",
            "192.168.1.1",
            "172.16.0.9",
            "100.64.0.1",
            "192.0.2.1",
            "198.51.100.7",
            "203.0.113.9",
            "198.18.0.1",
            "0.0.0.0",
            "224.0.0.1",
            "::1",
            "fe80::1",
            "fd00::1",
            "2001:db8::1",
            "2002:0808:0808::1",
            "64:ff9b::a9fe:a9fe",
            "::ffff:10.0.0.1",
        ]
        for ip in bad_ips:
            fake = FakeTransport(ips=[ip])
            self.assert_reason("non_public_address", verify_callback, URL, SECRET, **fake.kwargs())
            self.assertEqual(fake.dialed, [], ip)

    def test_mixed_dns_answer_with_one_private_address_aborts_before_dial(self):
        fake = FakeTransport(ips=[PUBLIC_IP, "192.168.1.1"])
        self.assert_reason("non_public_address", verify_callback, URL, SECRET, **fake.kwargs())
        self.assertEqual(fake.dialed, [])

    def test_dns_failures(self):
        def raising_resolver(host, port):
            raise OSError("dns boom")

        fake = FakeTransport()
        exc = self.assert_reason(
            "dns_failed", verify_callback, URL, SECRET,
            resolver=raising_resolver, dialer=fake.dialer, tls_wrap=fake.tls_wrap,
        )
        self.assertNotIn("dns boom", str(exc))

        fake = FakeTransport(ips=[])
        self.assert_reason("dns_failed", verify_callback, URL, SECRET, **fake.kwargs())

    def test_connect_fallback_and_failure(self):
        attempts = []

        def flaky_dialer(ip, port, timeout):
            attempts.append(ip)
            if ip == PUBLIC_IP:
                raise ConnectionRefusedError(f"refused for {SECRET}")
            return FakeSocket(handler=echo_challenge)

        # First address refused -> second address succeeds, no secret leakage.
        verify_callback(
            URL, SECRET,
            resolver=lambda host, port: [PUBLIC_IP, "8.8.8.8"],
            dialer=flaky_dialer,
            tls_wrap=lambda sock, host, timeout: sock,
        )
        self.assertEqual(attempts, [PUBLIC_IP, "8.8.8.8"])

        def dead_dialer(ip, port, timeout):
            raise OSError(f"unreachable {URL} {SECRET}")

        exc = self.assert_reason(
            "connect_failed", verify_callback, URL, SECRET,
            resolver=lambda host, port: [PUBLIC_IP], dialer=dead_dialer,
            tls_wrap=lambda sock, host, timeout: sock,
        )
        self.assertNotIn(SECRET, str(exc))
        self.assertNotIn(URL, str(exc))

    def test_dial_timeout_is_categorized(self):
        def slow_dialer(ip, port, timeout):
            raise socket.timeout("slow")

        self.assert_reason(
            "timeout", verify_callback, URL, SECRET,
            resolver=lambda host, port: [PUBLIC_IP], dialer=slow_dialer,
            tls_wrap=lambda sock, host, timeout: sock,
        )

    def test_tls_failure_closes_candidate(self):
        candidate = FakeSocket()

        def bad_tls(sock, host, timeout):
            raise ssl.SSLError("cert boom")

        exc = self.assert_reason(
            "tls_failed", verify_callback, URL, SECRET,
            resolver=lambda host, port: [PUBLIC_IP],
            dialer=lambda ip, port, timeout: candidate,
            tls_wrap=bad_tls,
        )
        self.assertNotIn("cert boom", str(exc))
        self.assertTrue(candidate.closed)

    # -- delivery -------------------------------------------------------------

    def test_deliver_signs_exact_body_and_returns_status(self):
        fake = FakeTransport(
            FakeSocket(response=b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n")
        )
        status = deliver_event(
            URL, SECRET, "evt_1", EVENT_BODY, subscription_id="sub_123", **fake.kwargs()
        )
        self.assertEqual(status, 202)
        request_line, headers, body = parse_request(bytes(fake.sock.sent))
        self.assertEqual(body, EVENT_BODY)
        self.assertEqual(headers["content-length"], str(len(EVENT_BODY)))
        self.assertEqual(headers["webhook-id"], "evt_1")
        self.assertEqual(headers["x-mcp-subscription-id"], "sub_123")
        self.assertEqual(
            headers["webhook-signature"],
            expected_signature(SECRET, "evt_1", headers["webhook-timestamp"], EVENT_BODY),
        )
        self.assertTrue(fake.sock.closed)

    def test_deliver_rotation_signs_with_both_secrets(self):
        fake = FakeTransport(FakeSocket(response=b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"))
        status = deliver_event(
            URL, SECRET, "evt_rot", EVENT_BODY, previous_secret=PREVIOUS_SECRET, **fake.kwargs()
        )
        self.assertEqual(status, 200)
        _, headers, _ = parse_request(bytes(fake.sock.sent))
        signatures = headers["webhook-signature"].split(" ")
        self.assertEqual(len(signatures), 2)
        self.assertEqual(
            signatures[0],
            expected_signature(SECRET, "evt_rot", headers["webhook-timestamp"], EVENT_BODY),
        )
        self.assertEqual(
            signatures[1],
            expected_signature(PREVIOUS_SECRET, "evt_rot", headers["webhook-timestamp"], EVENT_BODY),
        )

    def test_deliver_invalid_previous_secret_rejected_before_dns(self):
        fake = FakeTransport()
        self.assert_reason(
            "invalid_secret", deliver_event, URL, SECRET, "evt_1", EVENT_BODY,
            previous_secret="whsec_nope", **fake.kwargs(),
        )
        self.assertEqual(fake.resolved, [])

    def test_deliver_returns_non_2xx_statuses_for_caller_retry_policy(self):
        for status_code in (410, 413, 500):
            fake = FakeTransport(
                FakeSocket(
                    response=f"HTTP/1.1 {status_code} X\r\nContent-Length: 0\r\n\r\n".encode("ascii")
                )
            )
            self.assertEqual(
                deliver_event(URL, SECRET, "evt_1", EVENT_BODY, **fake.kwargs()), status_code
            )

    def test_deliver_redirect_raises(self):
        fake = FakeTransport(
            FakeSocket(response=b"HTTP/1.1 301 Moved\r\nLocation: https://x.example/\r\n\r\n")
        )
        exc = self.assert_reason(
            "redirect", deliver_event, URL, SECRET, "evt_1", EVENT_BODY, **fake.kwargs()
        )
        self.assertEqual(exc.status, 301)

    def test_deliver_body_limits(self):
        fake = FakeTransport(FakeSocket(response=b"HTTP/1.1 200 OK\r\n\r\n"))
        self.assertEqual(
            deliver_event(URL, SECRET, "evt_max", b"x" * (256 * 1024), **fake.kwargs()), 200
        )

        fake = FakeTransport()
        self.assert_reason(
            "payload_too_large", deliver_event, URL, SECRET, "evt_big",
            b"x" * (256 * 1024 + 1), **fake.kwargs(),
        )
        self.assertEqual(fake.resolved, [])

        for body in (b"", "not-bytes"):
            fake = FakeTransport()
            self.assert_reason(
                "invalid_body", deliver_event, URL, SECRET, "evt_1", body, **fake.kwargs()
            )
            self.assertEqual(fake.resolved, [])

    def test_deliver_event_id_validation(self):
        for event_id in ("", "has space", "bad\r\nHeader: x", "x" * 513):
            fake = FakeTransport()
            self.assert_reason(
                "invalid_event_id", deliver_event, URL, SECRET, event_id, EVENT_BODY,
                **fake.kwargs(),
            )
            self.assertEqual(fake.resolved, [])

    def test_deliver_ip_literal_url(self):
        fake = FakeTransport(
            FakeSocket(response=b"HTTP/1.1 204 No Content\r\n\r\n"),
            ips=["2606:4700:4700::1111"],
        )
        status = deliver_event(
            "https://[2606:4700:4700::1111]/hook",
            SECRET, "evt_v6", EVENT_BODY, **fake.kwargs(),
        )
        self.assertEqual(status, 204)
        self.assertEqual(fake.resolved, [("2606:4700:4700::1111", 443)])
        self.assertEqual(fake.dialed[0][0], "2606:4700:4700::1111")
        _, headers, _ = parse_request(bytes(fake.sock.sent))
        self.assertEqual(headers["host"], "[2606:4700:4700::1111]")

    def test_transport_error_after_connect(self):
        class BrokenSocket(FakeSocket):
            def sendall(self, data):
                raise OSError("socket died")

        fake = FakeTransport(BrokenSocket())
        exc = self.assert_reason(
            "transport_error", deliver_event, URL, SECRET, "evt_1", EVENT_BODY, **fake.kwargs()
        )
        self.assertNotIn("socket died", str(exc))


if __name__ == "__main__":
    unittest.main()

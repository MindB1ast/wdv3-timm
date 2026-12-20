"""Offline DoH regression tests: real DNS wire messages, in-memory sockets."""

import os
import time
import unittest
from unittest.mock import patch

from audit.test_dot_webhooks import (
    EVENT_BODY, PUBLIC_IP, SECRET, URL, FakeSocket, FakeTransport, parse_request,
)
from dot_bridge import webhooks as w

try:
    import dns.message
    import dns.rrset
except ModuleNotFoundError:
    dns = None


HOST = "receiver.example.com."
ALIAS = "edge.example.com."


def rr(owner, kind, value):
    return dns.rrset.from_text(owner, 60, "IN", kind, value)


def response(wire):
    reply = dns.message.make_response(dns.message.from_wire(wire))
    family = reply.question[0].rdtype
    value = PUBLIC_IP if family == dns.rdatatype.A else "2606:4700:4700::1111"
    reply.answer = [rr(HOST, "CNAME", ALIAS), rr(ALIAS, family, value)]
    return reply


class ResolverChoiceTest(unittest.TestCase):
    def test_only_exact_opt_in_and_explicit_resolver_wins(self):
        fake = FakeTransport()
        with patch.object(w, "_default_resolver", side_effect=fake.resolver) as system, \
                patch.object(w, "_doh_resolver", side_effect=AssertionError) as doh:
            for flag in ("", "0", "true", " 1"):
                with patch.dict(os.environ, DOT_BRIDGE_DOH=flag):
                    fake.sock = FakeSocket()
                    w.deliver_event(URL, SECRET, "evt", EVENT_BODY,
                                    dialer=fake.dialer, tls_wrap=fake.tls_wrap)
            with patch.dict(os.environ, DOT_BRIDGE_DOH="1"):
                fake.sock = FakeSocket()
                w.deliver_event(URL, SECRET, "evt", EVENT_BODY, **fake.kwargs())
            self.assertEqual(system.call_count, 4)
            doh.assert_not_called()

    def test_missing_dependency_and_literal(self):
        with patch.dict(os.environ, DOT_BRIDGE_DOH="1"), \
                patch.object(w, "_default_resolver") as system, \
                patch.object(w, "_default_dialer") as dial, \
                patch("dot_bridge._doh", None, create=True):
            with self.assertRaisesRegex(w.WebhookError, "^dns_failed$"):
                w.verify_callback(URL, SECRET)
            with self.assertRaisesRegex(w.WebhookError, "^non_public_address$"):
                w.verify_callback("https://127.0.0.1/", SECRET)
            system.assert_not_called()
            dial.assert_not_called()


@unittest.skipIf(dns is None, "optional dnspython required")
class DoHTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, DOT_BRIDGE_DOH="1", HTTPS_PROXY="http://invalid"))
        self.system = self.enterContext(patch.object(w.socket, "getaddrinfo", side_effect=AssertionError))
        self.fake = FakeTransport()
        self.kw = dict(dialer=self.fake.dialer, tls_wrap=self.fake.tls_wrap)

    def tearDown(self):
        self.system.assert_not_called()

    def test_direct_tls_only_dns_question_and_fresh_resolution(self):
        requests = []

        def answer(data):
            line, headers, wire = parse_request(data)
            requests.append((line, headers, dns.message.from_wire(wire)))
            body = response(wire).to_wire()
            return (b"HTTP/1.1 200 OK\r\nContent-Type: application/dns-message\r\n"
                    b"Content-Length: %d\r\n\r\n" % len(body)) + body

        with patch.object(w, "_default_dialer") as dial, \
                patch.object(w.ssl, "create_default_context") as context:
            tls = context.return_value.wrap_socket
            tls.return_value.__enter__.side_effect = lambda: FakeSocket(handler=answer)
            w.verify_callback(URL, SECRET, **self.kw)
            self.fake.sock = FakeSocket()
            self.assertEqual(w.deliver_event(URL, SECRET, "evt", EVENT_BODY, **self.kw), 200)
        self.assertEqual(len(requests), 4)
        for i, (line, headers, query) in enumerate(requests):
            self.assertEqual(dial.call_args_list[i].args[:2], ("1.1.1.1", 443))
            self.assertEqual(tls.call_args_list[i].kwargs, {"server_hostname": "1.1.1.1"})
            self.assertEqual(line, "POST /dns-query HTTP/1.1")
            self.assertEqual(set(headers), {"host", "content-length", "content-type", "accept", "connection"})
            self.assertEqual(query.question[0].name.to_text(), HOST)
            self.assertEqual(query.question[0].rdtype, (1, 28)[i % 2])
            self.assertFalse(query.additional or query.answer or query.authority)
        self.assertEqual(self.fake.tls_hosts, [HOST[:-1]] * 2)
        self.assertEqual([x[:2] for x in self.fake.dialed], [(PUBLIC_IP, 8443)] * 2)

    def test_network_fallback_stays_on_backup_with_shared_deadline(self):
        tracker = w.PhaseTracker(time.monotonic() + 1)

        def exchange(server, wire, limit):
            if server == "1.1.1.1":
                raise TimeoutError
            return response(wire).to_wire()

        with patch.object(w, "_doh_exchange", side_effect=exchange) as calls:
            w.verify_callback(URL, SECRET, tracker=tracker, **self.kw)
        self.assertEqual([c.args[0] for c in calls.call_args_list], ["1.1.1.1", "8.8.8.8", "8.8.8.8"])
        limits = [c.args[2] for c in calls.call_args_list]
        self.assertLess(limits[0], limits[1])
        self.assertEqual(limits[1:], [tracker.deadline_monotonic] * 2)

    def test_late_answer_stops_before_next_question(self):
        with patch.object(w.time, "monotonic", return_value=100) as clock:
            def late(server, wire, limit):
                clock.return_value = 104
                return response(wire).to_wire()

            with patch.object(w, "_doh_exchange", side_effect=late) as calls:
                with self.assertRaisesRegex(w.WebhookError, "^timeout$") as exc:
                    w.verify_callback(URL, SECRET, **self.kw)
                self.assertEqual(exc.exception.phase, "dns")
                self.assertEqual(calls.call_count, 1)
        self.assertFalse(self.fake.dialed)

    def test_invalid_dns_never_retried_or_dialed(self):
        def malformed(server, wire, mutate):
            msg = response(wire)
            mutate(msg)
            return msg.to_wire()

        for mutate in (
            lambda m: setattr(m, "id", m.id ^ 1),
            lambda m: setattr(m, "flags", m.flags | dns.flags.TC),
            lambda m: m.set_rcode(dns.rcode.SERVFAIL),
            lambda m: setattr(m, "question", dns.message.make_query(ALIAS, "A").question),
            lambda m: setattr(m, "question", dns.message.make_query(HOST, "AAAA").question),
            lambda m: m.answer.clear(),
            lambda m: m.answer.pop(),
            lambda m: m.answer.append(rr(HOST, "CNAME", "other.example.com.")),
            lambda m: m.answer.append(rr(ALIAS, "CNAME", HOST)),
            lambda m: m.answer.append(rr("other.example.com.", "A", PUBLIC_IP)),
            lambda m: m.answer.append(rr(HOST, "A", PUBLIC_IP)),
            lambda m: m.answer.append(rr(ALIAS, "AAAA", "::1")),
            lambda m: m.additional.append(rr(ALIAS, "A", "127.0.0.1")),
        ):
            with self.subTest(line=mutate.__code__.co_firstlineno), \
                    patch.object(w, "_doh_exchange", side_effect=lambda *a: malformed(*a, mutate)) as calls:
                with self.assertRaisesRegex(w.WebhookError, "^dns_failed$"):
                    w.verify_callback(URL, SECRET, **self.kw)
                self.assertEqual(calls.call_count, 1)
        self.assertFalse(self.fake.dialed)

    def test_second_family_required_and_checked(self):
        for mode, reason in (("blocked", "non_public_address"), ("different", "dns_failed"),
                             ("timeout", "timeout"), ("broken", "dns_failed")):
            def exchange(server, wire, limit):
                msg = response(wire)
                if msg.question[0].rdtype == 28:
                    if mode == "timeout":
                        raise TimeoutError("private detail")
                    if mode == "broken":
                        return b"bad"
                    if mode == "different":
                        msg.answer = [rr(HOST, "AAAA", "2606:4700:4700::1111")]
                    else:
                        msg.answer.append(rr(ALIAS, "AAAA", "::ffff:127.0.0.1"))
                return msg.to_wire()

            with self.subTest(mode=mode), patch.object(w, "_doh_exchange", side_effect=exchange):
                with self.assertRaisesRegex(w.WebhookError, "^" + reason + "$"):
                    w.deliver_event(URL, SECRET, "evt", EVENT_BODY, **self.kw)
        self.assertFalse(self.fake.dialed)

    def test_negative_soa_allows_single_family_and_private_a_blocks_all(self):
        def exchange(server, wire, limit):
            msg = response(wire)
            if msg.question[0].rdtype == 28:
                msg.answer.pop()
                msg.authority.append(rr("example.com.", "SOA", "ns.example.com. admin.example.com. 1 2 3 4 5"))
            elif blocked:
                msg.answer.append(rr(ALIAS, "A", "198.18.0.1"))
            return msg.to_wire()

        with patch.object(w, "_doh_exchange", side_effect=exchange):
            blocked = True
            with self.assertRaisesRegex(w.WebhookError, "^non_public_address$"):
                w.verify_callback(URL, SECRET, **self.kw)
            self.assertFalse(self.fake.dialed)
            blocked = False
            w.verify_callback(URL, SECRET, **self.kw)
            self.assertEqual(len(self.fake.dialed), 1)

    def test_redirect_wrong_type_and_oversize_are_terminal(self):
        for head in (b"302 Found\r\nLocation: https://other.example.com/",
                     b"200 OK\r\nContent-Type: text/html",
                     b"200 OK\r\nContent-Type: application/dns-message\r\nContent-Length: 999999"):
            with patch.object(w, "_default_dialer") as dial, \
                    patch.object(w.ssl, "create_default_context") as context:
                tls = context.return_value.wrap_socket
                tls.return_value.__enter__.return_value = FakeSocket(b"HTTP/1.1 " + head + b"\r\n\r\n")
                with self.assertRaisesRegex(w.WebhookError, "^dns_failed$"):
                    w.verify_callback(URL, SECRET, **self.kw)
                self.assertEqual(dial.call_count, 1)
        self.assertFalse(self.fake.dialed)

    def test_tls_failure_on_both_servers_has_no_exception_chain(self):
        with patch.object(w, "_default_dialer") as dial, \
                patch.object(w.ssl, "create_default_context") as context:
            tls = context.return_value.wrap_socket
            tls.side_effect = w.ssl.SSLCertVerificationError("private peer detail")
            with self.assertRaisesRegex(w.WebhookError, "^dns_failed$") as exc:
                w.verify_callback(URL, SECRET, **self.kw)
        self.assertIsNone(exc.exception.__context__)
        self.assertEqual(exc.exception.phase, "dns")
        self.assertEqual([c.args[0] for c in dial.call_args_list], ["1.1.1.1", "8.8.8.8"])
        self.assertEqual([c.kwargs["server_hostname"] for c in tls.call_args_list], ["1.1.1.1", "8.8.8.8"])
        self.assertFalse(self.fake.dialed)

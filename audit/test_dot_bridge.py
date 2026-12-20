"""Offline tests for dot-task-bridge (tasks 2-6, transport fakes injected).

Run: <venv python> audit/test_dot_bridge.py
No network, no project materials: synthetic snapshots only.
"""
import asyncio
import base64
import json
import socket
import sqlite3
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dot_bridge.auth import TokenVerifier
from dot_bridge.config import BridgeConfig
from dot_bridge.errors import (
    CallbackError,
    ConflictError,
    JobNotAvailableError,
    LeaseError,
    LimitError,
    NotFoundError,
    PolicyError,
)
from dot_bridge.store import BridgeStore, iso, subscription_id_for

SECRET = "whsec_" + base64.b64encode(b"k" * 32).decode()
SECRET2 = "whsec_" + base64.b64encode(b"z" * 32).decode()
URL = "https://callback.example.com/hook"
SNAP = "dot-bridge synthetic smoke testnonce1"
SNAP2 = "dot-bridge synthetic smoke othernonce1"
RESP = "dot-bridge synthetic result testnonce1"


class FakeTransport:
    def __init__(self):
        self.verify_calls = []
        self.deliver_calls = []
        self.verify_error = None
        self.verify_delay = 0.0
        self.deliver_statuses = []

    def verify(self, url, secret, subscription_id, timeout):
        self.verify_calls.append(
            {"url": url, "secret": secret, "subscription_id": subscription_id, "timeout": timeout}
        )
        if self.verify_delay:
            time.sleep(self.verify_delay)
        if self.verify_error is not None:
            raise self.verify_error

    def deliver(self, url, secret, event_id, body, subscription_id, previous_secret, timeout):
        if getattr(self, "deliver_error", None) is not None:
            raise self.deliver_error
        self.deliver_calls.append(
            {
                "url": url,
                "secret": secret,
                "event_id": event_id,
                "body": body,
                "subscription_id": subscription_id,
                "previous_secret": previous_secret,
                "timeout": timeout,
            }
        )
        if self.deliver_statuses:
            return self.deliver_statuses.pop(0)
        return 200


class FakeSock:
    def __init__(self):
        self.sent = b""
        self._resp = b""
        self._pos = 0
        self.timeout_value = None

    def settimeout(self, value):
        self.timeout_value = value

    def sendall(self, data):
        self.sent += data
        body = data.split(b"\r\n\r\n", 1)[1]
        try:
            challenge = json.loads(body.decode())["challenge"]
            payload = json.dumps({"challenge": challenge}).encode()
        except (KeyError, ValueError):
            payload = b""
        self._resp = (
            b"HTTP/1.1 200 OK\r\nContent-Length: " + str(len(payload)).encode()
            + b"\r\nConnection: close\r\n\r\n" + payload
        )

    def recv(self, count):
        if self._pos >= len(self._resp):
            return b""
        chunk = self._resp[self._pos:self._pos + count]
        self._pos += len(chunk)
        return chunk

    def close(self):
        pass


class HangSock(FakeSock):
    def recv(self, count):
        time.sleep(min(self.timeout_value or 0.1, 0.3))
        raise socket.timeout("hang")


class WebhookLikeError(Exception):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


class NonPublicError(Exception):
    def __init__(self, host_class, blocked):
        self.reason = "non_public_address"
        self.status = None
        self.host_class = host_class
        self.blocked_classes = tuple(blocked)
        super().__init__("non_public_address")


def make_store(path, transport=None, clock=None, **overrides):
    cfg = BridgeConfig(
        db_path=str(path),
        lease_ttl_s=overrides.pop("lease_ttl_s", 300.0),
        job_deadline_s=overrides.pop("job_deadline_s", 3600.0),
        max_snapshot_bytes=overrides.pop("max_snapshot_bytes", 1024),
        max_result_bytes=overrides.pop("max_result_bytes", 1024),
        delivery_max_attempts=overrides.pop("delivery_max_attempts", 3),
        delivery_backoff_base_s=overrides.pop("delivery_backoff_base_s", 10.0),
        http_timeout_s=overrides.pop("http_timeout_s", 10.0),
        default_target_subject=overrides.pop("default_target_subject", "dot-a"),
        jwt_allowed_subjects=overrides.pop(
            "jwt_allowed_subjects", frozenset({"dot-a", "dot-b"})
        ),
        **overrides,
    )
    transport = transport or FakeTransport()
    kwargs = {"verify_fn": transport.verify, "deliver_fn": transport.deliver}
    if clock is not None:
        kwargs["clock"] = clock
    return BridgeStore(cfg, **kwargs), transport


class Core(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "bridge.sqlite3"
        self.store, self.transport = make_store(self.db)

    def submit(self, key="k1", text=SNAP, sender="opencode-sender", **kw):
        return self.store.submit(sender, idempotency_key=key, text=text, **kw)

    def test_schema_only_bridge_tables(self):
        self.assertEqual(
            self.store.table_names(),
            {"jobs", "subscriptions", "outbox", "delivery_attempts", "verification_cache", "diagnostics"},
        )

    def test_submit_idempotent_and_conflict(self):
        first = self.submit()
        again = self.submit()
        self.assertEqual(first["task_id"], again["task_id"])
        self.assertFalse(again["created"])
        with self.assertRaises(ConflictError):
            self.submit(text=SNAP2)
        self.assertEqual(self.store.status("opencode-sender", first["task_id"])["state"], "queued")

    def test_synthetic_gate_default_blocks_project_material(self):
        with self.assertRaises(PolicyError) as ctx:
            self.submit(key="proj", kind="project-review")
        self.assertEqual(ctx.exception.reason, "synthetic_only")
        allowed, _ = make_store(self.db, allow_project_materials=True)
        out = allowed.submit("s", idempotency_key="proj", text="arbitrary project text", kind="project-review")
        self.assertIn("task_id", out)

    def test_synthetic_gate_rejects_arbitrary_text_and_result(self):
        with self.assertRaises(PolicyError) as ctx:
            self.submit(text="arbitrary review text")
        self.assertEqual(ctx.exception.reason, "synthetic_template_required")
        with self.assertRaises(PolicyError):
            self.submit(text="dot-bridge synthetic smoke short")
        task = self.submit(key="tmpl")["task_id"]
        claimed = self.store.claim("dot-a", task_id=task)
        with self.assertRaises(PolicyError) as ctx:
            self.store.report("dot-a", task, claimed["lease_token"], "arbitrary answer")
        self.assertEqual(ctx.exception.reason, "synthetic_template_required")
        # template-shaped result with a different nonce than the snapshot is rejected
        with self.assertRaises(PolicyError) as ctx:
            self.store.report(
                "dot-a", task, claimed["lease_token"],
                "dot-bridge synthetic result othernonce99",
            )
        self.assertEqual(ctx.exception.reason, "synthetic_template_required")
        self.assertEqual(self.store.status("opencode-sender", task)["state"], "claimed")

    def test_reopened_project_records_blocked(self):
        allowed, _ = make_store(self.db, allow_project_materials=True)
        task = allowed.submit(
            "s", idempotency_key="proj1", text="arbitrary project text", kind="project-review",
            target_subject="dot-a",
        )["task_id"]
        reopened, _ = make_store(self.db)  # gate closed again
        with self.assertRaises(JobNotAvailableError):
            reopened.claim("dot-a", task_id=task)
        with self.assertRaises(JobNotAvailableError):
            reopened.claim("dot-a")
        with self.assertRaises(PolicyError):
            reopened.result("s", task)

    def test_legacy_rows_blocked(self):
        # arbitrary synthetic text stored under explicit opt-in must not be
        # issued once the gate is closed again; claim() skips it
        allowed, _ = make_store(self.db, allow_project_materials=True)
        legacy = allowed.submit(
            "s", idempotency_key="legacy1", text="arbitrary legacy synthetic",
            kind="synthetic", target_subject="dot-a",
        )["task_id"]
        reopened, _ = make_store(self.db)
        with self.assertRaises(JobNotAvailableError):
            reopened.claim("dot-a", task_id=legacy)
        fresh = reopened.submit("s", idempotency_key="fresh1", text=SNAP)["task_id"]
        self.assertEqual(reopened.claim("dot-a")["task_id"], fresh)
        # legacy row without target_principal (migration default) is not a wildcard
        notarget = reopened.submit("s", idempotency_key="notarget1", text=SNAP2)["task_id"]
        conn = sqlite3.connect(str(self.db))
        conn.execute("UPDATE jobs SET target_principal='' WHERE id=?", (notarget,))
        conn.commit()
        conn.close()
        with self.assertRaises(JobNotAvailableError) as ctx:
            reopened.claim("dot-a", task_id=notarget)
        self.assertEqual(ctx.exception.reason, "target_mismatch")
        with self.assertRaises(JobNotAvailableError) as ctx:
            reopened.claim("dot-a")
        self.assertEqual(ctx.exception.reason, "no_work")

    def test_target_subject_isolation(self):
        task = self.submit()["task_id"]
        with self.assertRaises(JobNotAvailableError) as ctx:
            self.store.claim("dot-b", task_id=task)
        self.assertEqual(ctx.exception.reason, "target_mismatch")
        with self.assertRaises(JobNotAvailableError):
            self.store.claim("dot-b")
        self.assertEqual(self.store.claim("dot-a", task_id=task)["task_id"], task)

    def test_oversize_no_partial_write(self):
        with self.assertRaises(LimitError):
            self.submit(text=SNAP * 2000)
        self.assertEqual(self.store.outbox_rows(), [])
        with self.assertRaises(JobNotAvailableError):
            self.store.claim("dot-a")

    def test_owner_isolation_status_result_cancel(self):
        task = self.submit()["task_id"]
        for op in (self.store.status, self.store.result, self.store.cancel):
            with self.assertRaises(NotFoundError):
                op("other-sender", task)

    def test_claim_report_happy_and_idempotent_report(self):
        task = self.submit()["task_id"]
        claimed = self.store.claim("dot-a", task_id=task)
        self.assertEqual(claimed["snapshot"], SNAP)
        # second claim of same job / any work while leased
        with self.assertRaises(JobNotAvailableError):
            self.store.claim("dot-b", task_id=task)
        with self.assertRaises(JobNotAvailableError):
            self.store.claim("dot-b")
        with self.assertRaises(LeaseError):
            self.store.report("dot-b", task, claimed["lease_token"], "foreign")
        with self.assertRaises(LeaseError):
            self.store.report("dot-a", task, "wrong-token", "foreign")
        out = self.store.report("dot-a", task, claimed["lease_token"], RESP, report_key="r1")
        self.assertEqual(out["state"], "reported")
        repeat = self.store.report("dot-a", task, claimed["lease_token"], RESP, report_key="r1")
        self.assertTrue(repeat["idempotent"])
        self.assertEqual(self.store.result("opencode-sender", task)["result"], RESP)

    def test_snapshot_requires_lease(self):
        task = self.submit()["task_id"]
        claimed = self.store.claim("dot-a", task_id=task)
        snap = self.store.snapshot_for_lease("dot-a", task, claimed["lease_token"])
        self.assertEqual(snap["snapshot"], SNAP)
        with self.assertRaises(LeaseError):
            self.store.snapshot_for_lease("dot-b", task, claimed["lease_token"])

    def test_expired_lease_report_rejected_then_reclaim(self):
        task = self.submit()["task_id"]
        claimed = self.store.claim("dot-a", task_id=task, now=1000.0)
        with self.assertRaises(LeaseError) as ctx:
            self.store.report("dot-a", task, claimed["lease_token"], RESP, now=1000.0 + 301)
        self.assertEqual(ctx.exception.reason, "lease_expired")
        # job is available again for the target subject under a fresh lease
        reclaimed = self.store.claim("dot-a", task_id=task, now=1000.0 + 302)
        self.assertEqual(reclaimed["task_id"], task)
        self.assertEqual(self.store.status("opencode-sender", task, now=1000.0 + 302)["state"], "claimed")

    def test_cancel_before_claim_idempotent(self):
        task = self.submit()["task_id"]
        self.assertEqual(self.store.cancel("opencode-sender", task)["state"], "cancelled")
        self.assertEqual(self.store.cancel("opencode-sender", task)["state"], "cancelled")
        with self.assertRaises(JobNotAvailableError):
            self.store.claim("dot-a", task_id=task)

    def test_deadline_expires_job(self):
        task = self.submit()["task_id"]
        state = self.store.status("opencode-sender", task, now=1000.0 + 7200)["state"]
        # default clock is real time; job deadline is relative to submit time,
        # so use explicit short-deadline store instead:
        self.assertIn(state, {"queued", "expired"})
        store2, _ = make_store(self.db, job_deadline_s=60.0)
        task2 = store2.submit("s", idempotency_key="short", text=SNAP, now=5000.0)["task_id"]
        self.assertEqual(store2.status("s", task2, now=5000.0 + 61)["state"], "expired")
        with self.assertRaises(JobNotAvailableError):
            store2.claim("dot-a", task_id=task2, now=5000.0 + 62)

    def test_restart_persistence(self):
        task = self.submit()["task_id"]
        claimed = self.store.claim("dot-a", task_id=task)
        self.store.report("dot-a", task, claimed["lease_token"], RESP)
        reopened, _ = make_store(self.db)
        self.assertEqual(reopened.result("opencode-sender", task)["result"], RESP)

    def test_result_not_ready_has_no_result(self):
        task = self.submit()["task_id"]
        out = self.store.result("opencode-sender", task)
        self.assertEqual(out["state"], "queued")
        self.assertIsNone(out["result"])


class Subscriptions(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "bridge.sqlite3"
        self.store, self.transport = make_store(self.db)

    def subscribe(self, principal="dot-a", secret=SECRET, **kw):
        return self.store.subscribe(
            principal, event_name="task.created", arguments={}, callback_url=URL, secret=secret, **kw
        )

    def test_subscribe_id_and_verify_subscription_id(self):
        result = self.subscribe()
        expected = subscription_id_for("dot-a", URL, "task.created", {})
        self.assertEqual(result["id"], expected)
        self.assertEqual(len(self.transport.verify_calls), 1)
        call = self.transport.verify_calls[0]
        self.assertEqual(call["subscription_id"], result["id"])  # X-MCP-Subscription-Id source
        self.assertEqual(call["url"], URL)
        self.assertTrue(result["refreshBefore"])

    def test_refresh_before_equals_granted_expiry(self):
        first = self.subscribe(now=1000.0)
        self.assertEqual(first["refreshBefore"], iso(1000.0 + 30 * 86400))
        refreshed = self.subscribe(now=2000.0, ttl_ms=3_600_000)
        self.assertEqual(refreshed["refreshBefore"], iso(2000.0 + 3600.0))
        self.assertEqual(refreshed["id"], first["id"])

    def test_repeat_subscribe_cached_and_refresh_after_restart(self):
        first = self.subscribe()
        again = self.subscribe()
        self.assertEqual(first["id"], again["id"])
        self.assertEqual(len(self.transport.verify_calls), 1)
        reopened, transport2 = make_store(self.db)
        refreshed = reopened.subscribe(
            "dot-a", event_name="task.created", arguments={}, callback_url=URL, secret=SECRET
        )
        self.assertEqual(refreshed["id"], first["id"])
        self.assertEqual(transport2.verify_calls, [])  # persisted verification cache

    def test_verify_failure_reason_preserved_no_activation(self):
        self.transport.verify_error = WebhookLikeError("challenge_failed")
        with self.assertRaises(CallbackError) as ctx:
            self.subscribe()
        self.assertEqual(ctx.exception.reason, "challenge_failed")
        task = self.store.submit("s", idempotency_key="k", text=SNAP)["task_id"]
        self.assertEqual(self.store.outbox_rows(), [])
        self.assertEqual(task[:5], "task_")

    def test_verify_timeout_bounded(self):
        store, transport = make_store(self.db, http_timeout_s=0.05)
        transport.verify_delay = 0.5
        started = time.monotonic()
        with self.assertRaises(CallbackError) as ctx:
            store.subscribe(
                "dot-a", event_name="task.created", arguments={}, callback_url=URL, secret=SECRET
            )
        self.assertEqual(ctx.exception.reason, "timeout")
        self.assertLess(time.monotonic() - started, 0.4)

    def test_invalid_secret_and_url_rejected(self):
        with self.assertRaises(CallbackError) as ctx:
            self.subscribe(secret="whsec_short")
        self.assertEqual(ctx.exception.reason, "invalid_secret")
        with self.assertRaises(CallbackError) as ctx:
            self.store.subscribe(
                "dot-a", event_name="task.created", arguments={},
                callback_url="http://callback.example.com/hook", secret=SECRET,
            )
        self.assertEqual(ctx.exception.reason, "invalid_url")

    def test_unsubscribe_by_other_principal_no_effect_and_idempotent(self):
        self.subscribe()
        self.store.unsubscribe(
            "dot-b", event_name="task.created", arguments={}, callback_url=URL
        )
        self.store.submit("s", idempotency_key="k1", text=SNAP)
        self.assertEqual(len(self.store.outbox_rows()), 1)  # still active for dot-a
        self.store.unsubscribe(
            "dot-a", event_name="task.created", arguments={}, callback_url=URL
        )
        self.store.unsubscribe(
            "dot-a", event_name="task.created", arguments={}, callback_url=URL
        )
        summary = self.store.deliver_pending()
        self.assertEqual(summary["attempted"], 0)
        self.assertEqual(self.transport.deliver_calls, [])
        self.assertEqual(self.store.outbox_rows()[0]["state"], "cancelled")

    def test_rotation_passes_previous_secret(self):
        self.subscribe(secret=SECRET)
        self.subscribe(secret=SECRET2)
        self.assertEqual(len(self.transport.verify_calls), 2)
        self.store.submit("s", idempotency_key="k1", text=SNAP)
        self.store.deliver_pending()
        self.assertEqual(self.transport.deliver_calls[0]["secret"], SECRET2)
        self.assertEqual(self.transport.deliver_calls[0]["previous_secret"], SECRET)


class Outbox(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "bridge.sqlite3"
        self.store, self.transport = make_store(self.db)
        self.sub = self.store.subscribe(
            "dot-a", event_name="task.created", arguments={}, callback_url=URL, secret=SECRET
        )

    def test_submit_creates_one_event_payload_minimal(self):
        task = self.store.submit("s", idempotency_key="k1", text=SNAP)["task_id"]
        self.store.submit("s", idempotency_key="k1", text=SNAP)
        rows = self.store.outbox_rows()
        self.assertEqual(len(rows), 1)
        body = json.loads(bytes(rows[0]["body"]).decode())
        self.assertEqual(body["eventId"], rows[0]["event_id"])
        self.assertEqual(body["name"], "task.created")
        self.assertEqual(body["data"], {"task_id": task, "state": "queued"})
        self.assertNotIn(SNAP, json.dumps(body))

    def test_delivery_ids_match_and_success(self):
        self.store.submit("s", idempotency_key="k1", text=SNAP)
        summary = self.store.deliver_pending()
        self.assertEqual(summary["delivered"], 1)
        call = self.transport.deliver_calls[0]
        body = json.loads(call["body"].decode())
        self.assertEqual(call["event_id"], body["eventId"])
        self.assertEqual(call["subscription_id"], self.sub["id"])
        self.assertEqual(int(self.store.outbox_rows()[0]["last_status"]), 200)
        # no re-delivery on second run
        self.store.deliver_pending()
        self.assertEqual(len(self.transport.deliver_calls), 1)

    def test_retry_same_event_id_and_backoff_then_dead(self):
        self.transport.deliver_statuses = [500, 500, 500]
        self.store.submit("s", idempotency_key="k1", text=SNAP)
        first = self.store.deliver_pending()
        self.assertEqual(first["retry"], 1)
        row = self.store.outbox_rows()[0]
        self.assertEqual(row["attempts"], 1)
        self.assertGreater(row["next_attempt_at"], row["created_at"])
        # not due yet
        self.assertEqual(self.store.deliver_pending()["attempted"], 0)
        self.store.outbox_rows()
        # force due by direct pending run far in the future
        self.store.deliver_pending(now=row["next_attempt_at"] + 100)
        self.store.deliver_pending(now=row["next_attempt_at"] + 10000)
        row = self.store.outbox_rows()[0]
        self.assertEqual(row["state"], "dead")
        ids = {c["event_id"] for c in self.transport.deliver_calls}
        self.assertEqual(len(ids), 1)

    def test_terminal_410_not_retried(self):
        self.transport.deliver_statuses = [410]
        self.store.submit("s", idempotency_key="k1", text=SNAP)
        summary = self.store.deliver_pending()
        self.assertEqual(summary["dead"], 1)
        self.store.deliver_pending(now=time.time() + 99999)
        self.assertEqual(len(self.transport.deliver_calls), 1)

    def test_report_creates_no_new_event(self):
        task = self.store.submit("s", idempotency_key="k1", text=SNAP)["task_id"]
        claimed = self.store.claim("dot-a", task_id=task)
        self.store.report("dot-a", task, claimed["lease_token"], RESP)
        self.assertEqual(len(self.store.outbox_rows()), 1)

    def test_events_only_to_target_subject_subscriber(self):
        self.store.subscribe(
            "dot-b", event_name="task.created", arguments={},
            callback_url="https://callback.example.com/other", secret=SECRET,
        )
        self.store.submit("s", idempotency_key="k1", text=SNAP)  # target dot-a (fixture default)
        rows = self.store.outbox_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["subscription_id"], self.sub["id"])

    def test_two_subscribers_addressed_delivery(self):
        sub_b = self.store.subscribe(
            "dot-b", event_name="task.created", arguments={},
            callback_url="https://callback.example.com/other", secret=SECRET,
        )
        self.store.submit("s", idempotency_key="kb", text=SNAP, target_subject="dot-b")
        rows = self.store.outbox_rows()
        self.assertEqual([r["subscription_id"] for r in rows], [sub_b["id"]])
        self.store.deliver_pending()
        call = self.transport.deliver_calls[-1]
        self.assertEqual(call["url"], "https://callback.example.com/other")
        self.assertEqual(call["subscription_id"], sub_b["id"])

    def test_empty_allowlist_delivery_fails_closed(self):
        self.store.submit("s", idempotency_key="k1", text=SNAP)
        empty, transport2 = make_store(self.db, jwt_allowed_subjects=frozenset())
        summary = empty.deliver_pending()
        self.assertEqual(summary["attempted"], 0)
        self.assertEqual(transport2.deliver_calls, [])
        self.assertEqual(empty.outbox_rows()[0]["state"], "cancelled")

    def test_revoked_subscriber_delivery_stops(self):
        self.store.submit("s", idempotency_key="k1", text=SNAP)
        revoked, transport2 = make_store(
            self.db, jwt_allowed_subjects=frozenset({"someone-else"})
        )
        summary = revoked.deliver_pending()
        self.assertEqual(summary["attempted"], 0)
        self.assertEqual(transport2.deliver_calls, [])
        self.assertEqual(revoked.outbox_rows()[0]["state"], "cancelled")
        # and no new events are created for the revoked subscriber
        revoked.submit("s", idempotency_key="k2", text=SNAP)
        self.assertEqual(len(revoked.outbox_rows()), 1)

    def test_claim_after_cancel_with_late_event(self):
        task = self.store.submit("s", idempotency_key="k1", text=SNAP)["task_id"]
        self.store.cancel("s", task)
        with self.assertRaises(JobNotAvailableError):
            self.store.claim("dot-a", task_id=task)


class Diagnostics(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "bridge.sqlite3"
        self.store, self.transport = make_store(self.db)

    def subscribe(self, **kw):
        return self.store.subscribe(
            "dot-a", event_name="task.created", arguments={}, callback_url=URL, secret=SECRET, **kw
        )

    def test_successful_subscription_recorded_without_leaks(self):
        self.subscribe()
        rows = self.store.diagnostics()
        self.assertTrue(any(
            r["stage"] == "callback_verify" and r["outcome"] == "ok" for r in rows
        ))
        blob = json.dumps(rows)
        for secret_like in (SECRET, URL, "callback.example.com", "sub_"):
            self.assertNotIn(secret_like, blob)

    def test_rejected_and_timeout_subscription_recorded(self):
        self.transport.verify_error = WebhookLikeError("challenge_failed")
        with self.assertRaises(CallbackError):
            self.subscribe()
        rows = self.store.diagnostics()
        self.assertTrue(any(
            r["stage"] == "callback_verify" and r["outcome"] == "challenge_failed" for r in rows
        ))
        store2, transport2 = make_store(self.db, http_timeout_s=0.05)
        transport2.verify_delay = 0.5
        with self.assertRaises(CallbackError):
            store2.subscribe(
                "dot-a", event_name="task.created", arguments={}, callback_url=URL, secret=SECRET
            )
        rows = store2.diagnostics()
        self.assertTrue(any(
            r["stage"] == "callback_verify" and r["outcome"] == "timeout" for r in rows
        ))
        timeout_row = next(r for r in rows if r["outcome"] == "timeout")
        self.assertEqual(timeout_row["detail"], "ph=external;fam=none;c=0/0;ms=50")
        blob = json.dumps(rows)
        self.assertNotIn(SECRET, blob)
        self.assertNotIn(URL, blob)

    def test_verify_fn_receives_subscription_id_and_timeout(self):
        store, transport = make_store(self.db, http_timeout_s=7.5)
        result = store.subscribe(
            "dot-a", event_name="task.created", arguments={}, callback_url=URL, secret=SECRET
        )
        call = transport.verify_calls[0]
        self.assertEqual(call["subscription_id"], result["id"])
        self.assertEqual(call["timeout"], 7.5)

    def test_history_bounded_and_arbitrary_values_sanitized(self):
        for _ in range(250):
            self.store.record_diagnostic("initialize", "ok", "received", "ok")
        self.assertEqual(len(self.store.diagnostics(limit=500)), 200)
        self.store.record_diagnostic(
            f"evil {SECRET} {URL}", f"Bearer {SECRET}", "stage", f"exc {SECRET}", status="x"
        )
        rows = self.store.diagnostics(limit=5)
        newest = rows[0]
        self.assertEqual(newest["method"], "other")
        self.assertEqual(newest["auth"], "other")
        self.assertEqual(newest["outcome"], "other")
        self.assertIsNone(newest["status"])
        self.assertNotIn(SECRET, json.dumps(rows))

    def test_non_public_verify_detail_no_leak(self):
        self.transport.verify_error = NonPublicError(
            "api_openai_com", ("fake_ip_198_18_15",)
        )
        with self.assertRaises(CallbackError) as ctx:
            self.subscribe()
        self.assertEqual(ctx.exception.reason, "non_public_address")  # reason unchanged
        rows = self.store.diagnostics()
        row = next(r for r in rows if r["outcome"] == "non_public_address")
        self.assertEqual(row["stage"], "callback_verify")
        self.assertEqual(row["detail"], "h=api_openai_com;a=fake_ip_198_18_15")
        blob = json.dumps(rows)
        for leak in (SECRET, URL, "api.openai.com", "198.18"):
            self.assertNotIn(leak, blob)

    def test_non_public_delivery_detail_mixed(self):
        self.subscribe()
        ok_rows = [r for r in self.store.diagnostics() if r["outcome"] == "ok"]
        self.assertTrue(all(r["detail"] is None for r in ok_rows))
        self.store.submit("s", idempotency_key="k1", text=SNAP)
        self.transport.deliver_error = NonPublicError(
            "sub_chatgpt_com", ("loopback", "ipv6_ula")
        )
        summary = self.store.deliver_pending()
        self.assertEqual(summary["retry"], 1)
        rows = self.store.diagnostics()
        row = next(r for r in rows if r["stage"] == "delivery" and r["detail"])
        self.assertEqual(row["detail"], "h=sub_chatgpt_com;a=ipv6_ula,loopback")
        self.assertNotIn("127.0.0.1", json.dumps(rows))
        self.assertNotIn("fd00", json.dumps(rows))

    def test_real_transport_classification_no_dial_to_blocked(self):
        import ipaddress as ipaddress_mod

        from dot_bridge.webhooks import WebhookError, verify_callback

        dialed = []

        def dialer(ip, port, timeout):
            dialed.append(ip)
            raise AssertionError("must not dial")

        def resolver(host, port):
            return [
                ipaddress_mod.ip_address("8.8.8.8"),
                ipaddress_mod.ip_address("198.18.0.5"),
                ipaddress_mod.ip_address("127.0.0.1"),
                ipaddress_mod.ip_address("fd00::1"),
            ]

        with self.assertRaises(WebhookError) as ctx:
            verify_callback(
                "https://api.openai.com/hook", SECRET,
                resolver=resolver, dialer=dialer,
            )
        self.assertEqual(ctx.exception.reason, "non_public_address")
        self.assertEqual(ctx.exception.host_class, "api_openai_com")
        self.assertEqual(
            ctx.exception.blocked_classes,
            ("fake_ip_198_18_15", "ipv6_ula", "loopback"),
        )
        self.assertEqual(dialed, [])

    def test_first_candidate_hang_second_succeeds(self):
        import ipaddress as ipaddress_mod

        from dot_bridge.webhooks import verify_callback

        sock = FakeSock()
        timeouts = []

        def dialer(ip, port, timeout):
            timeouts.append((ip, timeout))
            if ip == "8.8.8.8":
                time.sleep(timeout)  # hang for the whole offered slice
                raise socket.timeout("hang")
            return sock

        def resolver(host, port):
            return [ipaddress_mod.ip_address("8.8.8.8"), ipaddress_mod.ip_address("9.9.9.9")]

        verify_callback(
            "https://callback.example.com/hook", SECRET, timeout=1.0,
            resolver=resolver, dialer=dialer, tls_wrap=lambda s, h, t: s,
        )
        # first candidate got at most half the total budget; second succeeded
        self.assertLessEqual(timeouts[0][1], 0.51)
        self.assertTrue(sock.sent)

    def test_read_headers_phase_timeout(self):
        import ipaddress as ipaddress_mod

        from dot_bridge.webhooks import WebhookError, verify_callback

        sock = HangSock()
        with self.assertRaises(WebhookError) as ctx:
            verify_callback(
                "https://callback.example.com/hook", SECRET, timeout=0.3,
                resolver=lambda h, p: [ipaddress_mod.ip_address("8.8.8.8")],
                dialer=lambda ip, p, t: sock,
                tls_wrap=lambda s, h, t: s,
            )
        self.assertEqual(ctx.exception.reason, "timeout")
        self.assertEqual(ctx.exception.phase, "read_headers")
        self.assertEqual(ctx.exception.ip_family, "v4")
        self.assertEqual(ctx.exception.candidate_index, 1)
        self.assertEqual(ctx.exception.candidate_count, 1)

    def test_no_send_after_tls_deadline(self):
        import ipaddress as ipaddress_mod

        from dot_bridge.webhooks import WebhookError, verify_callback

        sock = FakeSock()

        def tls_wrap(s, host, timeout):
            time.sleep(0.3)
            raise socket.timeout("tls hang")

        with self.assertRaises(WebhookError) as ctx:
            verify_callback(
                "https://callback.example.com/hook", SECRET, timeout=0.15,
                resolver=lambda h, p: [ipaddress_mod.ip_address("8.8.8.8")],
                dialer=lambda ip, p, t: sock,
                tls_wrap=tls_wrap,
            )
        self.assertEqual(ctx.exception.phase, "tls")
        self.assertEqual(sock.sent, b"")  # no late send after the deadline

    def _real_transport_store(self, db, budget, resolver=None, dialer=None, tls_wrap=None):
        from dot_bridge.webhooks import verify_callback

        def verify_fn(url, secret, subscription_id, timeout, tracker=None):
            return verify_callback(
                url, secret, timeout=timeout, subscription_id=subscription_id,
                resolver=resolver, dialer=dialer, tls_wrap=tls_wrap, tracker=tracker,
            )

        cfg = BridgeConfig(
            db_path=str(db), http_timeout_s=budget,
            default_target_subject="dot-a",
            jwt_allowed_subjects=frozenset({"dot-a", "dot-b"}),
        )
        return BridgeStore(cfg, verify_fn=verify_fn, deliver_fn=self.transport.deliver)

    def test_external_timeout_snapshots_connect_phase(self):
        import ipaddress as ipaddress_mod

        def dialer(ip, port, timeout):
            time.sleep(0.8)  # ignore offered timeout; outer timer must win
            raise socket.timeout("hang")

        store = self._real_transport_store(
            self.db, 0.25,
            resolver=lambda h, p: [ipaddress_mod.ip_address("8.8.8.8")],
            dialer=dialer,
        )
        with self.assertRaises(CallbackError) as ctx:
            store.subscribe(
                "dot-a", event_name="task.created", arguments={}, callback_url=URL, secret=SECRET
            )
        self.assertEqual(ctx.exception.reason, "timeout")
        row = next(r for r in store.diagnostics() if r["outcome"] == "timeout")
        self.assertTrue(row["detail"].startswith("ph=connect;fam=v4;c=1/1;ms="), row)
        self.assertTrue(row["detail"].endswith(";ext=1"), row)

    def test_external_timeout_snapshots_dns_phase(self):
        def resolver(host, port):
            time.sleep(0.8)
            return []

        store = self._real_transport_store(self.db, 0.25, resolver=resolver)
        with self.assertRaises(CallbackError):
            store.subscribe(
                "dot-a", event_name="task.created", arguments={}, callback_url=URL, secret=SECRET
            )
        row = next(r for r in store.diagnostics() if r["outcome"] == "timeout")
        self.assertTrue(row["detail"].startswith("ph=dns;"), row)
        self.assertTrue(row["detail"].endswith(";ext=1"), row)
        self.assertNotIn("ph=external", row["detail"])

    def test_no_post_after_external_deadline(self):
        import ipaddress as ipaddress_mod

        sock = FakeSock()

        def dialer(ip, port, timeout):
            time.sleep(0.4)
            return sock

        store = self._real_transport_store(
            self.db, 0.15,
            resolver=lambda h, p: [ipaddress_mod.ip_address("8.8.8.8")],
            dialer=dialer,
        )
        with self.assertRaises(CallbackError):
            store.subscribe(
                "dot-a", event_name="task.created", arguments={}, callback_url=URL, secret=SECRET
            )
        time.sleep(0.6)  # abandoned transport thread reaches its send check
        self.assertEqual(sock.sent, b"")

    def test_single_tracker_class_one_signed_post_verify_and_deliver(self):
        import ipaddress as ipaddress_mod

        from dot_bridge import store as store_mod
        from dot_bridge.webhooks import PhaseTracker as WebhooksTracker
        from dot_bridge.webhooks import deliver_event, verify_callback

        self.assertIs(store_mod.PhaseTracker, WebhooksTracker)

        socks = []

        def dialer(ip, port, timeout):
            s = FakeSock()
            socks.append(s)
            return s

        def resolver(host, port):
            return [ipaddress_mod.ip_address("8.8.8.8")]

        def verify_fn(url, secret, subscription_id, timeout, tracker=None):
            return verify_callback(
                url, secret, timeout=timeout, subscription_id=subscription_id,
                resolver=resolver, dialer=dialer, tls_wrap=lambda s, h, t: s,
                tracker=tracker,
            )

        def deliver_fn(url, secret, event_id, body, subscription_id, previous, timeout, tracker=None):
            return deliver_event(
                url, secret, event_id, body, previous_secret=previous,
                timeout=timeout, subscription_id=subscription_id,
                resolver=resolver, dialer=dialer, tls_wrap=lambda s, h, t: s,
                tracker=tracker,
            )

        cfg = BridgeConfig(
            db_path=str(self.db), http_timeout_s=5.0,
            default_target_subject="dot-a",
            jwt_allowed_subjects=frozenset({"dot-a", "dot-b"}),
        )
        store = BridgeStore(cfg, verify_fn=verify_fn, deliver_fn=deliver_fn)
        result = store.subscribe(
            "dot-a", event_name="task.created", arguments={}, callback_url=URL, secret=SECRET
        )
        self.assertTrue(result["id"].startswith("sub_"))
        posts = [s.sent.count(b"POST ") for s in socks]
        self.assertEqual(posts, [1])  # exactly one signed POST for verification
        store.submit("s", idempotency_key="k1", text=SNAP)
        summary = store.deliver_pending()
        self.assertEqual(summary["delivered"], 1)
        posts = [s.sent.count(b"POST ") for s in socks]
        self.assertEqual(posts, [1, 1])  # exactly one more POST, no retry

    def test_unexpected_exception_type_and_phase_detail(self):
        def boom(url, secret, subscription_id, timeout):
            raise RuntimeError(f"boom {secret} {url}")

        cfg = BridgeConfig(
            db_path=str(self.db),
            default_target_subject="dot-a",
            jwt_allowed_subjects=frozenset({"dot-a"}),
        )
        store = BridgeStore(
            cfg, verify_fn=boom, deliver_fn=self.transport.deliver
        )
        with self.assertRaises(CallbackError) as ctx:
            store.subscribe(
                "dot-a", event_name="task.created", arguments={}, callback_url=URL, secret=SECRET
            )
        self.assertEqual(ctx.exception.reason, "verification_failed")
        rows = store.diagnostics()
        row = next(r for r in rows if r["outcome"] == "verification_failed")
        self.assertEqual(row["detail"], "ph=external;fam=none;c=0/0;ms=0;ty=runtime")
        blob = json.dumps(rows)
        self.assertNotIn("boom", blob)
        self.assertNotIn(SECRET, blob)
        self.assertNotIn(URL, blob)

    def test_unexpected_transport_exception_phase_detail(self):
        import ipaddress as ipaddress_mod

        class BrokenSock(FakeSock):
            def sendall(self, data):
                raise AttributeError("sock has no sendall here")

        sock = BrokenSock()
        store = self._real_transport_store(
            self.db, 5.0,
            resolver=lambda h, p: [ipaddress_mod.ip_address("8.8.8.8")],
            dialer=lambda ip, p, t: sock,
            tls_wrap=lambda s, h, t: s,
        )
        with self.assertRaises(CallbackError) as ctx:
            store.subscribe(
                "dot-a", event_name="task.created", arguments={}, callback_url=URL, secret=SECRET
            )
        self.assertEqual(ctx.exception.reason, "verification_failed")
        rows = store.diagnostics()
        row = next(r for r in rows if r["outcome"] == "verification_failed")
        self.assertTrue(row["detail"].startswith("ph=send;"), row)
        self.assertIn(";ty=attribute", row["detail"])

    def test_write_failure_does_not_break_protocol(self):
        conn = sqlite3.connect(str(self.db))
        conn.execute("DROP TABLE diagnostics")
        conn.commit()
        conn.close()
        self.assertFalse(self.store.record_diagnostic("initialize", "ok", "received", "ok"))
        result = self.subscribe()  # protocol path unaffected
        self.assertTrue(result["id"].startswith("sub_"))


def _b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _rsa_jwk(key, kid="key-1"):
    numbers = key.public_key().public_numbers()
    def enc(n):
        return _b64u(n.to_bytes((n.bit_length() + 7) // 8, "big"))
    return {"keys": [{"kid": kid, "kty": "RSA", "alg": "RS256", "n": enc(numbers.n), "e": enc(numbers.e)}]}


def _sign(payload, key, kid="key-1", alg="RS256", header_over=None):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding

    header = {"alg": alg, "typ": "JWT", "kid": kid}
    if header_over:
        header.update(header_over)
    signing = _b64u(json.dumps(header, separators=(",", ":")).encode()) + "." + _b64u(
        json.dumps(payload, separators=(",", ":")).encode()
    )
    if alg == "none":
        return signing + "."
    if alg == "HS256":
        import hashlib, hmac
        sig = hmac.new(b"shared-secret", signing.encode(), hashlib.sha256).digest()
        return signing + "." + _b64u(sig)
    sig = key.sign(signing.encode(), padding.PKCS1v15(), hashes.SHA256())
    return signing + "." + _b64u(sig)


class JwtAuth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cryptography.hazmat.primitives.asymmetric import rsa

        cls.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cls.other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cls.jwks = _rsa_jwk(cls.key)

    def verifier(self, clock=lambda: 1_700_000_000.0, fetcher=None):
        cfg = BridgeConfig(
            db_path=":memory:",
            jwt_issuer="https://issuer.example/",
            jwt_audience="dot-bridge",
            jwt_jwks_url="https://issuer.example/jwks.json",
            jwt_allowed_subjects=frozenset({"dot-user-a"}),
            jwt_leeway_s=0,
        )
        return TokenVerifier(cfg, jwks_fetcher=fetcher or (lambda url: self.jwks), clock=clock)

    def payload(self, **over):
        base = {"iss": "https://issuer.example/", "aud": "dot-bridge", "sub": "dot-user-a", "exp": 1_700_000_600, "scope": "dotbridge:access"}
        base.update(over)
        return base

    def test_valid_token(self):
        token = _sign(self.payload(), self.key)
        self.assertEqual(self.verifier().verify(f"Bearer {token}"), "dot-user-a")

    def test_rejections_fail_closed(self):
        v = self.verifier()
        cases = [
            None,
            "Bearer garbage",
            "Bearer " + _sign(self.payload(), self.key, alg="none"),
            "Bearer " + _sign(self.payload(), self.key, alg="HS256"),
            "Bearer " + _sign(self.payload(), self.other),
            "Bearer " + _sign(self.payload(iss="https://evil.example/"), self.key),
            "Bearer " + _sign(self.payload(aud="other"), self.key),
            "Bearer " + _sign(self.payload(sub="dot-user-b"), self.key),
            "Bearer " + _sign(self.payload(scope=""), self.key),
            "Bearer " + _sign(self.payload(scope="other:scope"), self.key),
            "Bearer " + _sign(self.payload(exp=1_699_999_000), self.key),
        ]
        for header in cases:
            with self.assertRaises(Exception, msg=str(header)[:40]):
                v.verify(header)

    def test_unconfigured_and_jwks_failure_fail_closed(self):
        plain = TokenVerifier(BridgeConfig(db_path=":memory:"))
        with self.assertRaises(Exception):
            plain.verify("Bearer whatever")
        def boom(url):
            raise OSError("down")
        token = _sign(self.payload(), self.key)
        with self.assertRaises(Exception):
            self.verifier(fetcher=boom).verify(f"Bearer {token}")


class ChallengeMetadataUrlTests(unittest.TestCase):
    """PRMD resource vs advertised metadata URL are split deliberately."""

    def test_default_rfc9728_derivation(self):
        from dot_bridge.http_server import _www_authenticate

        cfg = BridgeConfig(
            resource_id="https://bridge.example.com/v1/mcp/tunnel_test",
        )
        self.assertEqual(
            _www_authenticate(cfg).decode(),
            'Bearer resource_metadata="https://bridge.example.com'
            '/.well-known/oauth-protected-resource/v1/mcp/tunnel_test"'
            ', scope="dotbridge:access"',
        )

    def test_explicit_local_metadata_url_wins(self):
        from dot_bridge.http_server import _www_authenticate, protected_resource_metadata

        cfg = BridgeConfig(
            resource_id="https://dot-bridge.example.com/mcp",
            resource_metadata_url="http://127.0.0.1:8801/.well-known/oauth-protected-resource/mcp",
        )
        challenge = _www_authenticate(cfg).decode()
        self.assertEqual(
            challenge,
            'Bearer resource_metadata="http://127.0.0.1:8801'
            '/.well-known/oauth-protected-resource/mcp"'
            ', scope="dotbridge:access"',
        )
        self.assertNotIn("dot-bridge.example.com", challenge)
        # PRMD still publishes the HTTPS identifier as the resource.
        self.assertEqual(
            protected_resource_metadata(cfg)["resource"],
            "https://dot-bridge.example.com/mcp",
        )

    def test_resource_metadata_url_from_env(self):
        cfg = BridgeConfig.from_env({
            "DOT_BRIDGE_RESOURCE_ID": "https://dot-bridge.example.com/mcp",
            "DOT_BRIDGE_RESOURCE_METADATA_URL": " http://127.0.0.1:8801/.well-known/oauth-protected-resource/mcp ",
        })
        self.assertEqual(
            cfg.resource_metadata_url,
            "http://127.0.0.1:8801/.well-known/oauth-protected-resource/mcp",
        )
        self.assertEqual(BridgeConfig.from_env({}).resource_metadata_url, "")


class HttpSurface(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "bridge.sqlite3"
        from cryptography.hazmat.primitives.asymmetric import rsa

        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.jwks = _rsa_jwk(self.key)
        self.transport = FakeTransport()
        cfg = BridgeConfig(
            db_path=str(self.db),
            jwt_issuer="https://issuer.example/",
            jwt_audience="dot-bridge",
            jwt_jwks_url="https://issuer.example/jwks.json",
            jwt_allowed_subjects=frozenset({"dot-user-a", "dot-user-b"}),
            jwt_leeway_s=0,
            resource_id="https://bridge.example.com/v1/mcp/tunnel_test",
            resource_metadata_url="http://127.0.0.1:8801/.well-known/oauth-protected-resource/v1/mcp/tunnel_test",
            default_target_subject="dot-user-a",
            http_host="127.0.0.1",
            http_port=0,
            max_request_bytes=4096,
            delivery_enabled=False,
        )
        self.cfg = cfg
        self.store = BridgeStore(cfg, verify_fn=self.transport.verify, deliver_fn=self.transport.deliver)
        self.verifier = TokenVerifier(cfg, jwks_fetcher=lambda url: self.jwks)
        self.token_a = _sign(
            {"iss": "https://issuer.example/", "aud": "dot-bridge", "sub": "dot-user-a", "exp": 4_000_000_000, "scope": "dotbridge:access"},
            self.key,
        )
        self.token_b = _sign(
            {"iss": "https://issuer.example/", "aud": "dot-bridge", "sub": "dot-user-b", "exp": 4_000_000_000, "scope": "dotbridge:access"},
            self.key,
        )

    def _start(self):
        import uvicorn
        from dot_bridge.http_server import build_app

        app, _ = build_app(self.store, self.verifier, self.cfg)
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        for _ in range(100):
            if self.server.started:
                break
            time.sleep(0.05)
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        import httpx

        self.http = httpx.Client(base_url=self.base, timeout=15)
        self.addCleanup(self._stop)

    def _stop(self):
        self.server.should_exit = True
        self.thread.join(timeout=10)

    def rpc(self, method, params=None, token=None, headers=None, req_id=1):
        hdrs = dict(headers or {})
        if token:
            hdrs["Authorization"] = f"Bearer {token}"
        return self.http.post(
            "/mcp", json={"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}, headers=hdrs
        )

    def test_full_http_flow_and_auth(self):
        self._start()
        # unauthenticated rejected, even with a spoofed principal header
        resp = self.rpc("tools/list", headers={"x-bridge-principal": "dot-user-a"})
        self.assertEqual(resp.status_code, 401)
        diag = self.store.diagnostics()
        self.assertTrue(any(
            r["stage"] == "auth" and r["method"] == "other" and r["outcome"] == "missing_token"
            for r in diag
        ))
        self.assertNotIn(self.token_a, json.dumps(diag))
        resp = self.rpc("tools/list", token="invalid.invalid.invalid")
        self.assertEqual(resp.status_code, 401)
        challenge = resp.headers.get("www-authenticate", "")
        # RFC 6750/9728 exact form: "Bearer resource_metadata=…", well-known
        # inserted between host and the full resource path (not just /mcp)
        expected_challenge = (
            'Bearer resource_metadata="http://127.0.0.1:8801'
            '/.well-known/oauth-protected-resource/v1/mcp/tunnel_test"'
            ', scope="dotbridge:access"'
        )
        self.assertEqual(challenge, expected_challenge)
        prm = self.http.get("/.well-known/oauth-protected-resource/v1/mcp/tunnel_test")
        self.assertEqual(prm.status_code, 200)
        doc = prm.json()
        self.assertEqual(doc["resource"], "https://bridge.example.com/v1/mcp/tunnel_test")
        self.assertEqual(doc["authorization_servers"], ["https://issuer.example/"])
        self.assertEqual(doc["scopes_supported"], ["dotbridge:access"])
        self.assertTrue(self.http.get("/healthz").json()["status"] == "ok")
        self.assertEqual(self.http.get("/readyz").status_code, 200)

        init = self.rpc(
            "initialize",
            {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
            token=self.token_a,
        )
        self.assertEqual(init.status_code, 200, init.text)
        caps = init.json()["result"]["capabilities"]
        self.assertIn("events", caps)

        tools = self.rpc("tools/list", token=self.token_a).json()["result"]["tools"]
        self.assertEqual({t["name"] for t in tools}, {"claim", "report", "snapshot"})

        events = self.rpc("events/list", token=self.token_a).json()["result"]["events"]
        self.assertEqual([e["name"] for e in events], ["task.created"])

        sub_resp = self.rpc(
            "events/subscribe",
            {
                "name": "task.created",
                "arguments": {},
                "delivery": {"mode": "webhook", "url": URL, "secret": SECRET},
                "cursor": None,
            },
            token=self.token_a,
            req_id=7,
        )
        self.assertEqual(sub_resp.status_code, 200, sub_resp.text)
        sub = sub_resp.json()["result"]
        self.assertEqual(self.transport.verify_calls[-1]["subscription_id"], sub["id"])

        bad = self.rpc(
            "events/subscribe",
            {
                "name": "task.created",
                "arguments": {},
                "delivery": {"mode": "webhook", "url": URL, "secret": "whsec_bad"},
            },
            token=self.token_a,
            req_id=8,
        )
        self.assertEqual(bad.json()["error"]["code"], -32015)
        self.assertEqual(bad.json()["error"]["data"]["reason"], "invalid_secret")

        task = self.store.submit("opencode-sender", idempotency_key="k1", text=SNAP)["task_id"]
        # claim by ID by the non-target subject over HTTP must not bypass the gate
        foreign_claim = self.rpc(
            "tools/call",
            {"name": "claim", "arguments": {"task_id": task}},
            token=self.token_b,
        )
        fc = foreign_claim.json()
        self.assertTrue("error" in fc or fc.get("result", {}).get("isError"), fc)
        self.assertEqual(self.store.status("opencode-sender", task)["state"], "queued")
        # claim via HTTP as dot-user-a but spoof header claiming dot-user-b: principal stays A
        claim_resp = self.rpc(
            "tools/call",
            {"name": "claim", "arguments": {"task_id": task}},
            token=self.token_a,
            headers={"x-bridge-principal": "dot-user-b"},
        )
        self.assertEqual(claim_resp.status_code, 200, claim_resp.text)
        claimed = claim_resp.json()["result"]["structuredContent"]
        if set(claimed) == {"result"}:
            claimed = claimed["result"]
        self.assertEqual(claimed["snapshot"], SNAP)
        # foreign report by B rejected (tool error), owner report succeeds
        foreign = self.rpc(
            "tools/call",
            {"name": "report", "arguments": {"task_id": task, "lease_token": claimed["lease_token"], "result": RESP}},
            token=self.token_b,
        )
        fjson = foreign.json()
        self.assertTrue("error" in fjson or fjson.get("result", {}).get("isError"), fjson)
        self.assertEqual(self.store.result("opencode-sender", task)["state"], "claimed")
        ok = self.rpc(
            "tools/call",
            {"name": "report", "arguments": {"task_id": task, "lease_token": claimed["lease_token"], "result": RESP}},
            token=self.token_a,
        )
        ok_data = ok.json()["result"]["structuredContent"]
        if set(ok_data) == {"result"}:
            ok_data = ok_data["result"]
        self.assertEqual(ok_data["state"], "reported")

        # oversize envelope rejected before dispatch
        big = self.rpc("tools/list", {"pad": "x" * 8192}, token=self.token_a)
        self.assertEqual(big.status_code, 413)

        unsub = self.rpc(
            "events/unsubscribe",
            {"name": "task.created", "arguments": {}, "delivery": {"mode": "webhook", "url": URL}},
            token=self.token_a,
        )
        self.assertEqual(unsub.json()["result"], {})

    def test_tool_level_auth_meta_and_no_fake_discover(self):
        self._start()
        task = self.store.submit("opencode-sender", idempotency_key="k1", text=SNAP)["task_id"]
        tools = self.rpc("tools/list", token=self.token_a).json()["result"]["tools"]
        for tool in tools:
            schemes = tool["_meta"]["securitySchemes"]
            self.assertEqual(schemes, [{"type": "oauth2", "scopes": ["dotbridge:access"]}])
        # server/discover must not claim unsupported protocol 2026-07-28
        disc = self.rpc("server/discover", token=self.token_a)
        self.assertNotIn("2026-07-28", disc.text)
        # store-level subject revocation (separate store config) surfaces as
        # tool error + www_authenticate meta, while transport 401 stays intact
        import httpx
        import uvicorn
        from dataclasses import replace as dc_replace
        from dot_bridge.http_server import build_app

        store2 = BridgeStore(
            dc_replace(self.cfg, jwt_allowed_subjects=frozenset({"dot-user-b"})),
            verify_fn=self.transport.verify,
            deliver_fn=self.transport.deliver,
        )
        app2, _ = build_app(store2, self.verifier, self.cfg)
        server2 = uvicorn.Server(uvicorn.Config(app2, host="127.0.0.1", port=0, log_level="error"))
        thread2 = threading.Thread(target=server2.run, daemon=True)
        thread2.start()
        try:
            for _ in range(100):
                if server2.started:
                    break
                time.sleep(0.05)
            port2 = server2.servers[0].sockets[0].getsockname()[1]
            with httpx.Client(base_url=f"http://127.0.0.1:{port2}", timeout=15) as client:
                resp = client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                          "params": {"name": "claim", "arguments": {"task_id": task}}},
                    headers={"Authorization": f"Bearer {self.token_a}"},
                )
        finally:
            server2.should_exit = True
            thread2.join(timeout=10)
        payload = resp.json()
        self.assertIn("result", payload, resp.text)
        result = payload["result"]
        self.assertTrue(result["isError"], resp.text)
        meta_value = result["_meta"]["mcp/www_authenticate"]
        self.assertEqual(
            meta_value,
            'Bearer resource_metadata="http://127.0.0.1:8801'
            '/.well-known/oauth-protected-resource/v1/mcp/tunnel_test"'
            ', scope="dotbridge:access"',
        )

    def test_real_mcp_client_flow(self):
        self._start()
        task = self.store.submit("opencode-sender", idempotency_key="k1", text=SNAP)["task_id"]

        async def run():
            from mcp import ClientSession
            from mcp.client.streamable_http import streamablehttp_client

            headers = {"Authorization": f"Bearer {self.token_a}"}
            async with streamablehttp_client(f"{self.base}/mcp", headers=headers) as (read, write, _sid):
                async with ClientSession(read, write) as session:
                    init = await session.initialize()
                    self.assertIn("events", str(init.capabilities))
                    tools = await session.list_tools()
                    for tool in tools.tools:
                        schemes = (tool.meta or {}).get("securitySchemes") or []
                        self.assertEqual(
                            schemes, [{"type": "oauth2", "scopes": ["dotbridge:access"]}]
                        )
                    claimed = await session.call_tool("claim", {"task_id": task})
                    data = claimed.structuredContent
                    if set(data) == {"result"}:
                        data = data["result"]
                    self.assertEqual(data["snapshot"], SNAP)
                    reported = await session.call_tool(
                        "report",
                        {"task_id": task, "lease_token": data["lease_token"], "result": RESP},
                    )
                    self.assertFalse(reported.isError, reported.content)

        asyncio.run(run())

    def test_disconnect_rehearsal(self):
        self._start()
        self.rpc("tools/list", token=self.token_a)
        self._stop()
        with self.assertRaises(Exception):
            self.http.get("/healthz", timeout=3)


class SenderStdio(unittest.TestCase):
    def test_stdio_discovery_and_roundtrip(self):
        async def run():
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client

            with TemporaryDirectory() as tmp:
                params = StdioServerParameters(
                    command=sys.executable,
                    args=["-m", "dot_bridge.sender"],
                    cwd=str(Path(__file__).resolve().parent.parent),
                    env={
                        "DOT_BRIDGE_DB_PATH": str(Path(tmp) / "b.sqlite3"),
                        "DOT_BRIDGE_SENDER_PRINCIPAL": "opencode-sender",
                        "DOT_BRIDGE_TARGET_SUBJECT": "dot-user-a",
                        "DOT_BRIDGE_ALLOWED_SUBJECTS": "dot-user-a",
                        "PATH": "",
                    },
                )
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        tools = await session.list_tools()
                        names = {t.name for t in tools.tools}
                        self.assertEqual(names, {"submit", "status", "result", "cancel"})

                        def tool_data(res):
                            if getattr(res, "structuredContent", None):
                                data = res.structuredContent
                                return data["result"] if set(data) == {"result"} else data
                            return json.loads(res.content[0].text)

                        # arbitrary text under kind=synthetic is rejected over real stdio
                        rejected = await session.call_tool(
                            "submit",
                            {"text": "arbitrary project text", "idempotency_key": "bad1"},
                        )
                        self.assertTrue(rejected.isError, rejected.content)
                        submitted = await session.call_tool(
                            "submit",
                            {"text": SNAP, "idempotency_key": "s1"},
                        )
                        self.assertFalse(submitted.isError, submitted.content)
                        data = tool_data(submitted)
                        self.assertEqual(data["state"], "queued")
                        status = await session.call_tool("status", {"task_id": data["task_id"]})
                        self.assertEqual(tool_data(status)["state"], "queued")
                        result = await session.call_tool("result", {"task_id": data["task_id"]})
                        self.assertIsNone(tool_data(result)["result"])

        asyncio.run(run())

    def test_stdio_allowlist_outbox_regression(self):
        """Real separate stdio sender process (env per example) + separate
        HTTP store with an active subscription: correct config -> outbox=1;
        empty/foreign allowlist -> refusal before any write."""
        async def run():
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client

            def tool_data(res):
                if getattr(res, "structuredContent", None):
                    data = res.structuredContent
                    return data["result"] if set(data) == {"result"} else data
                return json.loads(res.content[0].text)

            with TemporaryDirectory() as tmp:
                db_path = str(Path(tmp) / "b.sqlite3")
                transport = FakeTransport()
                cfg = BridgeConfig(
                    db_path=db_path,
                    default_target_subject="dot-user-a",
                    jwt_allowed_subjects=frozenset({"dot-user-a", "dot-other"}),
                )
                http_store = BridgeStore(
                    cfg, verify_fn=transport.verify, deliver_fn=transport.deliver
                )
                http_store.subscribe(
                    "dot-user-a", event_name="task.created", arguments={},
                    callback_url=URL, secret=SECRET,
                )

                def make_params(extra_env):
                    env = {
                        "DOT_BRIDGE_DB_PATH": db_path,
                        "DOT_BRIDGE_SENDER_PRINCIPAL": "opencode-sender",
                        "DOT_BRIDGE_TARGET_SUBJECT": "dot-user-a",
                        "PATH": "",
                    }
                    env.update(extra_env)
                    return StdioServerParameters(
                        command=sys.executable,
                        args=["-m", "dot_bridge.sender"],
                        cwd=str(Path(__file__).resolve().parent.parent),
                        env=env,
                    )

                async with stdio_client(
                    make_params({"DOT_BRIDGE_ALLOWED_SUBJECTS": "dot-user-a,dot-other"})
                ) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        submitted = await session.call_tool(
                            "submit", {"text": SNAP, "idempotency_key": "k1"}
                        )
                        self.assertFalse(submitted.isError, submitted.content)
                        task_id = tool_data(submitted)["task_id"]
                        self.assertEqual(len(http_store.outbox_rows()), 1)
                        # correct repeat: same id, no duplicate job/event
                        again = await session.call_tool(
                            "submit", {"text": SNAP, "idempotency_key": "k1"}
                        )
                        self.assertFalse(tool_data(again)["created"])
                        self.assertEqual(tool_data(again)["task_id"], task_id)
                        self.assertEqual(len(http_store.outbox_rows()), 1)
                        # same key, different (allowed) target: conflict, no write
                        diff = await session.call_tool(
                            "submit",
                            {"text": SNAP, "idempotency_key": "k1", "target_subject": "dot-other"},
                        )
                        self.assertTrue(diff.isError, diff.content)
                        # foreign target not in allowlist: refused before write
                        foreign = await session.call_tool(
                            "submit",
                            {"text": SNAP, "idempotency_key": "k2", "target_subject": "dot-stranger"},
                        )
                        self.assertTrue(foreign.isError, foreign.content)
                        self.assertIn("target_not_allowed", foreign.content[0].text)
                        self.assertEqual(len(http_store.outbox_rows()), 1)
                        # status remains available
                        status = await session.call_tool("status", {"task_id": task_id})
                        self.assertFalse(status.isError, status.content)

                # empty allowlist in a separate sender process: refused, no job
                async with stdio_client(make_params({})) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        names = {t.name for t in (await session.list_tools()).tools}
                        self.assertIn("submit", names)
                        rejected = await session.call_tool(
                            "submit", {"text": SNAP, "idempotency_key": "k3"}
                        )
                        self.assertTrue(rejected.isError, rejected.content)
                        self.assertIn("target_not_allowed", rejected.content[0].text)

                conn = sqlite3.connect(db_path)
                try:
                    job_count = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
                finally:
                    conn.close()
                self.assertEqual(job_count, 1)
                self.assertEqual(len(http_store.outbox_rows()), 1)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""SQLite-backed bridge queue: jobs, subscriptions, outbox, deliveries.

Autonomous storage only -- never the Manager database. One writer via
transactions + busy_timeout; ``claim`` is an atomic conditional update.
"""

from __future__ import annotations

import base64
import binascii
import concurrent.futures
import hashlib
import inspect
import socket
import ssl
import threading
import hmac
import json
import re
import secrets
import sqlite3
import time
import uuid
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from .config import BridgeConfig
from .errors import (
    AuthError,
    BridgeError,
    CallbackError,
    ConflictError,
    JobNotAvailableError,
    LeaseError,
    LimitError,
    NotFoundError,
    PolicyError,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    sender_principal TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    kind TEXT NOT NULL,
    label TEXT,
    target_principal TEXT NOT NULL DEFAULT '',
    snapshot TEXT NOT NULL,
    state TEXT NOT NULL,
    result TEXT,
    report_key TEXT,
    lease_principal TEXT,
    lease_token_hash TEXT,
    lease_expires_at REAL,
    claim_count INTEGER NOT NULL DEFAULT 0,
    deadline_at REAL NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE(sender_principal, idempotency_key)
);
CREATE TABLE IF NOT EXISTS subscriptions (
    id TEXT PRIMARY KEY,
    principal TEXT NOT NULL,
    event_name TEXT NOT NULL,
    canonical_arguments TEXT NOT NULL,
    callback_url TEXT NOT NULL,
    signing_secret TEXT NOT NULL,
    previous_secret TEXT,
    previous_until REAL,
    active INTEGER NOT NULL DEFAULT 1,
    expires_at REAL NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE(principal, event_name, canonical_arguments, callback_url)
);
CREATE TABLE IF NOT EXISTS outbox (
    event_id TEXT PRIMARY KEY,
    subscription_id TEXT NOT NULL REFERENCES subscriptions(id),
    job_id TEXT NOT NULL REFERENCES jobs(id),
    body BLOB NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL,
    last_status INTEGER,
    last_reason TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS delivery_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    subscription_id TEXT NOT NULL,
    attempted_at REAL NOT NULL,
    outcome TEXT NOT NULL,
    status INTEGER,
    reason TEXT
);
CREATE TABLE IF NOT EXISTS verification_cache (
    principal TEXT NOT NULL,
    callback_url TEXT NOT NULL,
    secret_hash TEXT NOT NULL,
    verified_at REAL NOT NULL,
    PRIMARY KEY(principal, callback_url, secret_hash)
);
CREATE TABLE IF NOT EXISTS diagnostics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    method TEXT NOT NULL,
    auth TEXT NOT NULL,
    stage TEXT NOT NULL,
    outcome TEXT NOT NULL,
    status INTEGER,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_state_deadline ON jobs(state, deadline_at);
CREATE INDEX IF NOT EXISTS idx_outbox_due ON outbox(state, next_attempt_at);
"""

TERMINAL_DELIVERY_STATUSES = {410, 413}
TASK_CREATED = "task.created"

# Diagnostics journal vocabulary: fixed names/outcomes only. Nothing else
# (no URLs, ids, headers, payloads, exception text) is ever stored.
DIAG_METHODS = {"initialize", "tools/list", "events/list", "events/subscribe", "events/unsubscribe", "other"}
DIAG_STAGES = {"receive", "auth", "received", "callback_verify", "delivery", "dispatch", "other"}
DIAG_REASONS = {
    "ok", "other", "timeout", "too_large", "verification_failed",
    "invalid_url", "invalid_secret", "invalid_subscription", "invalid_event_id",
    "invalid_body", "payload_too_large", "invalid_timeout", "dns_failed",
    "non_public_address", "connect_failed", "tls_failed", "redirect", "http_error",
    "challenge_failed", "response_too_large", "protocol_error", "transport_error",
    "unknown_event", "invalid_arguments", "invalid_ttl", "invalid_delivery",
    "missing_token", "malformed_token", "bad_algorithm", "missing_kid",
    "unknown_key", "invalid_key", "jwks_unavailable", "bad_signature",
    "bad_issuer", "bad_audience", "token_expired", "token_not_yet_valid",
    "subject_not_allowed", "insufficient_scope", "auth_unconfigured",
    "delivered", "retry", "dead", "cancelled", "subject_not_allowed",
}
DIAG_MAX_ROWS = 200
# Fixed classification tokens for non_public_address diagnostics ONLY.
DIAG_HOST_CLASSES = {
    "api_openai_com", "chatgpt_com", "sub_openai_com", "sub_chatgpt_com",
    "openai_org", "other_host",
}
DIAG_BLOCKED_CLASSES = {
    "fake_ip_198_18_15", "loopback", "private", "ipv6_ula", "special_other",
}


def diag_detail(host_class, blocked_classes) -> str | None:
    """Build the only journal detail allowed: fixed category tokens."""
    if host_class not in DIAG_HOST_CLASSES:
        return None
    blocked = sorted({b for b in (blocked_classes or ()) if b in DIAG_BLOCKED_CLASSES})
    if not blocked:
        return None
    return f"h={host_class};a={','.join(blocked)}"


DIAG_PHASES = {"dns", "connect", "tls", "send", "read_headers", "read_body", "external"}
DIAG_FAMILIES = {"v4", "v6", "mixed", "none"}


DIAG_EXC_TYPES = {"ssl", "timeout", "os", "value", "type", "attribute", "lookup", "runtime", "other"}


def exc_type_category(exc: BaseException) -> str:
    """Fixed exception-type category only (never the exception text)."""
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return "timeout"
    if isinstance(exc, ssl.SSLError):
        return "ssl"
    if isinstance(exc, (KeyError, IndexError)):
        return "lookup"
    if isinstance(exc, AttributeError):
        return "attribute"
    if isinstance(exc, TypeError):
        return "type"
    if isinstance(exc, ValueError):
        return "value"
    if isinstance(exc, OSError):
        return "os"
    if isinstance(exc, RuntimeError):
        return "runtime"
    return "other"


def diag_phase_detail(phase, family, index, count, elapsed_ms, *, external: bool = False, exc_type: str | None = None) -> str | None:
    """Fixed phase-diagnostic tokens only: phase, IP family, candidate
    ordinal/count, phase elapsed milliseconds. No names/addresses.
    ``ext=1`` marks that the outer bounded-call timer fired (snapshot of
    the real transport phase at that moment, when available);
    ``ty=<category>`` marks an unexpected exception type."""
    if phase not in DIAG_PHASES or family not in DIAG_FAMILIES:
        return None
    if exc_type is not None and exc_type not in DIAG_EXC_TYPES:
        return None
    try:
        idx, cnt, ms = int(index), int(count), int(elapsed_ms)
    except (TypeError, ValueError):
        return None
    if idx < 0 or cnt < idx or cnt > 999 or ms < 0 or ms > 120_000:
        return None
    detail = f"ph={phase};fam={family};c={idx}/{cnt};ms={ms}"
    if external:
        detail += ";ext=1"
    if exc_type is not None:
        detail += f";ty={exc_type}"
    return detail


def diag_unexpected_detail(exc: BaseException) -> str | None:
    """Detail for an unexpected (reason-less) transport exception: fixed
    phase snapshot (attached by _bounded_call when the real transport was
    running, else ph=external) plus the fixed exception-type category."""
    phase = getattr(exc, "phase", None)
    if phase in DIAG_PHASES:
        return diag_phase_detail(
            phase,
            getattr(exc, "ip_family", "none"),
            getattr(exc, "candidate_index", 0),
            getattr(exc, "candidate_count", 0),
            getattr(exc, "phase_elapsed_ms", 0),
            exc_type=exc_type_category(exc),
        )
    return diag_phase_detail(
        "external", "none", 0, 0, 0, exc_type=exc_type_category(exc)
    )

# Before the live gate only these fixed synthetic templates (with a generated
# nonce) may pass as snapshot/result. Arbitrary text is rejected even when
# labelled kind="synthetic".
SYNTHETIC_SNAPSHOT_RE = re.compile(r"dot-bridge synthetic smoke ([A-Za-z0-9_-]{8,64})")
SYNTHETIC_RESULT_RE = re.compile(r"dot-bridge synthetic result ([A-Za-z0-9_-]{8,64})")


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def validate_whsec(secret: str) -> str:
    """Return a safe reason code or raise CallbackError(invalid_secret)."""
    if not isinstance(secret, str) or not secret.startswith("whsec_"):
        raise CallbackError("invalid signing secret", reason="invalid_secret")
    payload = secret[len("whsec_"):]
    try:
        key = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise CallbackError("invalid signing secret", reason="invalid_secret") from None
    if base64.b64encode(key).decode("ascii") != payload or not (24 <= len(key) <= 64):
        raise CallbackError("invalid signing secret", reason="invalid_secret")
    return payload


def subscription_id_for(principal: str, callback_url: str, event_name: str, arguments) -> str:
    material = "\n".join([principal, callback_url, event_name, canonical_json(arguments)])
    return "sub_" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# Single shared PhaseTracker implementation lives in webhooks (it owns
# expired()/snapshot() used by the transport send guard). Do not duplicate.
from .webhooks import PhaseTracker


def _accepts_tracker(fn: Callable) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "tracker" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _bounded_call(fn: Callable, timeout_s: float, *, what: str):
    """Run a synchronous transport call with ONE absolute deadline.

    The tracker is created before submission; the real transport shares
    that deadline (no POST after it) and updates the snapshot as phases
    advance. If the outer timer fires first (e.g. blocked DNS inside the
    transport thread), the raised CallbackError carries the snapshot
    phase marked external. Arbitrary injected functions without tracker
    support keep the plain external timeout. The abandoned thread holds
    no store locks and its result is discarded.
    """
    budget = max(0.05, float(timeout_s))
    tracker = PhaseTracker(time.monotonic() + budget)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="dot-transport")
    future = executor.submit(fn, tracker)
    try:
        return future.result(timeout=budget)
    except concurrent.futures.TimeoutError:
        snap = tracker.snapshot()
        err = CallbackError(f"{what} timed out", reason="timeout")
        if snap["started"] and snap["phase"]:
            err.phase = snap["phase"]
            err.ip_family = snap["ip_family"]
            err.candidate_index = snap["candidate_index"]
            err.candidate_count = snap["candidate_count"]
            err.phase_elapsed_ms = snap["phase_elapsed_ms"]
            err.external = True
        raise err from None
    except BaseException as exc:
        # Attach the transport phase snapshot (fixed categories only) so
        # callers can journal phase+type for unexpected exceptions too.
        try:
            snap = tracker.snapshot()
            if snap["started"] and snap["phase"] and getattr(exc, "phase", None) is None:
                exc.phase = snap["phase"]
                exc.ip_family = snap["ip_family"]
                exc.candidate_index = snap["candidate_index"]
                exc.candidate_count = snap["candidate_count"]
                exc.phase_elapsed_ms = snap["phase_elapsed_ms"]
        except Exception:
            pass
        raise
    finally:
        executor.shutdown(wait=False)


def _default_verify(url: str, secret: str, subscription_id: str, timeout: float, tracker=None) -> None:
    from .webhooks import verify_callback

    verify_callback(url, secret, timeout=timeout, subscription_id=subscription_id, tracker=tracker)


def _default_deliver(
    url: str,
    secret: str,
    event_id: str,
    body: bytes,
    subscription_id: str,
    previous_secret: str | None,
    timeout: float,
    tracker=None,
) -> int:
    from .webhooks import deliver_event

    return deliver_event(
        url,
        secret,
        event_id,
        body,
        previous_secret=previous_secret,
        timeout=timeout,
        subscription_id=subscription_id,
        tracker=tracker,
    )


class BridgeStore:
    def __init__(
        self,
        config: BridgeConfig,
        *,
        verify_fn: Callable | None = None,
        deliver_fn: Callable | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.config = config
        self.clock = clock
        self._verify_fn = verify_fn or _default_verify
        self._deliver_fn = deliver_fn or _default_deliver
        self.db_path = str(config.db_path)
        if self.db_path != ":memory:":
            parent = Path(self.db_path).expanduser().parent
            if str(parent):
                parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # -- db plumbing -------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA foreign_keys = ON")
        if self.db_path != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.executescript(SCHEMA)
            columns = {r[1] for r in conn.execute("PRAGMA table_info(jobs)").fetchall()}
            if "target_principal" not in columns:
                conn.execute(
                    "ALTER TABLE jobs ADD COLUMN target_principal TEXT NOT NULL DEFAULT ''"
                )
            diag_columns = {
                r[1] for r in conn.execute("PRAGMA table_info(diagnostics)").fetchall()
            }
            if diag_columns and "detail" not in diag_columns:
                conn.execute("ALTER TABLE diagnostics ADD COLUMN detail TEXT")
        if self.db_path != ":memory:":
            try:
                Path(self.db_path).chmod(0o600)
            except OSError:
                pass

    def table_names(self) -> set[str]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        return {r[0] for r in rows}

    def record_diagnostic(self, method, auth, stage, outcome, status=None, detail=None) -> bool:
        """Append a sanitized diagnostic row. Never raises: write failures
        must not break the protocol. Only fixed vocabulary is stored; the
        detail (non_public_address categories) is re-validated token-wise."""
        try:
            method = method if method in DIAG_METHODS else "other"
            stage = stage if stage in DIAG_STAGES else "other"
            auth = auth if auth in DIAG_REASONS else "other"
            outcome = outcome if outcome in DIAG_REASONS else "other"
            safe_status = status if isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599 else None
            safe_detail = None
            if isinstance(detail, str):
                parsed = re.fullmatch(r"h=([a-z_]+);a=([a-z0-9_,]+)", detail)
                if parsed:
                    safe_detail = diag_detail(
                        parsed.group(1), parsed.group(2).split(",")
                    )
                else:
                    phase_parsed = re.fullmatch(
                        r"ph=([a-z_]+);fam=([a-z0-9]+);c=(\d+)/(\d+);ms=(\d+)(;ext=1)?(;ty=[a-z]+)?",
                        detail,
                    )
                    if phase_parsed:
                        safe_detail = diag_phase_detail(
                            phase_parsed.group(1),
                            phase_parsed.group(2),
                            int(phase_parsed.group(3)),
                            int(phase_parsed.group(4)),
                            int(phase_parsed.group(5)),
                            external=bool(phase_parsed.group(6)),
                            exc_type=phase_parsed.group(7)[4:] if phase_parsed.group(7) else None,
                        )
            with closing(self._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO diagnostics(ts,method,auth,stage,outcome,status,detail)"
                    " VALUES(?,?,?,?,?,?,?)",
                    (self.clock(), method, auth, stage, outcome, safe_status, safe_detail),
                )
                conn.execute(
                    "DELETE FROM diagnostics WHERE id NOT IN "
                    "(SELECT id FROM diagnostics ORDER BY id DESC LIMIT ?)",
                    (DIAG_MAX_ROWS,),
                )
                conn.execute("COMMIT")
            return True
        except Exception:
            return False

    def diagnostics(self, limit: int = 50) -> list[dict]:
        """Latest diagnostics, newest first. Safe concurrent read."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT ts,method,auth,stage,outcome,status,detail FROM diagnostics"
                " ORDER BY id DESC LIMIT ?",
                (max(1, min(int(limit), DIAG_MAX_ROWS)),),
            ).fetchall()
        return [
            {
                "ts": iso(r["ts"]),
                "method": r["method"],
                "auth": r["auth"],
                "stage": r["stage"],
                "outcome": r["outcome"],
                "status": r["status"],
                "detail": r["detail"],
            }
            for r in rows
        ]

    def health(self) -> bool:
        try:
            with closing(self._connect()) as conn:
                conn.execute("SELECT 1 FROM jobs LIMIT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    # -- helpers -----------------------------------------------------------
    def _now(self, now: float | None) -> float:
        return self.clock() if now is None else now

    @staticmethod
    def _sweep(conn: sqlite3.Connection, now: float) -> None:
        conn.execute(
            "UPDATE jobs SET state='expired', lease_principal=NULL, lease_token_hash=NULL,"
            " lease_expires_at=NULL, updated_at=? WHERE state='queued' AND deadline_at<=?",
            (now, now),
        )
        conn.execute(
            "UPDATE jobs SET state='expired', lease_principal=NULL, lease_token_hash=NULL,"
            " lease_expires_at=NULL, updated_at=? WHERE state='claimed' AND deadline_at<=?",
            (now, now),
        )
        conn.execute(
            "UPDATE jobs SET state='queued', lease_principal=NULL, lease_token_hash=NULL,"
            " lease_expires_at=NULL, updated_at=? WHERE state='claimed' AND lease_expires_at<=?"
            " AND deadline_at>?",
            (now, now, now),
        )

    @staticmethod
    def _fetch_job(conn, task_id: str):
        return conn.execute("SELECT * FROM jobs WHERE id=?", (task_id,)).fetchone()

    def _owned_job(self, conn, sender: str, task_id: str):
        row = self._fetch_job(conn, task_id)
        if row is None or row["sender_principal"] != sender:
            raise NotFoundError("job not found", reason="not_found")
        return row

    def _check_subject(self, principal: str) -> None:
        """Store-level subject policy (defense in depth behind the verifier)."""
        if self.config.jwt_allowed_subjects and principal not in self.config.jwt_allowed_subjects:
            raise AuthError("subject not authorized", reason="subject_not_allowed")

    def _gate_blocked(self, row) -> bool:
        """True if a stored row must not be issued while the gate is closed:
        non-synthetic kind, or a synthetic row whose snapshot is not the
        fixed template (e.g. legacy arbitrary synthetic rows)."""
        if self.config.allow_project_materials:
            return False
        if row["kind"] not in self.config.synthetic_kinds:
            return True
        return not SYNTHETIC_SNAPSHOT_RE.fullmatch(row["snapshot"] or "")

    def _check_size(self, text: str, limit: int, what: str) -> None:
        if not isinstance(text, str):
            raise PolicyError(f"{what} must be text", reason="invalid_text")
        size = len(text.encode("utf-8"))
        if size > limit:
            raise LimitError(f"{what} exceeds configured limit", reason="too_large")

    # -- jobs: sender surface ----------------------------------------------
    def submit(
        self,
        sender: str,
        *,
        idempotency_key: str,
        text: str,
        kind: str = "synthetic",
        label: str | None = None,
        target_subject: str | None = None,
        now: float | None = None,
    ) -> dict:
        now = self._now(now)
        if not idempotency_key or not isinstance(idempotency_key, str):
            raise PolicyError("idempotency_key is required", reason="missing_idempotency_key")
        target = target_subject or self.config.default_target_subject
        if not target:
            raise PolicyError("target subject is required", reason="missing_target_subject")
        if kind not in self.config.synthetic_kinds and not self.config.allow_project_materials:
            raise PolicyError(
                "only synthetic material is allowed before the live smoke gate",
                reason="synthetic_only",
            )
        self._check_size(text, self.config.max_snapshot_bytes, "snapshot")
        if (
            kind in self.config.synthetic_kinds
            and not self.config.allow_project_materials
            and not SYNTHETIC_SNAPSHOT_RE.fullmatch(text)
        ):
            raise PolicyError(
                "synthetic snapshots must match the fixed smoke template",
                reason="synthetic_template_required",
            )
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._sweep(conn, now)
                existing = conn.execute(
                    "SELECT * FROM jobs WHERE sender_principal=? AND idempotency_key=?",
                    (sender, idempotency_key),
                ).fetchone()
                if existing is not None:
                    if (
                        existing["content_hash"] != content_hash
                        or existing["kind"] != kind
                        or existing["target_principal"] != target
                    ):
                        raise ConflictError(
                            "idempotency key reused with different content",
                            reason="idempotency_conflict",
                        )
                    conn.execute("COMMIT")
                    return {
                        "task_id": existing["id"],
                        "state": existing["state"],
                        "created": False,
                    }
                task_id = "task_" + uuid.uuid4().hex
                deadline = now + self.config.job_deadline_s
                conn.execute(
                    "INSERT INTO jobs(id,sender_principal,idempotency_key,content_hash,kind,label,"
                    "target_principal,snapshot,state,deadline_at,created_at,updated_at)"
                    " VALUES(?,?,?,?,?,?,?,?,'queued',?,?,?)",
                    (task_id, sender, idempotency_key, content_hash, kind, label, target, text, deadline, now, now),
                )
                subs = conn.execute(
                    "SELECT id,callback_url,principal FROM subscriptions WHERE event_name=? AND active=1"
                    " AND expires_at>? AND principal=? ORDER BY created_at",
                    (TASK_CREATED, now, target),
                ).fetchall()
                # Fail closed: no allow-list configured -> no event recipients.
                subs = [s for s in subs if s["principal"] in self.config.jwt_allowed_subjects]
                for sub in subs:
                    event_id = "evt_" + uuid.uuid4().hex
                    body_obj = {
                        "eventId": event_id,
                        "name": TASK_CREATED,
                        "timestamp": iso(now),
                        "data": {"task_id": task_id, "state": "queued"},
                        "cursor": None,
                    }
                    body = canonical_json(body_obj).encode("utf-8")
                    if len(body) > self.config.event_max_bytes:
                        raise LimitError("event payload too large", reason="event_too_large")
                    conn.execute(
                        "INSERT INTO outbox(event_id,subscription_id,job_id,body,next_attempt_at,"
                        "created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
                        (event_id, sub["id"], task_id, body, now, now, now),
                    )
                conn.execute("COMMIT")
                return {"task_id": task_id, "state": "queued", "created": True}
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def status(self, sender: str, task_id: str, *, now: float | None = None) -> dict:
        now = self._now(now)
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._sweep(conn, now)
                row = self._owned_job(conn, sender, task_id)
                conn.execute("COMMIT")
                return self._status_dict(row)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _status_dict(row) -> dict:
        return {
            "task_id": row["id"],
            "state": row["state"],
            "kind": row["kind"],
            "target_principal": row["target_principal"],
            "claim_count": row["claim_count"],
            "created_at": iso(row["created_at"]),
            "deadline_at": iso(row["deadline_at"]),
            "lease_expires_at": iso(row["lease_expires_at"]) if row["lease_expires_at"] else None,
        }

    def result(self, sender: str, task_id: str, *, now: float | None = None) -> dict:
        now = self._now(now)
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._sweep(conn, now)
                row = self._owned_job(conn, sender, task_id)
                if self._gate_blocked(row):
                    raise PolicyError(
                        "project results are blocked before the live smoke gate",
                        reason="synthetic_only",
                    )
                conn.execute("COMMIT")
                out = self._status_dict(row)
                out["result"] = row["result"] if row["state"] == "reported" else None
                return out
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def cancel(self, sender: str, task_id: str, *, now: float | None = None) -> dict:
        now = self._now(now)
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._sweep(conn, now)
                row = self._owned_job(conn, sender, task_id)
                if row["state"] == "reported":
                    raise ConflictError("already reported", reason="already_reported")
                if row["state"] in ("queued", "claimed"):
                    conn.execute(
                        "UPDATE jobs SET state='cancelled', lease_principal=NULL,"
                        " lease_token_hash=NULL, lease_expires_at=NULL, updated_at=?"
                        " WHERE id=? AND state IN ('queued','claimed')",
                        (now, task_id),
                    )
                    row = self._fetch_job(conn, task_id)
                conn.execute("COMMIT")
                return self._status_dict(row)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    # -- jobs: Dot surface ---------------------------------------------------
    def claim(
        self,
        principal: str,
        *,
        task_id: str | None = None,
        now: float | None = None,
    ) -> dict:
        now = self._now(now)
        self._check_subject(principal)
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._sweep(conn, now)
                if task_id:
                    row = self._fetch_job(conn, task_id)
                    if row is None:
                        raise NotFoundError("job not found", reason="not_found")
                    # Legacy rows without target_principal (migration default)
                    # are never issued: no wildcard.
                    if not row["target_principal"] or row["target_principal"] != principal:
                        raise JobNotAvailableError(
                            "job is targeted at another subject", reason="target_mismatch"
                        )
                    if self._gate_blocked(row):
                        raise JobNotAvailableError(
                            "project jobs are blocked before the live smoke gate",
                            reason="synthetic_only",
                        )
                    if row["state"] != "queued":
                        raise JobNotAvailableError(
                            "job is not available for claim", reason=f"state_{row['state']}"
                        )
                else:
                    candidates = conn.execute(
                        "SELECT * FROM jobs WHERE state='queued' AND deadline_at>?"
                        " AND target_principal=? ORDER BY created_at LIMIT 100",
                        (now, principal),
                    ).fetchall()
                    row = next((c for c in candidates if not self._gate_blocked(c)), None)
                    if row is None:
                        raise JobNotAvailableError("no queued job", reason="no_work")
                token = secrets.token_urlsafe(32)
                expires = now + self.config.lease_ttl_s
                cur = conn.execute(
                    "UPDATE jobs SET state='claimed', lease_principal=?, lease_token_hash=?,"
                    " lease_expires_at=?, claim_count=claim_count+1, updated_at=?"
                    " WHERE id=? AND state='queued' AND deadline_at>?",
                    (principal, _hash_token(token), expires, now, row["id"], now),
                )
                if cur.rowcount != 1:
                    raise JobNotAvailableError("job was claimed concurrently", reason="claim_race")
                conn.execute("COMMIT")
                return {
                    "task_id": row["id"],
                    "snapshot": row["snapshot"],
                    "kind": row["kind"],
                    "lease_token": token,
                    "lease_expires_at": iso(expires),
                    "deadline_at": iso(row["deadline_at"]),
                }
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def snapshot_for_lease(self, principal: str, task_id: str, lease_token: str, *, now=None) -> dict:
        now = self._now(now)
        self._check_subject(principal)
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._sweep(conn, now)
                row = self._fetch_job(conn, task_id)
                if row is None:
                    raise NotFoundError("job not found", reason="not_found")
                if self._gate_blocked(row):
                    raise PolicyError(
                        "project snapshots are blocked before the live smoke gate",
                        reason="synthetic_only",
                    )
                if (
                    row["state"] != "claimed"
                    or row["lease_principal"] != principal
                    or not row["lease_token_hash"]
                    or not hmac.compare_digest(row["lease_token_hash"], _hash_token(lease_token or ""))
                    or row["lease_expires_at"] is None
                    or row["lease_expires_at"] <= now
                ):
                    raise LeaseError("no valid lease", reason="lease_invalid")
                conn.execute("COMMIT")
                return {"task_id": row["id"], "snapshot": row["snapshot"], "kind": row["kind"]}
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def report(
        self,
        principal: str,
        task_id: str,
        lease_token: str,
        result_text: str,
        *,
        report_key: str | None = None,
        now: float | None = None,
    ) -> dict:
        now = self._now(now)
        self._check_subject(principal)
        self._check_size(result_text, self.config.max_result_bytes, "result")
        token_hash = _hash_token(lease_token or "")
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._fetch_job(conn, task_id)
                if row is None:
                    raise NotFoundError("job not found", reason="not_found")
                if self._gate_blocked(row):
                    raise PolicyError(
                        "project jobs are blocked before the live smoke gate",
                        reason="synthetic_only",
                    )
                if row["state"] == "reported":
                    same_key = report_key is not None and row["report_key"] == report_key
                    if (
                        row["lease_principal"] == principal
                        and row["lease_token_hash"]
                        and hmac.compare_digest(row["lease_token_hash"], token_hash)
                        and (same_key or row["result"] == result_text)
                    ):
                        conn.execute("COMMIT")
                        return {"task_id": task_id, "state": "reported", "idempotent": True}
                    raise LeaseError("job already reported by another lease", reason="already_reported")
                if row["state"] != "claimed":
                    raise LeaseError("no active lease for this job", reason="lease_invalid")
                if row["lease_principal"] != principal:
                    raise LeaseError("lease held by another principal", reason="lease_owner_mismatch")
                if not row["lease_token_hash"] or not hmac.compare_digest(row["lease_token_hash"], token_hash):
                    raise LeaseError("invalid lease token", reason="lease_invalid")
                if row["lease_expires_at"] is None or row["lease_expires_at"] <= now:
                    # Requeue/expire per policy, then reject without changes to result.
                    self._sweep(conn, now)
                    conn.execute("COMMIT")
                    raise LeaseError("lease expired", reason="lease_expired")
                if row["deadline_at"] <= now:
                    self._sweep(conn, now)
                    conn.execute("COMMIT")
                    raise LeaseError("job deadline expired", reason="lease_expired")
                if (
                    row["kind"] in self.config.synthetic_kinds
                    and not self.config.allow_project_materials
                ):
                    snap_match = SYNTHETIC_SNAPSHOT_RE.fullmatch(row["snapshot"] or "")
                    result_match = SYNTHETIC_RESULT_RE.fullmatch(result_text)
                    if (
                        snap_match is None
                        or result_match is None
                        or not hmac.compare_digest(snap_match.group(1), result_match.group(1))
                    ):
                        raise PolicyError(
                            "synthetic results must match the fixed smoke template "
                            "with the nonce of the original snapshot",
                            reason="synthetic_template_required",
                        )
                conn.execute(
                    "UPDATE jobs SET state='reported', result=?, report_key=?, updated_at=?"
                    " WHERE id=? AND state='claimed'",
                    (result_text, report_key, now, task_id),
                )
                conn.execute("COMMIT")
                return {"task_id": task_id, "state": "reported", "idempotent": False}
            except LeaseError:
                raise
            except Exception:
                conn.execute("ROLLBACK")
                raise

    # -- subscriptions -------------------------------------------------------
    def list_events(self, principal: str | None = None) -> dict:
        if principal is not None:
            self._check_subject(principal)
        return {
            "events": [
                {
                    "name": TASK_CREATED,
                    "description": "A new synthetic task snapshot was queued for review.",
                    "delivery": ["webhook"],
                    "inputSchema": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                        "additionalProperties": False,
                    },
                    "payloadSchema": {
                        "type": "object",
                        "properties": {
                            "task_id": {"type": "string"},
                            "state": {"type": "string"},
                        },
                        "required": ["task_id", "state"],
                        "additionalProperties": False,
                    },
                }
            ]
        }

    def _grant_expiry(self, ttl_ms, now: float) -> tuple[float, float]:
        cfg = self.config
        if ttl_ms is None:
            granted_ms = cfg.subscription_default_ttl_ms
        elif isinstance(ttl_ms, bool) or not isinstance(ttl_ms, (int, float)):
            raise CallbackError("invalid ttlMs", reason="invalid_ttl")
        elif ttl_ms <= 0:
            if ttl_ms == 0:
                granted_ms = cfg.subscription_default_ttl_ms
            else:
                raise CallbackError("invalid ttlMs", reason="invalid_ttl")
        else:
            granted_ms = int(ttl_ms)
        if ttl_ms is None and not cfg.allow_infinite_subscriptions:
            granted_ms = min(granted_ms, cfg.subscription_max_ttl_ms)
        granted_ms = max(cfg.subscription_min_ttl_ms, min(granted_ms, cfg.subscription_max_ttl_ms))
        expires = now + granted_ms / 1000.0
        # refreshBefore IS the granted expiry (no earlier margin), also on refresh.
        return expires, expires

    @staticmethod
    def _validate_callback_url(url: str) -> None:
        from urllib.parse import urlsplit

        if not isinstance(url, str) or not url or len(url) > 2048:
            raise CallbackError("invalid callback URL", reason="invalid_url")
        try:
            parts = urlsplit(url)
            port = parts.port
        except ValueError:
            raise CallbackError("invalid callback URL", reason="invalid_url") from None
        if parts.scheme != "https" or not parts.hostname:
            raise CallbackError("callback URL must be absolute HTTPS", reason="invalid_url")
        if parts.username is not None or parts.password is not None or parts.fragment:
            raise CallbackError("callback URL must not contain credentials or fragment", reason="invalid_url")
        if port is not None and not (1 <= port <= 65535):
            raise CallbackError("invalid callback port", reason="invalid_url")

    def subscribe(
        self,
        principal: str,
        *,
        event_name: str,
        arguments,
        callback_url: str,
        secret: str,
        ttl_ms=None,
        now: float | None = None,
    ) -> dict:
        now = self._now(now)
        self._check_subject(principal)
        if event_name != TASK_CREATED:
            raise CallbackError("unknown event", reason="unknown_event")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict) or arguments:
            raise CallbackError("task.created takes no filter arguments", reason="invalid_arguments")
        self._validate_callback_url(callback_url)
        validate_whsec(secret)
        expires_at, refresh_before = self._grant_expiry(ttl_ms, now)
        sub_id = subscription_id_for(principal, callback_url, event_name, arguments)
        secret_hash = hashlib.sha256(secret.encode("utf-8")).hexdigest()

        with closing(self._connect()) as conn:
            existing = conn.execute("SELECT * FROM subscriptions WHERE id=?", (sub_id,)).fetchone()
            cache = conn.execute(
                "SELECT verified_at FROM verification_cache WHERE principal=? AND callback_url=?"
                " AND secret_hash=?",
                (principal, callback_url, secret_hash),
            ).fetchone()
        cache_fresh = cache is not None and (now - cache["verified_at"]) <= self.config.verification_cache_s
        secret_same = existing is not None and existing["signing_secret"] == secret
        if not (cache_fresh and (existing is None or secret_same)):
            # Subscription ID is calculated before the challenge so the
            # verification request carries X-MCP-Subscription-Id.
            try:
                _bounded_call(
                    lambda tracker: self._call_verify(
                        callback_url, secret, sub_id, self.config.http_timeout_s, tracker
                    ),
                    self.config.http_timeout_s,
                    what="callback verification",
                )
                self.record_diagnostic("events/subscribe", "ok", "callback_verify", "ok")
            except CallbackError as exc:
                ext_detail = None
                if exc.reason == "timeout":
                    if getattr(exc, "phase", None):
                        ext_detail = diag_phase_detail(
                            exc.phase,
                            getattr(exc, "ip_family", "none"),
                            getattr(exc, "candidate_index", 0),
                            getattr(exc, "candidate_count", 0),
                            getattr(exc, "phase_elapsed_ms", 0),
                            external=True,
                        )
                    if ext_detail is None:
                        ext_detail = diag_phase_detail(
                            "external", "none", 0, 0, int(self.config.http_timeout_s * 1000)
                        )
                self.record_diagnostic(
                    "events/subscribe", "ok", "callback_verify", exc.reason,
                    status=getattr(exc, "status", None),
                    detail=ext_detail,
                )
                raise
            except Exception as exc:
                raw_reason = getattr(exc, "reason", None)
                fallback = not isinstance(raw_reason, str) or not raw_reason
                reason = "verification_failed" if fallback else raw_reason
                if fallback:
                    detail = diag_unexpected_detail(exc)
                elif reason == "non_public_address":
                    detail = diag_detail(
                        getattr(exc, "host_class", None), getattr(exc, "blocked_classes", ())
                    )
                else:
                    detail = diag_phase_detail(
                        getattr(exc, "phase", None),
                        getattr(exc, "ip_family", "none"),
                        getattr(exc, "candidate_index", 0),
                        getattr(exc, "candidate_count", 0),
                        getattr(exc, "phase_elapsed_ms", 0),
                    )
                self.record_diagnostic(
                    "events/subscribe", "ok", "callback_verify", reason,
                    status=getattr(exc, "status", None), detail=detail,
                )
                err = CallbackError("callback verification failed", reason=reason)
                err.status = getattr(exc, "status", None)  # numeric only, sanitized on record
                err.host_class = getattr(exc, "host_class", None)
                err.blocked_classes = getattr(exc, "blocked_classes", ())
                raise err from None

        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "INSERT INTO verification_cache(principal,callback_url,secret_hash,verified_at)"
                    " VALUES(?,?,?,?) ON CONFLICT(principal,callback_url,secret_hash)"
                    " DO UPDATE SET verified_at=excluded.verified_at",
                    (principal, callback_url, secret_hash, now),
                )
                existing = conn.execute("SELECT * FROM subscriptions WHERE id=?", (sub_id,)).fetchone()
                if existing is None:
                    conn.execute(
                        "INSERT INTO subscriptions(id,principal,event_name,canonical_arguments,"
                        "callback_url,signing_secret,active,expires_at,created_at,updated_at)"
                        " VALUES(?,?,?,?,?,?,1,?,?,?)",
                        (
                            sub_id,
                            principal,
                            event_name,
                            canonical_json(arguments),
                            callback_url,
                            secret,
                            expires_at,
                            now,
                            now,
                        ),
                    )
                else:
                    previous_secret = existing["previous_secret"]
                    previous_until = existing["previous_until"]
                    if existing["signing_secret"] != secret:
                        previous_secret = existing["signing_secret"]
                        previous_until = now + self.config.secret_rotation_window_s
                    conn.execute(
                        "UPDATE subscriptions SET signing_secret=?, previous_secret=?,"
                        " previous_until=?, active=1, expires_at=?, updated_at=? WHERE id=?",
                        (secret, previous_secret, previous_until, expires_at, now, sub_id),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return {"id": sub_id, "refreshBefore": iso(refresh_before), "cursor": None, "truncated": False}

    def unsubscribe(
        self,
        principal: str,
        *,
        event_name: str,
        arguments,
        callback_url: str,
        now: float | None = None,
    ) -> dict:
        now = self._now(now)
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise CallbackError("invalid arguments", reason="invalid_arguments")
        sub_id = subscription_id_for(principal, callback_url or "", event_name or "", arguments)
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE subscriptions SET active=0, updated_at=? WHERE id=? AND principal=?",
                    (now, sub_id, principal),
                )
                conn.execute(
                    "UPDATE outbox SET state='cancelled', updated_at=? WHERE subscription_id=?"
                    " AND state='pending'",
                    (now, sub_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return {}

    # -- outbox delivery -------------------------------------------------------
    def deliver_pending(self, *, limit: int = 20, now: float | None = None) -> dict:
        """Attempt due deliveries. DI transport; bounded per attempt."""
        now = self._now(now)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT o.*, s.callback_url, s.signing_secret, s.previous_secret,"
                " s.previous_until, s.active AS sub_active, s.expires_at AS sub_expires,"
                " s.principal AS sub_principal"
                " FROM outbox o JOIN subscriptions s ON s.id=o.subscription_id"
                " WHERE o.state='pending' AND o.next_attempt_at<=? ORDER BY o.created_at LIMIT ?",
                (now, int(limit)),
            ).fetchall()
        summary = {"attempted": 0, "delivered": 0, "dead": 0, "retry": 0, "cancelled": 0}
        for row in rows:
            event_id = row["event_id"]
            sub_id = row["subscription_id"]
            # Fail closed: empty allow-list or revoked subject -> no delivery.
            revoked_subject = row["sub_principal"] not in self.config.jwt_allowed_subjects
            if revoked_subject:
                # Subject access revoked since subscribe: deactivate the saved
                # subscription and cancel all its pending deliveries.
                with closing(self._connect()) as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(
                        "UPDATE subscriptions SET active=0, updated_at=? WHERE id=?",
                        (now, sub_id),
                    )
                    conn.execute(
                        "UPDATE outbox SET state='cancelled', updated_at=? WHERE subscription_id=?"
                        " AND state='pending'",
                        (now, sub_id),
                    )
                    conn.execute("COMMIT")
                summary["cancelled"] += 1
                continue
            if not row["sub_active"] or row["sub_expires"] <= now:
                with closing(self._connect()) as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(
                        "UPDATE outbox SET state='cancelled', updated_at=? WHERE event_id=? AND state='pending'",
                        (now, event_id),
                    )
                    conn.execute("COMMIT")
                summary["cancelled"] += 1
                continue
            body = bytes(row["body"])
            previous = row["previous_secret"] if (
                row["previous_until"] is not None and row["previous_until"] > now
            ) else None
            diag_host = None
            diag_blocked = ()
            diag_phase = None
            try:
                status = _bounded_call(
                    lambda tracker: self._deliver_with_id(row, body, previous, tracker),
                    self.config.http_timeout_s,
                    what="event delivery",
                )
                if not isinstance(status, int) or isinstance(status, bool):
                    raise CallbackError("delivery failed", reason="transport_error")
                reason = None
            except CallbackError as exc:
                status = None
                reason = exc.reason if isinstance(exc.reason, str) else "transport_error"
                diag_host = getattr(exc, "host_class", None)
                diag_blocked = getattr(exc, "blocked_classes", ())
                if reason == "timeout":
                    if getattr(exc, "phase", None):
                        diag_phase = diag_phase_detail(
                            exc.phase,
                            getattr(exc, "ip_family", "none"),
                            getattr(exc, "candidate_index", 0),
                            getattr(exc, "candidate_count", 0),
                            getattr(exc, "phase_elapsed_ms", 0),
                            external=True,
                        )
                    if diag_phase is None:
                        diag_phase = diag_phase_detail(
                            "external", "none", 0, 0, int(self.config.http_timeout_s * 1000)
                        )
            except Exception as exc:
                status = None
                r = getattr(exc, "reason", None)
                reason = r if isinstance(r, str) else "transport_error"
                diag_host = getattr(exc, "host_class", None)
                diag_blocked = getattr(exc, "blocked_classes", ())
                diag_phase = diag_phase_detail(
                    getattr(exc, "phase", None),
                    getattr(exc, "ip_family", "none"),
                    getattr(exc, "candidate_index", 0),
                    getattr(exc, "candidate_count", 0),
                    getattr(exc, "phase_elapsed_ms", 0),
                )
                if not isinstance(r, str) or not r:
                    diag_phase = diag_unexpected_detail(exc)

            attempted_at = self._now(None)
            with closing(self._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    cur = conn.execute("SELECT * FROM outbox WHERE event_id=?", (event_id,)).fetchone()
                    if cur is None or cur["state"] != "pending":
                        conn.execute("COMMIT")
                        continue
                    attempts = cur["attempts"] + 1
                    summary["attempted"] += 1
                    if status is not None and 200 <= status < 300:
                        conn.execute(
                            "UPDATE outbox SET state='delivered', attempts=?, last_status=?,"
                            " last_reason=NULL, updated_at=? WHERE event_id=?",
                            (attempts, status, attempted_at, event_id),
                        )
                        conn.execute(
                            "INSERT INTO delivery_attempts(event_id,subscription_id,attempted_at,outcome,status,reason)"
                            " VALUES(?,?,?,?,?,?)",
                            (event_id, sub_id, attempted_at, "delivered", status, None),
                        )
                        summary["delivered"] += 1
                    elif status in TERMINAL_DELIVERY_STATUSES or (
                        status is not None and 300 <= status < 400
                    ):
                        conn.execute(
                            "UPDATE outbox SET state='dead', attempts=?, last_status=?, last_reason=?,"
                            " updated_at=? WHERE event_id=?",
                            (attempts, status, "terminal_status", attempted_at, event_id),
                        )
                        conn.execute(
                            "INSERT INTO delivery_attempts(event_id,subscription_id,attempted_at,outcome,status,reason)"
                            " VALUES(?,?,?,?,?,?)",
                            (event_id, sub_id, attempted_at, "dead", status, "terminal_status"),
                        )
                        summary["dead"] += 1
                    elif attempts >= self.config.delivery_max_attempts:
                        conn.execute(
                            "UPDATE outbox SET state='dead', attempts=?, last_status=?, last_reason=?,"
                            " updated_at=? WHERE event_id=?",
                            (attempts, status, reason or "delivery_failed", attempted_at, event_id),
                        )
                        conn.execute(
                            "INSERT INTO delivery_attempts(event_id,subscription_id,attempted_at,outcome,status,reason)"
                            " VALUES(?,?,?,?,?,?)",
                            (event_id, sub_id, attempted_at, "dead", status, reason),
                        )
                        summary["dead"] += 1
                    else:
                        backoff = min(
                            self.config.delivery_backoff_cap_s,
                            self.config.delivery_backoff_base_s * (2 ** (attempts - 1)),
                        )
                        conn.execute(
                            "UPDATE outbox SET attempts=?, last_status=?, last_reason=?,"
                            " next_attempt_at=?, updated_at=? WHERE event_id=?",
                            (attempts, status, reason or "delivery_failed", attempted_at + backoff, attempted_at, event_id),
                        )
                        conn.execute(
                            "INSERT INTO delivery_attempts(event_id,subscription_id,attempted_at,outcome,status,reason)"
                            " VALUES(?,?,?,?,?,?)",
                            (event_id, sub_id, attempted_at, "retry", status, reason),
                        )
                        summary["retry"] += 1
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            diag_outcome = (
                "delivered" if (status is not None and 200 <= status < 300)
                else "dead" if summary["dead"] and attempts >= self.config.delivery_max_attempts
                else "retry" if status is not None or reason else "other"
            )
            if status in TERMINAL_DELIVERY_STATUSES or (
                status is not None and 300 <= status < 400
            ):
                diag_outcome = "dead"
            self.record_diagnostic(
                "other", "ok", "delivery", diag_outcome, status=status,
                detail=diag_detail(diag_host, diag_blocked)
                if reason == "non_public_address" else diag_phase,
            )
        return summary

    def _call_verify(self, url, secret, subscription_id, timeout, tracker):
        if _accepts_tracker(self._verify_fn):
            return self._verify_fn(url, secret, subscription_id, timeout, tracker=tracker)
        return self._verify_fn(url, secret, subscription_id, timeout)

    def _call_deliver(self, url, secret, event_id, body, subscription_id, previous_secret, timeout, tracker):
        if _accepts_tracker(self._deliver_fn):
            return self._deliver_fn(
                url, secret, event_id, body, subscription_id, previous_secret, timeout,
                tracker=tracker,
            )
        return self._deliver_fn(
            url, secret, event_id, body, subscription_id, previous_secret, timeout
        )

    def _deliver_call(self, url, secret, event_id, body, subscription_id, previous_secret, timeout):
        """Single deliver attempt via the injected/default transport."""
        return self._deliver_fn(url, secret, event_id, body, subscription_id, previous_secret, timeout)

    def _deliver_with_id(self, row, body, previous, tracker=None):
        # Default transport raises WebhookError(reason=...); propagate as-is so
        # _bounded_call timeouts stay CallbackError and others keep .reason.
        timeout = self.config.http_timeout_s
        # Event ID passed to transport must equal body eventId (asserted in tests).
        payload = json.loads(body.decode("utf-8"))
        if payload.get("eventId") != row["event_id"]:
            raise BridgeError("outbox event id mismatch", reason="event_id_mismatch")
        return self._call_deliver(
            row["callback_url"],
            row["signing_secret"],
            row["event_id"],
            body,
            row["subscription_id"],
            previous,
            timeout,
            tracker,
        )

    def outbox_rows(self) -> list[dict]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM outbox ORDER BY created_at").fetchall()
        return [dict(r) for r in rows]

    def delivery_attempts(self) -> list[dict]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM delivery_attempts ORDER BY id").fetchall()
        return [dict(r) for r in rows]

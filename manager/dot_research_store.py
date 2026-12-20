"""Durable coordination journal for Dot optimizer research cycles (task 1.2).

Lives in the Manager catalog database alongside (never instead of) the
optimizer registry. One owner + generation fencing: every mutating call
must present the current owner and generation, so a stale coordinator
cannot write after ownership moved. Intents and budget reservations are
recorded before any external action and are deduplicated by content.
"""

from __future__ import annotations

import json
import time
from contextlib import closing
from uuid import uuid4

from .dot_research_policy import PolicyError, ResearchPolicy, policy_digest, validate_policy
from .optimizer_contract import HEX64, canonical, digest

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS dot_research_cycles (
        id TEXT PRIMARY KEY, generation INTEGER NOT NULL, owner TEXT NOT NULL,
        state TEXT NOT NULL, policy_digest TEXT NOT NULL, policy TEXT NOT NULL,
        recipient TEXT NOT NULL, split_id TEXT NOT NULL, grant_name TEXT NOT NULL,
        deadline_at REAL NOT NULL,
        turns_used INTEGER NOT NULL DEFAULT 0, series_used INTEGER NOT NULL DEFAULT 0,
        variants_used INTEGER NOT NULL DEFAULT 0, compute_seconds_used REAL NOT NULL DEFAULT 0,
        payload_bytes_used INTEGER NOT NULL DEFAULT 0,
        stop_reason TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS dot_research_permissions (
        cycle_id TEXT NOT NULL REFERENCES dot_research_cycles(id),
        permission_id TEXT NOT NULL, grant_name TEXT NOT NULL, split_id TEXT NOT NULL,
        run_id TEXT NOT NULL UNIQUE, snapshot_digest TEXT NOT NULL,
        versions_digest TEXT NOT NULL, mode TEXT NOT NULL,
        PRIMARY KEY(cycle_id, permission_id))""",
    """CREATE TABLE IF NOT EXISTS dot_research_intents (
        cycle_id TEXT NOT NULL REFERENCES dot_research_cycles(id),
        seq INTEGER NOT NULL, kind TEXT NOT NULL, payload_digest TEXT NOT NULL,
        task_ref TEXT, run_ref TEXT, permission_id TEXT, generation INTEGER NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending', resolution TEXT, settled_at REAL,
        question_text TEXT, created_at REAL NOT NULL, PRIMARY KEY(cycle_id, seq),
        UNIQUE(cycle_id, kind, payload_digest))""",
    """CREATE TABLE IF NOT EXISTS dot_research_decisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        cycle_id TEXT NOT NULL REFERENCES dot_research_cycles(id),
        generation INTEGER NOT NULL, turn INTEGER NOT NULL, action TEXT NOT NULL,
        payload TEXT NOT NULL, snapshot_digest TEXT NOT NULL, created_at REAL NOT NULL,
        UNIQUE(cycle_id, turn))""",
    """CREATE TABLE IF NOT EXISTS dot_research_reservations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        cycle_id TEXT NOT NULL REFERENCES dot_research_cycles(id),
        permission_id TEXT, turns INTEGER NOT NULL DEFAULT 0,
        series INTEGER NOT NULL DEFAULT 0, variants INTEGER NOT NULL DEFAULT 0,
        compute_seconds REAL NOT NULL DEFAULT 0, payload_bytes INTEGER NOT NULL DEFAULT 0,
        idempotency_key TEXT, created_at REAL NOT NULL,
        UNIQUE(cycle_id, idempotency_key))""",
    """CREATE TABLE IF NOT EXISTS dot_research_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        cycle_id TEXT NOT NULL REFERENCES dot_research_cycles(id),
        generation INTEGER NOT NULL, ts REAL NOT NULL,
        kind TEXT NOT NULL, reason TEXT)""",
    """CREATE TABLE IF NOT EXISTS dot_research_commands (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        cycle_id TEXT NOT NULL REFERENCES dot_research_cycles(id),
        seq INTEGER NOT NULL, action TEXT NOT NULL, actor TEXT NOT NULL,
        status TEXT NOT NULL, reason TEXT, created_at REAL NOT NULL,
        updated_at REAL NOT NULL, UNIQUE(cycle_id, seq))""",
)

STATES = ("prepared", "awaiting_dot", "checking", "series", "reconciling",
          "finished", "paused", "stopped")
TERMINAL = ("finished", "stopped")
_TRANSITIONS = {
    "prepared": {"awaiting_dot", "paused", "stopped", "finished"},
    "awaiting_dot": {"checking", "paused", "stopped", "finished"},
    "checking": {"series", "awaiting_dot", "paused", "stopped", "finished"},
    "series": {"reconciling", "awaiting_dot", "paused", "stopped"},
    "reconciling": {"awaiting_dot", "checking", "paused", "stopped", "finished"},
    "paused": {"prepared", "stopped"},
    "finished": set(),
    "stopped": set(),
}
REASONS = {
    "created", "acquired", "intent_recorded", "reserved", "state_changed",
    "stop_requested", "stopped", "stopped_confirmed", "paused", "resumed", "finished",
    "budget_exhausted", "operator_stop", "revoked", "deadline", "completed",
    "no_new_action", "reconciliation_needed", "lease_expired", "sender_unavailable",
    "invalid_response", "cache_missing", "cache_timeout", "cache_unavailable",
    "memory_unavailable", "needs_reconciliation",
}
COMMAND_ACTIONS = {"start", "stop", "revoke", "resume"}
_PENDING_INTENT_KINDS = {"submit_question", "enqueue_series", "advance_series"}
INTENT_KINDS = {"submit_question", "enqueue_series", "advance_series", "inspect", "propose", "finish"}


class StoreError(ValueError):
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def _cycle_record(row) -> dict:
    return {
        "id": row["id"], "generation": row["generation"], "owner": row["owner"],
        "state": row["state"], "policy_digest": row["policy_digest"],
        "policy": json.loads(row["policy"]), "recipient": row["recipient"],
        "split_id": row["split_id"], "grant_name": row["grant_name"],
        "deadline_at": row["deadline_at"],
        "usage": {
            "turns": row["turns_used"], "series": row["series_used"],
            "variants": row["variants_used"],
            "compute_seconds": row["compute_seconds_used"],
            "payload_bytes": row["payload_bytes_used"],
        },
        "stop_reason": row["stop_reason"],
        "created_at": row["created_at"], "updated_at": row["updated_at"],
    }


class DotResearchStore:
    def __init__(self, catalog):
        self.catalog = catalog
        with self.catalog.open(True) as db:
            for statement in _SCHEMA:
                db.execute(statement)
            cols = {r[1] for r in db.execute("PRAGMA table_info(dot_research_reservations)")}
            if cols and "idempotency_key" not in cols:
                db.execute("ALTER TABLE dot_research_reservations ADD COLUMN idempotency_key TEXT")
                db.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS dot_research_reservations_key "
                    "ON dot_research_reservations(cycle_id,idempotency_key)")
            intent_cols = {r[1] for r in db.execute("PRAGMA table_info(dot_research_intents)")}
            for name, ddl in (
                ("status", "ALTER TABLE dot_research_intents ADD COLUMN status TEXT NOT NULL DEFAULT 'pending'"),
                ("resolution", "ALTER TABLE dot_research_intents ADD COLUMN resolution TEXT"),
                ("settled_at", "ALTER TABLE dot_research_intents ADD COLUMN settled_at REAL"),
                ("question_text", "ALTER TABLE dot_research_intents ADD COLUMN question_text TEXT"),
            ):
                if intent_cols and name not in intent_cols:
                    db.execute(ddl)

    def _trusted_access(self, access):
        if access is not None:
            return access
        from .optimizer_api import OptimizerAccess

        return OptimizerAccess(self.catalog)

    # -- internal helpers (must be called inside a write transaction) --
    @staticmethod
    def _event(db, cycle_id, generation, kind, reason, now):
        if reason is not None and reason not in REASONS:
            reason = "state_changed"
        db.execute(
            "INSERT INTO dot_research_events(cycle_id,generation,ts,kind,reason) VALUES(?,?,?,?,?)",
            (cycle_id, generation, now, kind, reason),
        )

    @staticmethod
    def _owned(db, cycle_id, owner, generation):
        row = db.execute("SELECT * FROM dot_research_cycles WHERE id=?", (cycle_id,)).fetchone()
        if row is None:
            raise StoreError("not_found", "цикл исследования не найден")
        if row["owner"] != owner or row["generation"] != generation:
            raise StoreError("stale_generation", "владение циклом перешло другому владельцу")
        return row

    @staticmethod
    def _check_not_expired(row, now):
        if row["deadline_at"] <= now and row["state"] not in TERMINAL:
            raise StoreError("deadline", "срок исследования истёк")

    # -- creation --
    def create_cycle(self, policy: ResearchPolicy, *, owner: str, cycle_id: str | None = None,
                     access=None, now: float | None = None) -> dict:
        now = time.time() if now is None else float(now)
        if not owner or not isinstance(owner, str) or not owner.strip():
            raise StoreError("invalid_owner", "укажите владельца цикла")
        cycle_id = cycle_id or uuid4().hex
        access = self._trusted_access(access)
        with self.catalog.open(True) as db:
            validated = validate_policy(policy, db, access, now=now, require_enabled=True)
            if db.execute("SELECT 1 FROM dot_research_cycles WHERE id=?", (cycle_id,)).fetchone():
                raise StoreError("duplicate_id", "цикл с этим ID уже существует")
            body = canonical(validated.to_dict())
            db.execute(
                """INSERT INTO dot_research_cycles(id,generation,owner,state,policy_digest,
                   policy,recipient,split_id,grant_name,deadline_at,created_at,updated_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (cycle_id, 1, owner, "prepared", policy_digest(validated), body,
                 validated.recipient, validated.split_id, validated.grant_name,
                 float(validated.deadline_at), now, now),
            )
            for perm in validated.permissions:
                db.execute(
                    """INSERT INTO dot_research_permissions(cycle_id,permission_id,grant_name,
                       split_id,run_id,snapshot_digest,versions_digest,mode)
                       VALUES(?,?,?,?,?,?,?,?)""",
                    (cycle_id, perm.permission_id, perm.grant_name, perm.split_id,
                     perm.run_id, perm.snapshot_digest, perm.versions_digest, perm.mode),
                )
            self._event(db, cycle_id, 1, "created", "created", now)
            row = db.execute("SELECT * FROM dot_research_cycles WHERE id=?", (cycle_id,)).fetchone()
            return _cycle_record(row)

    # -- ownership --
    def acquire(self, cycle_id: str, owner: str, *, now: float | None = None) -> dict:
        """Atomically take ownership; generation fences every later write."""
        now = time.time() if now is None else float(now)
        with self.catalog.open(True) as db:
            row = db.execute("SELECT * FROM dot_research_cycles WHERE id=?", (cycle_id,)).fetchone()
            if row is None:
                raise StoreError("not_found", "цикл исследования не найден")
            if row["state"] in TERMINAL:
                raise StoreError("invalid_state", "завершённый цикл нельзя захватить")
            generation = row["generation"] + 1
            db.execute(
                "UPDATE dot_research_cycles SET owner=?,generation=?,updated_at=? WHERE id=? AND generation=?",
                (owner, generation, now, cycle_id, row["generation"]),
            )
            self._event(db, cycle_id, generation, "acquired", "acquired", now)
            return _cycle_record(db.execute("SELECT * FROM dot_research_cycles WHERE id=?", (cycle_id,)).fetchone())

    # -- state machine --
    def transition(self, cycle_id, owner, generation, new_state, *, reason="state_changed",
                   now: float | None = None) -> dict:
        now = time.time() if now is None else float(now)
        if new_state not in STATES:
            raise StoreError("invalid_state", "неизвестное состояние цикла")
        with self.catalog.open(True) as db:
            row = self._owned(db, cycle_id, owner, generation)
            if new_state == "paused" and row["deadline_at"] <= now and row["state"] == "checking":
                # Only close an expired check. No new work, budget or resumable lease.
                self._event(db, cycle_id, generation, "check_expired", reason, now)
                new_state, reason = "stopped", "deadline"
            else:
                self._check_not_expired(row, now)
            if new_state not in _TRANSITIONS.get(row["state"], set()):
                raise StoreError("invalid_state", f"переход {row['state']} -> {new_state} запрещён")
            reason_code = reason if reason in REASONS else "state_changed"
            db.execute(
                "UPDATE dot_research_cycles SET state=?,stop_reason=?,updated_at=? WHERE id=?",
                (new_state, reason_code if new_state in (*TERMINAL, "paused") else None, now, cycle_id),
            )
            self._event(db, cycle_id, generation, "state_changed", reason_code, now)
            return _cycle_record(db.execute("SELECT * FROM dot_research_cycles WHERE id=?", (cycle_id,)).fetchone())

    def stop(self, cycle_id, owner, generation, *, reason="operator_stop", now: float | None = None) -> dict:
        if reason not in REASONS:
            raise StoreError("invalid_reason", "причина остановки должна быть из фиксированного списка")
        return self.transition(cycle_id, owner, generation, "stopped", reason=reason, now=now)

    # -- operator commands (durable, applied without capturing ownership) --
    def needs_reconciliation(self, cycle_id: str) -> dict:
        """Read-only сверка: pending external intents in active states or a
        pending stop request block resume. Never resolves unknown outcomes."""
        with self.catalog.open() as db:
            row = db.execute("SELECT * FROM dot_research_cycles WHERE id=?", (cycle_id,)).fetchone()
            if row is None:
                raise StoreError("not_found", "цикл исследования не найден")
            reasons = []
            pending = db.execute(
                "SELECT COUNT(*) FROM dot_research_intents WHERE cycle_id=?"
                " AND kind IN (?,?,?) AND status='pending'",
                (cycle_id, *_PENDING_INTENT_KINDS),
            ).fetchone()[0]
            if pending and row["state"] in ("awaiting_dot", "checking", "series", "reconciling", "paused"):
                reasons.append("intent_pending_reconciliation")
            stop_pending = db.execute(
                "SELECT COUNT(*) FROM dot_research_commands WHERE cycle_id=? AND action='stop' AND status='pending'",
                (cycle_id,),
            ).fetchone()[0]
            if stop_pending:
                reasons.append("stop_pending_confirmation")
            return {
                "cycle_id": cycle_id, "state": row["state"],
                "generation": row["generation"], "owner": row["owner"],
                "needs_reconciliation": bool(reasons), "reasons": reasons,
                "pending_intents": pending,
                "usage": _cycle_record(row)["usage"],
            }

    def enqueue_operator_command(self, cycle_id, action, *, actor="operator",
                                 reason=None, now: float | None = None) -> dict:
        now = time.time() if now is None else float(now)
        if action not in COMMAND_ACTIONS:
            raise StoreError("invalid_command", "неизвестное операторское действие")
        if reason is not None and reason not in REASONS:
            raise StoreError("invalid_reason", "причина должна быть из фиксированного списка")
        with self.catalog.open(True) as db:
            if not db.execute("SELECT 1 FROM dot_research_cycles WHERE id=?", (cycle_id,)).fetchone():
                raise StoreError("not_found", "цикл исследования не найден")
            seq = db.execute(
                "SELECT COALESCE(MAX(seq),0)+1 FROM dot_research_commands WHERE cycle_id=?",
                (cycle_id,),
            ).fetchone()[0]
            db.execute(
                """INSERT INTO dot_research_commands(cycle_id,seq,action,actor,status,reason,
                   created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)""",
                (cycle_id, seq, action, actor, "pending", reason, now, now),
            )
            row = db.execute(
                "SELECT * FROM dot_research_commands WHERE cycle_id=? AND seq=?", (cycle_id, seq)
            ).fetchone()
            return dict(row)

    def _set_command(self, db, command_id, status, now, reason=None):
        db.execute(
            "UPDATE dot_research_commands SET status=?,reason=COALESCE(?,reason),updated_at=? WHERE id=?",
            (status, reason, now, command_id),
        )

    def apply_operator_command(self, command_id: int, *, now: float | None = None) -> dict:
        """Apply a queued operator command strictly by current state.

        start: prepared -> awaiting_dot (no ownership capture, no generation
        change; a repeat start is rejected). stop: any non-terminal ->
        paused with stop_requested, command stays pending until the
        coordinator confirms. revoke: immediate terminal stop (blocks all
        new issuance). resume: only from paused, only after a clean
        reconciliation, and never while a stop is pending confirmation.
        """
        with self.catalog.open(True) as db:
            now = time.time() if now is None else float(now)
            cmd = db.execute("SELECT * FROM dot_research_commands WHERE id=?", (command_id,)).fetchone()
            if cmd is None:
                raise StoreError("not_found", "команда не найдена")
            if cmd["status"] != "pending":
                raise StoreError("invalid_state", "команда уже обработана")
            cycle = db.execute(
                "SELECT * FROM dot_research_cycles WHERE id=?", (cmd["cycle_id"],)
            ).fetchone()
            state = cycle["state"]
            action = cmd["action"]
            def reject(reason_code):
                self._set_command(db, command_id, "rejected", now, reason_code)
                self._event(db, cmd["cycle_id"], cycle["generation"], "command_rejected", reason_code, now)
                return dict(db.execute("SELECT * FROM dot_research_commands WHERE id=?", (command_id,)).fetchone())

            if action in ("resume", "start") and now >= cycle["deadline_at"]:
                return reject("deadline")
            if action == "start":
                if state != "prepared":
                    return reject("invalid_state")
                db.execute("UPDATE dot_research_cycles SET state='awaiting_dot',updated_at=? WHERE id=?",
                           (now, cmd["cycle_id"]))
                self._set_command(db, command_id, "applied", now)
            elif action == "stop":
                if state in TERMINAL:
                    return reject("invalid_state")
                db.execute(
                    "UPDATE dot_research_cycles SET state='paused',stop_reason='stop_requested',updated_at=? WHERE id=?",
                    (now, cmd["cycle_id"]),
                )
                self._event(db, cmd["cycle_id"], cycle["generation"], "stop_requested", "stop_requested", now)
                # stays pending until coordinator confirms (confirm_stop)
                return dict(db.execute("SELECT * FROM dot_research_commands WHERE id=?", (command_id,)).fetchone())
            elif action == "revoke":
                if state in TERMINAL:
                    return reject("invalid_state")
                db.execute(
                    "UPDATE dot_research_cycles SET state='stopped',stop_reason='revoked',updated_at=? WHERE id=?",
                    (now, cmd["cycle_id"]),
                )
                self._set_command(db, command_id, "applied", now, "revoked")
                self._event(db, cmd["cycle_id"], cycle["generation"], "stopped", "revoked", now)
            elif action == "resume":
                check = self.needs_reconciliation(cmd["cycle_id"])
                if state != "paused" or check["needs_reconciliation"]:
                    return reject("reconciliation_needed" if check["needs_reconciliation"] else "invalid_state")
                db.execute("UPDATE dot_research_cycles SET state='prepared',stop_reason=NULL,updated_at=? WHERE id=?",
                           (now, cmd["cycle_id"]))
                self._set_command(db, command_id, "applied", now, "resumed")
                self._event(db, cmd["cycle_id"], cycle["generation"], "resumed", "resumed", now)
            return dict(db.execute("SELECT * FROM dot_research_commands WHERE id=?", (command_id,)).fetchone())

    def confirm_stop(self, cycle_id, owner, generation, *, now: float | None = None) -> dict:
        """Coordinator confirmation of a requested stop: paused -> stopped."""
        now = time.time() if now is None else float(now)
        with self.catalog.open(True) as db:
            row = self._owned(db, cycle_id, owner, generation)
            if row["state"] != "paused" or row["stop_reason"] != "stop_requested":
                raise StoreError("invalid_state", "нет запрошенной остановки для подтверждения")
            db.execute(
                "UPDATE dot_research_cycles SET state='stopped',stop_reason='stopped_confirmed',updated_at=? WHERE id=?",
                (now, cycle_id),
            )
            db.execute(
                "UPDATE dot_research_commands SET status='applied',updated_at=? WHERE cycle_id=? AND action='stop' AND status='pending'",
                (now, cycle_id),
            )
            self._event(db, cycle_id, generation, "stopped", "stopped_confirmed", now)
            return _cycle_record(db.execute("SELECT * FROM dot_research_cycles WHERE id=?", (cycle_id,)).fetchone())

    def pending_commands(self, cycle_id: str) -> list[dict]:
        with self.catalog.open() as db:
            return [dict(r) for r in db.execute(
                "SELECT * FROM dot_research_commands WHERE cycle_id=? AND status='pending' ORDER BY seq",
                (cycle_id,),
            ).fetchall()]

    def has_intent(self, cycle_id: str, kind: str, payload_digest: str) -> bool:
        with self.catalog.open() as db:
            return db.execute(
                "SELECT 1 FROM dot_research_intents WHERE cycle_id=? AND kind=? AND payload_digest=?",
                (cycle_id, kind, payload_digest),
            ).fetchone() is not None

    def attach_intent_ref(self, cycle_id, seq, *, task_ref=None, run_ref=None,
                          generation=None) -> None:
        with self.catalog.open(True) as db:
            if generation is not None:
                # Fencing is against the CURRENT cycle generation (a restart
                # legitimately attaches refs to intents from prior generations).
                row = db.execute(
                    "SELECT generation FROM dot_research_cycles WHERE id=?", (cycle_id,)
                ).fetchone()
                if row is None or row[0] != generation:
                    raise StoreError("stale_generation", "поколение цикла устарело")
            db.execute(
                "UPDATE dot_research_intents SET task_ref=COALESCE(?,task_ref),"
                "run_ref=COALESCE(?,run_ref) WHERE cycle_id=? AND seq=?",
                (task_ref, run_ref, cycle_id, seq),
            )

    # -- intents (recorded before any external action) --
    SETTLE_RESOLUTIONS = {
        "reported", "lease_expired", "cancelled", "series_verified",
        "enqueue_confirmed", "advance_confirmed", "invalid_response",
        "sender_unavailable", "failed",
    }

    def settle_intent(self, cycle_id, seq, *, resolution, now: float | None = None,
                      status: str = "settled") -> dict:
        """Resolve one pending intent by a concrete confirmed outcome."""
        now = time.time() if now is None else float(now)
        if resolution not in self.SETTLE_RESOLUTIONS:
            raise StoreError("invalid_resolution", "недопустимый код разрешения намерения")
        if status not in ("settled", "failed"):
            raise StoreError("invalid_resolution", "статус разрешения должен быть settled/failed")
        with self.catalog.open(True) as db:
            row = db.execute(
                "SELECT * FROM dot_research_intents WHERE cycle_id=? AND seq=?",
                (cycle_id, seq),
            ).fetchone()
            if row is None:
                raise StoreError("not_found", "намерение не найдено")
            if row["status"] != "pending":
                raise StoreError("invalid_state", "намерение уже разрешено")
            db.execute(
                "UPDATE dot_research_intents SET status=?,resolution=?,settled_at=? "
                "WHERE cycle_id=? AND seq=? AND status='pending'",
                (status, resolution, now, cycle_id, seq),
            )
            return dict(db.execute(
                "SELECT * FROM dot_research_intents WHERE cycle_id=? AND seq=?",
                (cycle_id, seq),
            ).fetchone())

    def pending_intents(self, cycle_id: str) -> list[dict]:
        with self.catalog.open() as db:
            return [dict(r) for r in db.execute(
                "SELECT * FROM dot_research_intents WHERE cycle_id=? AND status='pending' ORDER BY seq",
                (cycle_id,),
            ).fetchall()]

    def record_decision(self, cycle_id, owner, generation, *, turn, action,
                        payload, snapshot_digest, now: float | None = None) -> dict:
        """Persist one validated Dot decision (private operator journal)."""
        now = time.time() if now is None else float(now)
        if action not in ("inspect", "propose", "finish"):
            raise StoreError("invalid_decision", "неизвестное действие решения")
        if type(turn) is not int or turn < 1:
            raise StoreError("invalid_decision", "turn должен быть положительным целым")
        body = canonical(payload)
        if len(body.encode("utf-8")) > 256 * 1024:
            raise StoreError("invalid_decision", "решение превышает лимит журнала")
        with self.catalog.open(True) as db:
            self._owned(db, cycle_id, owner, generation)
            existing = db.execute(
                "SELECT * FROM dot_research_decisions WHERE cycle_id=? AND turn=?",
                (cycle_id, turn),
            ).fetchone()
            if existing is not None:
                if existing["payload"] != body or existing["action"] != action:
                    raise StoreError("idempotency_conflict", "turn повторён с другим решением")
                return dict(existing) | {"deduplicated": True}
            db.execute(
                """INSERT INTO dot_research_decisions(cycle_id,generation,turn,action,payload,
                   snapshot_digest,created_at) VALUES(?,?,?,?,?,?,?)""",
                (cycle_id, generation, turn, action, body, snapshot_digest, now),
            )
            stored = db.execute(
                "SELECT * FROM dot_research_decisions WHERE cycle_id=? AND turn=?",
                (cycle_id, turn),
            ).fetchone()
            return dict(stored) | {"deduplicated": False}

    def decisions(self, cycle_id: str, limit: int = 100) -> list[dict]:
        limit = max(1, min(1000, int(limit)))
        with self.catalog.open() as db:
            rows = db.execute(
                "SELECT * FROM dot_research_decisions WHERE cycle_id=? ORDER BY turn DESC LIMIT ?",
                (cycle_id, limit),
            ).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                item["payload"] = json.loads(item["payload"])
                result.append(item)
            return result

    def record_intent(self, cycle_id, owner, generation, kind, payload_digest, *,
                      task_ref=None, run_ref=None, permission_id=None, question_text=None,
                      now: float | None = None) -> dict:
        now = time.time() if now is None else float(now)
        if kind not in INTENT_KINDS:
            raise StoreError("invalid_intent", "неизвестный вид намерения")
        if not isinstance(payload_digest, str) or not HEX64.fullmatch(payload_digest):
            raise StoreError("invalid_intent", "требуется sha256-хэш полезной нагрузки")
        with self.catalog.open(True) as db:
            row = self._owned(db, cycle_id, owner, generation)
            self._check_not_expired(row, now)
            if row["state"] in TERMINAL or row["state"] == "paused":
                raise StoreError("invalid_state", "цикл завершён или на паузе")
            existing = db.execute(
                "SELECT * FROM dot_research_intents WHERE cycle_id=? AND kind=? AND payload_digest=?",
                (cycle_id, kind, payload_digest),
            ).fetchone()
            if existing is not None:
                return dict(existing) | {"deduplicated": True}
            seq = db.execute(
                "SELECT COALESCE(MAX(seq),0)+1 FROM dot_research_intents WHERE cycle_id=?",
                (cycle_id,),
            ).fetchone()[0]
            db.execute(
                """INSERT INTO dot_research_intents(cycle_id,seq,kind,payload_digest,task_ref,
                   run_ref,permission_id,generation,question_text,created_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (cycle_id, seq, kind, payload_digest, task_ref, run_ref, permission_id,
                 generation, question_text, now),
            )
            self._event(db, cycle_id, generation, "intent_recorded", "intent_recorded", now)
            stored = db.execute(
                "SELECT * FROM dot_research_intents WHERE cycle_id=? AND seq=?", (cycle_id, seq)
            ).fetchone()
            return dict(stored) | {"deduplicated": False}

    # -- budget reservations (atomic check-and-deduct) --
    def reserve(self, cycle_id, owner, generation, *, permission_id=None, turns=0, series=0,
                variants=0, compute_seconds=0.0, payload_bytes=0, idempotency_key=None,
                now: float | None = None) -> dict:
        now = time.time() if now is None else float(now)
        # Strict amount types: counts are integers (bool/float/str rejected,
        # no silent truncation), compute seconds finite and non-negative.
        for name, value in (("turns", turns), ("series", series),
                            ("variants", variants), ("payload_bytes", payload_bytes)):
            if type(value) is not int or value < 0:
                raise StoreError("invalid_reservation", f"{name}: требуется целое неотрицательное значение")
        if type(compute_seconds) not in (int, float) or type(compute_seconds) is bool:
            raise StoreError("invalid_reservation", "compute_seconds: требуется конечное неотрицательное число")
        compute_seconds = float(compute_seconds)
        if compute_seconds < 0 or compute_seconds != compute_seconds or compute_seconds in (float("inf"), float("-inf")):
            raise StoreError("invalid_reservation", "compute_seconds: требуется конечное неотрицательное число")
        if idempotency_key is not None and (not isinstance(idempotency_key, str) or not idempotency_key):
            raise StoreError("invalid_reservation", "idempotency_key: требуется непустая строка")
        amounts = {
            "turns": turns, "series": series, "variants": variants,
            "compute_seconds": compute_seconds, "payload_bytes": payload_bytes,
        }
        with self.catalog.open(True) as db:
            row = self._owned(db, cycle_id, owner, generation)
            self._check_not_expired(row, now)
            if row["state"] in TERMINAL or row["state"] == "paused":
                raise StoreError("invalid_state", "цикл завершён или на паузе: новые расходы запрещены")
            if permission_id is not None and not db.execute(
                "SELECT 1 FROM dot_research_permissions WHERE cycle_id=? AND permission_id=?",
                (cycle_id, permission_id),
            ).fetchone():
                raise StoreError("invalid_permission", "permission_id не принадлежит этому циклу")
            if idempotency_key is not None:
                prior = db.execute(
                    "SELECT * FROM dot_research_reservations WHERE cycle_id=? AND idempotency_key=?",
                    (cycle_id, idempotency_key),
                ).fetchone()
                if prior is not None:
                    prior_amounts = {
                        "turns": prior["turns"], "series": prior["series"],
                        "variants": prior["variants"],
                        "compute_seconds": prior["compute_seconds"],
                        "payload_bytes": prior["payload_bytes"],
                    }
                    if prior_amounts != amounts or prior["permission_id"] != permission_id:
                        raise StoreError(
                            "idempotency_conflict",
                            "ключ резерва повторён с другими суммами",
                        )
                    updated = _cycle_record(db.execute(
                        "SELECT * FROM dot_research_cycles WHERE id=?", (cycle_id,)).fetchone())
                    lim = json.loads(row["policy"])["limits"]
                    updated["remaining"] = {
                        "turns": lim["max_dot_turns"] - updated["usage"]["turns"],
                        "series": lim["max_series"] - updated["usage"]["series"],
                        "variants": lim["max_variants"] - updated["usage"]["variants"],
                        "compute_seconds": lim["max_compute_seconds"] - updated["usage"]["compute_seconds"],
                        "payload_bytes": lim["max_payload_bytes_total"] - updated["usage"]["payload_bytes"],
                    }
                    updated["deduplicated"] = True
                    return updated
            limits = json.loads(row["policy"])["limits"]
            remaining = {
                "turns": limits["max_dot_turns"] - row["turns_used"],
                "series": limits["max_series"] - row["series_used"],
                "variants": limits["max_variants"] - row["variants_used"],
                "compute_seconds": limits["max_compute_seconds"] - row["compute_seconds_used"],
                "payload_bytes": limits["max_payload_bytes_total"] - row["payload_bytes_used"],
            }
            if any(amounts[k] > remaining[k] for k in amounts):
                self._event(db, cycle_id, generation, "reserve_rejected", "budget_exhausted", now)
                raise StoreError("budget_exhausted", "остатка бюджета недостаточно")
            db.execute(
                """INSERT INTO dot_research_reservations(cycle_id,permission_id,turns,series,
                   variants,compute_seconds,payload_bytes,idempotency_key,created_at)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (cycle_id, permission_id, amounts["turns"], amounts["series"],
                 amounts["variants"], amounts["compute_seconds"], amounts["payload_bytes"],
                 idempotency_key, now),
            )
            db.execute(
                """UPDATE dot_research_cycles SET turns_used=turns_used+?, series_used=series_used+?,
                   variants_used=variants_used+?, compute_seconds_used=compute_seconds_used+?,
                   payload_bytes_used=payload_bytes_used+?, updated_at=? WHERE id=?""",
                (amounts["turns"], amounts["series"], amounts["variants"],
                 amounts["compute_seconds"], amounts["payload_bytes"], now, cycle_id),
            )
            self._event(db, cycle_id, generation, "reserved", "reserved", now)
            updated = _cycle_record(
                db.execute("SELECT * FROM dot_research_cycles WHERE id=?", (cycle_id,)).fetchone()
            )
            updated["remaining"] = {
                k: remaining[k] - amounts[k] for k in amounts
            }
            updated["deduplicated"] = False
            return updated

    # -- readers --
    def get_cycle(self, cycle_id: str) -> dict | None:
        with self.catalog.open() as db:
            row = db.execute("SELECT * FROM dot_research_cycles WHERE id=?", (cycle_id,)).fetchone()
            if row is None:
                return None
            result = _cycle_record(row)
            result["permissions"] = [dict(r) for r in db.execute(
                "SELECT * FROM dot_research_permissions WHERE cycle_id=? ORDER BY permission_id",
                (cycle_id,),
            ).fetchall()]
            return result

    def list_cycles(self, limit: int = 50) -> list[dict]:
        limit = max(1, min(500, int(limit)))
        with self.catalog.open() as db:
            return [_cycle_record(r) for r in db.execute(
                "SELECT * FROM dot_research_cycles ORDER BY rowid DESC LIMIT ?", (limit,)
            ).fetchall()]

    def events(self, cycle_id: str, limit: int = 100) -> list[dict]:
        limit = max(1, min(1000, int(limit)))
        with self.catalog.open() as db:
            return [dict(r) for r in db.execute(
                "SELECT id,cycle_id,generation,ts,kind,reason FROM dot_research_events"
                " WHERE cycle_id=? ORDER BY id DESC LIMIT ?", (cycle_id, limit),
            ).fetchall()]

    def intents(self, cycle_id: str, limit: int = 100) -> list[dict]:
        limit = max(1, min(1000, int(limit)))
        with self.catalog.open() as db:
            return [dict(r) for r in db.execute(
                "SELECT * FROM dot_research_intents WHERE cycle_id=? ORDER BY seq DESC LIMIT ?",
                (cycle_id, limit),
            ).fetchall()]

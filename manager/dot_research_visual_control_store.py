"""Strict control-cycle store for blind-gate (synthetic) tasks only.

Separate from the coordinator store: it can only ever hold gate cycles
for synthetic control forms, never user cycles or user pixels. The
broker accepts it through the same duck-typed ``get_cycle`` /
``intents`` / ``pending_commands`` / ``needs_reconciliation`` surface
as ``DotResearchStore``. At most ONE pending task per cycle (partial
unique index), so only the current pending task can ever issue.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path


class ControlStoreError(Exception):
    pass


_SCHEMA = """
CREATE TABLE IF NOT EXISTS control_cycles (
    cycle_ref TEXT PRIMARY KEY,
    subject TEXT NOT NULL,
    integration_version TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'awaiting_dot',
    deadline_at REAL NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS control_intents (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    cycle_ref TEXT NOT NULL REFERENCES control_cycles(cycle_ref),
    task_ref TEXT NOT NULL,
    claim_no INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at REAL NOT NULL,
    settled_at REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS control_one_pending
    ON control_intents(cycle_ref) WHERE status='pending';
CREATE UNIQUE INDEX IF NOT EXISTS control_task_once
    ON control_intents(task_ref);
"""


class VisualControlStore:
    def __init__(self, db_path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def create_cycle(self, cycle_ref, subject, integration_version, deadline_at, *, now=None):
        moment = time.time() if now is None else float(now)
        with self._connect() as db:
            try:
                db.execute(
                    "INSERT INTO control_cycles(cycle_ref,subject,integration_version,state,deadline_at,created_at)"
                    " VALUES(?,?,?,?,?,?)",
                    (cycle_ref, subject, integration_version, "awaiting_dot", float(deadline_at), moment),
                )
            except sqlite3.IntegrityError:
                raise ControlStoreError("duplicate control cycle") from None
        return self.get_cycle(cycle_ref)

    def attach_task(self, cycle_ref, task_id, claim_no=1, *, now=None):
        """Bind the single pending task of a gate cycle (pre-claim binding)."""
        moment = time.time() if now is None else float(now)
        with self._connect() as db:
            try:
                cur = db.execute(
                    "INSERT INTO control_intents(cycle_ref,task_ref,claim_no,status,created_at)"
                    " VALUES(?,?,?,'pending',?)",
                    (cycle_ref, task_id, int(claim_no), moment),
                )
            except sqlite3.IntegrityError:
                raise ControlStoreError("pending task already attached or task already used") from None
            row = db.execute("SELECT * FROM control_intents WHERE seq=?", (cur.lastrowid,)).fetchone()
            return dict(row)

    def settle_task(self, cycle_ref, task_id, *, now=None):
        moment = time.time() if now is None else float(now)
        with self._connect() as db:
            cur = db.execute(
                "UPDATE control_intents SET status='settled',settled_at=?"
                " WHERE cycle_ref=? AND task_ref=? AND status='pending'",
                (moment, cycle_ref, task_id),
            )
            if cur.rowcount != 1:
                raise ControlStoreError("no pending intent for task")

    def current_pending(self, cycle_ref):
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM control_intents WHERE cycle_ref=? AND status='pending' ORDER BY seq DESC LIMIT 1",
                (cycle_ref,),
            ).fetchone()
            return dict(row) if row else None

    # -- broker-compatible surface -------------------------------------------
    def get_cycle(self, cycle_id):
        with self._connect() as db:
            row = db.execute("SELECT * FROM control_cycles WHERE cycle_ref=?", (cycle_id,)).fetchone()
            if row is None:
                return None
            return {
                "id": row["cycle_ref"],
                "recipient": row["subject"],
                "state": row["state"],
                "deadline_at": row["deadline_at"],
                "grant_name": "",
                "permissions": [],
            }

    def intents(self, cycle_id, limit=100):
        with self._connect() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM control_intents WHERE cycle_ref=? ORDER BY seq DESC LIMIT ?",
                    (cycle_id, int(limit)),
                ).fetchall()
            ]

    def pending_commands(self, cycle_id):
        return []

    def needs_reconciliation(self, cycle_id):
        if self.get_cycle(cycle_id) is None:
            raise ControlStoreError("control cycle not found")
        return {"reasons": []}

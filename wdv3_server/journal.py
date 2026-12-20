"""Single-process FIFO; SQLite holds the process lock and all job transitions."""
import json
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from .contract import Acceptance, Cancelled, Executor, Plan, authorize, digest, is_hex, require

RESULT_LIMIT = 60 * 1024


def _diagnostic_code(error):
    if type(error) is MemoryError:
        return "memory"
    # The CPU image has no Scripts package. Diagnostics must never mask a failure.
    try:
        from Scripts.low_ram_monitor import (
            REASON_PRIVATE_LIMIT, REASON_RESERVE, REASON_RSS_LIMIT, LowRamRefusal,
        )
    except Exception:
        return None
    if type(error) is LowRamRefusal:
        reason = getattr(error, "reason", None)
        if type(reason) is str and reason in (REASON_RESERVE, REASON_RSS_LIMIT, REASON_PRIVATE_LIMIT):
            return "low_ram"
    return None


def encode_result(job, plan, public):
    envelope = dict(job_id=job, plan_sha256=plan, result=public)
    encoded = json.dumps(envelope, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    require(len(encoded) <= RESULT_LIMIT)
    return encoded


def binding_path(path):
    return path.with_name(path.name + ".bindings")


class Conflict(Exception):
    pass


class InputsMissing(Conflict):
    """Only before journal/witness insertion, never an idempotency conflict."""


class Missing(Exception):
    pass


class Forbidden(Exception):
    """Authorization rejection, distinct from a filesystem PermissionError."""


def initialize(path: Path, plans: tuple[Plan, ...], grants: dict) -> str:
    authorize(plans, grants)
    journal_id = secrets.token_hex(16)
    if binding_path(path).exists():
        raise FileExistsError("reconciliation required")
    path.touch(mode=0o600, exist_ok=False)
    db = sqlite3.connect(path.absolute().as_uri() + "?mode=rw", uri=True)
    try:
        with db:
            db.execute("CREATE TABLE identity (journal TEXT, grants TEXT)")
            db.execute("INSERT INTO identity VALUES (?,?)", (journal_id, digest(grants)))
            db.execute("""CREATE TABLE jobs (
                id TEXT UNIQUE NOT NULL, token_key TEXT UNIQUE NOT NULL, plan TEXT UNIQUE NOT NULL,
                state TEXT NOT NULL, completed INTEGER NOT NULL, total INTEGER NOT NULL, result TEXT)""")
    finally:
        db.close()
    binding_path(path).touch(mode=0o600, exist_ok=False)
    db = sqlite3.connect(binding_path(path).absolute().as_uri() + "?mode=rw", uri=True)
    try:
        with db:
            db.execute("CREATE TABLE identity (journal TEXT, grants TEXT)")
            db.execute("INSERT INTO identity VALUES (?,?)", (journal_id, digest(grants)))
            db.execute("""CREATE TABLE bindings (
                id TEXT UNIQUE NOT NULL, token_key TEXT UNIQUE NOT NULL, plan TEXT UNIQUE NOT NULL,
                consumed INTEGER NOT NULL DEFAULT 0)""")
    finally:
        db.close()
    return journal_id


def status(row):
    return dict(job_id=row["id"], state=row["state"], completed=row["completed"], total=row["total"])


class Journal:
    def __init__(self, path: Path, journal_id: str, plans: tuple[Plan, ...], grants: dict,
                 executor: Executor, acceptance: Acceptance, *, staging=None):
        require(is_hex(journal_id))
        self.path = path.absolute()
        self.identity = (journal_id, digest(grants))
        self.plans = authorize(plans, grants)
        self.executor = executor
        self.acceptance = acceptance
        self.staging = staging
        if staging is not None:
            require(list(self.plans) == [staging.plan])
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stop = threading.Event()
        self.broken = False
        self.fresh_only = False

    @contextmanager
    def transaction(self):
        with self.lock:
            try:
                if (self.broken or self.path.stat().st_ino != self.inode
                        or binding_path(self.path).stat().st_ino != self.binding_inode):
                    raise sqlite3.DatabaseError
                with self.db as db:
                    row = db.execute("SELECT * FROM identity").fetchone()
                    if not row or tuple(row) != self.identity:
                        raise sqlite3.DatabaseError
                    yield db
            except (OSError, sqlite3.Error):
                self.broken = True
                raise RuntimeError("journal unavailable") from None

    def _reconcile(self, db):
        identity = self.bindings.execute("SELECT * FROM identity").fetchall()
        jobs = db.execute("SELECT id,token_key,plan,state!='queued' FROM jobs ORDER BY rowid")
        bindings = self.bindings.execute("SELECT id,token_key,plan,consumed FROM bindings ORDER BY rowid")
        if identity != [self.identity] or [tuple(row) for row in jobs] != bindings.fetchall():
            raise sqlite3.DatabaseError

    def _consume(self, job):
        # Commit independently BEFORE moving out of queued. A crash in the gap
        # leaves a detectable mismatch, never a dispatchable second copy.
        with self.bindings as witness:
            if witness.execute("UPDATE bindings SET consumed=1 WHERE id=? AND consumed=0", (job,)).rowcount != 1:
                raise sqlite3.DatabaseError

    @contextmanager
    def serve(self):
        self.inode = self.path.stat().st_ino
        witness = binding_path(self.path)
        self.binding_inode = witness.stat().st_ino
        self.db = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True,
                                  check_same_thread=False, timeout=0)
        self.db.row_factory = sqlite3.Row
        self.bindings = None
        try:
            self.db.execute("PRAGMA locking_mode=EXCLUSIVE")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("BEGIN EXCLUSIVE")
            self.bindings = sqlite3.connect(witness.as_uri() + "?mode=rw", uri=True,
                                            check_same_thread=False, timeout=0)
            self.bindings.execute("PRAGMA locking_mode=EXCLUSIVE")
            self.bindings.execute("PRAGMA synchronous=FULL")
            self.bindings.execute("BEGIN EXCLUSIVE")
            with self.transaction() as db:
                try:
                    self._reconcile(db)
                except sqlite3.Error:
                    # The witness may have consumed the position immediately
                    # before an unlink failed and SQLite rolled back cancellation.
                    # Scrub only under both exclusive locks. Never repair/replay.
                    if self.staging is not None:
                        self.staging.recover("unknown")
                    raise
                if self.fresh_only and db.execute("SELECT 1 FROM jobs LIMIT 1").fetchone():
                    raise sqlite3.DatabaseError
                db.execute("""CREATE TABLE IF NOT EXISTS job_diagnostics (
                    job_id TEXT PRIMARY KEY NOT NULL REFERENCES jobs(id),
                    code TEXT NOT NULL CHECK(code IN ('memory','low_ram')))""")
                db.execute("UPDATE jobs SET state='unknown' WHERE state IN ('running','cancel_requested')")
                if self.staging is not None:
                    job = db.execute("SELECT state FROM jobs").fetchone()
                    self.staging.recover(job[0] if job else None)
            self.stop.clear()
            self.wake.set()
            worker = threading.Thread(target=self._work, name="pod-worker")
            worker.start()
            try:
                yield
            finally:
                self.stop.set()
                self.wake.set()
                worker.join()
                if self.staging is not None and not self.broken:
                    queued = self.db.execute("SELECT 1 FROM jobs WHERE state='queued'").fetchone()
                    if not queued:
                        self.staging.cleanup()
        finally:
            if self.bindings is not None:
                self.bindings.close()
            self.db.close()

    def _unclaimed(self, db, data):
        plan = self.plans.get(data["plan_sha256"])
        if not plan or data != plan.request(self.identity[0]):
            raise Forbidden
        if db.execute("SELECT 1 FROM jobs WHERE plan=? OR state='unknown'", (plan.sha256,)).fetchone():
            raise Conflict
        self._reconcile(db)
        return plan

    def check_inputs(self, key, plan_sha256, journal_id):
        with self.transaction() as db:
            if journal_id != self.identity[0] or plan_sha256 not in self.plans or self.staging is None:
                raise Forbidden
            if db.execute("SELECT 1 FROM jobs WHERE token_key=?", (key,)).fetchone():
                raise Conflict
            plan = self._unclaimed(db, self.plans[plan_sha256].request(journal_id))
            self.staging.check_inputs()
            return plan

    def submit(self, key, data):
        with self.transaction() as db:
            row = db.execute("SELECT * FROM jobs WHERE token_key=?", (key,)).fetchone()
            if row:
                if self.plans[row["plan"]].request(self.identity[0]) != data:
                    raise Conflict
                return status(row)
            plan = self._unclaimed(db, data)
            job = secrets.token_hex(16)
            if self.staging is not None:
                self.staging.freeze()
            with self.bindings as witness:
                witness.execute("INSERT INTO bindings(id,token_key,plan) VALUES (?,?,?)",
                                (job, key, data["plan_sha256"]))
            db.execute("INSERT INTO jobs VALUES (?,?,?,'queued',0,?,NULL)",
                       (job, key, data["plan_sha256"], len(plan.inputs)))
            response = status(self._get(db, job))
        self.wake.set()
        return response

    @staticmethod
    def _get(db, job):
        row = db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
        if not row:
            raise Missing
        return row

    def read(self, job, *, cancel=False, result=False):
        with self.transaction() as db:
            if cancel:
                if self._get(db, job)["state"] == "queued":
                    self._consume(job)
                    if self.staging is not None:
                        self.staging.cleanup()
                db.execute("""UPDATE jobs SET state=CASE state WHEN 'queued' THEN 'cancelled'
                              ELSE 'cancel_requested' END WHERE id=? AND state IN ('queued','running')""", (job,))
            row = self._get(db, job)
            if result:
                if row["state"] != "completed":
                    raise Conflict
                encoded = row["result"]
                if type(encoded) is not bytes or len(encoded) > RESULT_LIMIT:
                    raise Conflict
                return encoded
            return status(row)

    def diagnostic(self, job):
        with self.transaction() as db:
            row = self._get(db, job)
            if row["state"] != "failed" or row["plan"] not in self.plans:
                raise Conflict
            entry = db.execute("SELECT code FROM job_diagnostics WHERE job_id=?", (job,)).fetchone()
            if not entry or entry["code"] not in ("memory", "low_ram"):
                raise Missing
            return dict(job_id=job, plan_sha256=row["plan"], code=entry["code"])

    def _work(self):
        try:
            while not self.stop.is_set():
                self.wake.wait()
                self.wake.clear()
                while not self.stop.is_set():
                    with self.transaction() as db:
                        row = db.execute("""SELECT * FROM jobs WHERE state='queued'
                            AND NOT EXISTS (SELECT 1 FROM jobs WHERE state='unknown')
                            ORDER BY rowid LIMIT 1""").fetchone()
                        if not row:
                            break
                        self._consume(row["id"])
                        db.execute("UPDATE jobs SET state='running' WHERE id=?", (row["id"],))
                    self._run(row["id"], self.plans[row["plan"]])
        except Exception:
            self.broken = True

    def _run(self, job, plan):
        def cancelled():
            return self.read(job)["state"] == "cancel_requested"

        def progress(count):
            with self.transaction() as db:
                row = self._get(db, job)
                require(row["state"] in ("running", "cancel_requested"))
                require(type(count) is int and row["completed"] <= count <= row["total"])
                db.execute("UPDATE jobs SET completed=? WHERE id=?", (count, job))

        encoded = None
        code = None
        try:
            raw = self.executor(plan, progress, cancelled)
            require(self.read(job)["completed"] == len(plan.inputs) and type(raw) is dict)
            public = self.acceptance(plan, raw)
            require(type(public) is dict)
            encoded = encode_result(job, plan.sha256, public)
            state = "completed"
        except Cancelled:
            state = "cancelled" if cancelled() else "failed"
        except Exception as error:
            state = "failed"
            code = _diagnostic_code(error)
        with self.transaction() as db:
            if self.staging is not None:
                self.staging.cleanup()
            db.execute("UPDATE jobs SET state=?, result=? WHERE id=?",
                       (state, encoded if state == "completed" else None, job))
            if code is not None:
                db.execute("INSERT INTO job_diagnostics(job_id,code) VALUES (?,?)", (job, code))

"""Operator-provisioned, one-shot plans. Only opaque local references leave Manager."""

import hashlib
import http.client
import json
import re
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from .pod_loopback import LoopbackTransport
from .pod_transport import Conflict, InputsMissing, InvalidResult, Transport, remaining, submit_budget


class Denied(Exception):
    pass


class LeasePaused(Denied):
    """A previously authorized exchange can no longer start."""


def require(condition):
    if not condition:
        raise Denied


def hex_id(value, size=32):
    return type(value) is str and bool(re.fullmatch(r"[a-f0-9]{%d}" % size, value))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@dataclass(frozen=True)
class Session:
    protocol: str
    node: str
    session_id: str
    generation: int
    journal_id: str
    role: str
    budget: int
    stop_reserve: int
    deadline: int

    def __post_init__(self):
        require(self.protocol == "pod-compute-v1" and hex_id(self.node, 64)
                and hex_id(self.session_id) and hex_id(self.journal_id)
                and self.role in ("prepare", "tag", "search", "evaluate")
                and all(type(n) is int and 0 < n < 2**63 for n in
                        (self.generation, self.budget, self.stop_reserve, self.deadline))
                and self.budget > self.stop_reserve)

    def identity(self):
        return dict(session_id=self.session_id, generation=self.generation, journal_id=self.journal_id)


class Lease(Protocol):
    def active(self, session: Session) -> bool: ...


def require_role_transport(session, transport):
    # Only the operator claim checks closed-transfer permission. A provisioned
    # evaluation ledger is usable here solely for offline reconciliation.
    require(session.role != "evaluate" or transport is None)
    # Socket ownership and a bearer do not prove OS isolation for protected roles.
    require(session.role == "tag" or not isinstance(transport, LoopbackTransport))


@dataclass(frozen=True)
class Plan:
    plan_sha256: str
    cost: int
    grant: str = ""
    run: str = ""


def provision(path: Path, session: Session, approved: list[Plan]) -> list[str]:
    """Offline operator step after pinning plans; never called on open or recovery."""
    require(approved and all(type(p.cost) is int and 0 < p.cost <= session.budget
                             and hex_id(p.plan_sha256, 64) for p in approved))
    require(sum(p.cost for p in approved) + session.stop_reserve <= session.budget)
    path.touch(exist_ok=False)
    handles = []
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("""CREATE TABLE jobs(
            ref TEXT PRIMARY KEY, pin BLOB, owner TEXT, run TEXT, digest TEXT UNIQUE,
            request_key TEXT UNIQUE, body BLOB, sha TEXT, sent INTEGER DEFAULT 0,
            cost INTEGER NOT NULL CHECK(cost>0), remote TEXT UNIQUE,
            state TEXT DEFAULT 'unknown', completed INTEGER DEFAULT 0,
            total INTEGER DEFAULT 0, result BLOB, blocked INTEGER DEFAULT 0)""")
        for plan in approved:
            require((type(plan.grant) is str and plan.grant and hex_id(plan.run))
                    if session.role == "search" else (plan.grant == "" and plan.run == ""))
            body = canonical(dict(**session.identity(), role=session.role, plan_sha256=plan.plan_sha256))
            ref = secrets.token_hex(16)
            db.execute("""INSERT INTO jobs(ref,pin,owner,run,digest,request_key,body,sha,cost)
                          VALUES(?,?,?,?,?,?,?,?,?)""",
                       (ref, canonical(asdict(session)), plan.grant, plan.run, plan.plan_sha256,
                        secrets.token_hex(16), body, hashlib.sha256(body).hexdigest(), plan.cost))
            handles.append(ref)
        db.execute("CREATE TABLE reservation (pin TEXT NOT NULL)")
        db.execute("""CREATE TABLE uploaded (
            ref TEXT, plan TEXT, commitment TEXT, total INTEGER,
            PRIMARY KEY(ref,plan,commitment))""")
        db.execute("INSERT INTO reservation VALUES (?)", (_reservation(db, session),))
    return handles


def _reservation(db, session):
    total = session.stop_reserve
    digest = hashlib.sha256(canonical(asdict(session)))
    for row in db.execute("SELECT ref,owner,run,digest,request_key,cost FROM jobs ORDER BY ref"):
        require(type(row[5]) is int and row[5] > 0)
        total += row[5]
        digest.update(canonical(tuple(row)))
    require(total <= session.budget)
    return digest.hexdigest()


_END = {"completed", "failed", "cancelled"}
_NEXT = {
    "unknown": _END | {"unknown", "queued", "running", "cancel_requested"},
    "queued": _END | {"queued", "running", "cancel_requested", "unknown"},
    "running": _END | {"running", "cancel_requested", "unknown"},
    "cancel_requested": _END | {"cancel_requested", "unknown"},
}


class PodClient:
    def __init__(self, path: Path, session: Session, lease: Lease, transport: Transport | None,
                 *, approval=None, tag_spec=None):
        self.uri = path.resolve().as_uri() + "?mode=rw"
        self.session = session
        self.lease = lease
        self.transport = transport
        self.approval = approval
        self.tag_spec = tag_spec

    @property
    def transport(self):
        # Upload, archive and preview also use the wire directly. Check the
        # exact object returned, including after a lease callback replaces it.
        transport = self._transport
        require_role_transport(self.session, transport)
        return transport

    @transport.setter
    def transport(self, transport):
        self._transport = transport

    def check_owner(self, ref, name, run, digest):
        """Check the local reservation before even the live environment probe."""
        with closing(sqlite3.connect(self.uri, uri=True, timeout=0)) as db:
            require(db.execute("SELECT pin FROM reservation").fetchone()[0] == _reservation(db, self.session))
            require(db.execute("SELECT 1 FROM jobs WHERE ref=? AND owner=? AND run=? AND digest=? AND pin=?",
                               (ref, name, run, digest, canonical(asdict(self.session)))).fetchone())

    @contextmanager
    def permission(self, ref, grant, run="", entry=None):
        require_role_transport(self.session, self._transport)
        if self.session.role not in ("search", "prepare"):
            require(not grant and not run)
            if self.session.role == "tag" and self.tag_spec is not None:
                from wdv3_server.manifest import check_manifest
                plan, entries = self.tag_spec
                check_manifest(plan, entries)
                require(plan.role == "tag" and plan.session_id == self.session.session_id
                        and plan.generation == self.session.generation and (entry is None or entry in entries))
                yield "", plan.sha256, entries
            else:
                yield "", None, None
            return
        from .pod_api import Approval
        require(type(self.approval) is Approval and self.transport is not None)
        with self.approval.check(self, ref, grant, run) as (owner_run, plan, entries):
            require((not run or run == owner_run) and (entry is None or entry in entries))
            yield owner_run, plan.sha256, entries

    def preparation_envelope(self, ref: str) -> dict:
        """Operator only. Handoff to pod_preparation.import_receipt, never to an agent."""
        require(self.session.role == "prepare" and hex_id(ref))
        with closing(sqlite3.connect(self.uri, uri=True, timeout=0)) as db:
            row = db.execute("""SELECT remote,digest,result FROM jobs
                WHERE ref=? AND pin=? AND owner='' AND run='' AND state='completed'
                AND blocked=0 AND result IS NOT NULL""",
                             (ref, canonical(asdict(self.session)))).fetchone()
            require(row and hex_id(row[0]) and hex_id(row[1], 64))
            require(db.execute("SELECT pin FROM reservation").fetchone()[0] ==
                    _reservation(db, self.session))
            return dict(job_id=row[0], plan_sha256=row[1], result=json.loads(row[2]))

    def call(self, ref, action, *, grant="", run=""):
        require(hex_id(ref) and action in ("submit", "status", "cancel", "result"))
        require_role_transport(self.session, self._transport)
        unsent = False
        if action == "status":
            with closing(sqlite3.connect(self.uri, uri=True, timeout=0)) as db:
                unsent = db.execute("SELECT 1 FROM jobs WHERE ref=? AND owner=? AND run=? AND sent=0",
                                    (ref, grant, run)).fetchone()
        if action == "submit" or unsent:
            with submit_budget(self.session):
                try:
                    with self.permission(ref, grant, run) as (owner_run, expected, entries):
                        return self._call(ref, action, grant, owner_run, expected, entries)
                except LeasePaused as exc:
                    # Approval checked the grant, current run and local owner
                    # before attempting the live environment exchange.
                    if not exc.args:
                        raise
                    return self._call(ref, action, grant, exc.args[0], None, paused=True)
        return self._call(ref, action, grant, run, None)

    def _call(self, ref, action, grant, run, expected, entries=None, *, paused=False):
        with closing(sqlite3.connect(self.uri, uri=True, timeout=0)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM jobs WHERE ref=? AND owner=? AND run=?",
                             (ref, grant, run)).fetchone()
            s = self.session
            require(row and row["pin"] == canonical(asdict(s))
                    and (expected is None or expected == row["digest"])
                    and (not grant or (s.role == "search" and hex_id(run)))
                    and hex_id(row["request_key"]) and hex_id(row["digest"], 64)
                    and row["body"] == canonical(dict(**s.identity(), role=s.role,
                                                      plan_sha256=row["digest"]))
                    and hashlib.sha256(row["body"]).hexdigest() == row["sha"])
            first = not row["sent"]
            probe = False
            if first:
                require(action in ("status", "submit") and not row["remote"] and row["state"] == "unknown")
                require(db.execute("SELECT pin FROM reservation").fetchone()[0] == _reservation(db, s))
                if action == "submit" and not row["blocked"]:
                    require(not db.execute("""SELECT 1 FROM jobs WHERE blocked=1 OR
                        (sent=1 AND state NOT IN ('completed','cancelled','failed'))""").fetchone())
                if not paused and not row["blocked"] and s.role in ("prepare", "search", "tag"):
                    uploaded = dict(db.execute("SELECT commitment,total FROM uploaded WHERE ref=? AND plan=?",
                                               (ref, row["digest"])))
                    probe = bool(uploaded)
                    if entries is not None:
                        required = {e.commitment for e in entries if e.cdn_md5 is None}
                        ready = set(uploaded) == required
                    else:
                        require(s.role == "tag")
                        # Without an explicit CDN manifest, every commitment
                        # must have received 204 for this exact plan.
                        ready = bool(uploaded) and set(uploaded.values()) == {len(uploaded)}
                    if not ready:
                        return dict(ref=ref, state="awaiting_inputs", completed=0, total=0, link="local")
            if action == "submit":
                require(db.execute("SELECT pin FROM reservation").fetchone()[0] == _reservation(db, s))
            link = "cached"
            if row["blocked"]:
                link = "blocked"
            elif paused:
                link = "paused"
            elif (row["state"] not in _END or
                  (action == "result" and row["state"] == "completed" and row["result"] is None)):
                try:
                    if first:
                        if not self.ready(row if probe else None) or not self.lease.active(s):
                            raise LeasePaused
                        remaining(20)
                        if action == "status":
                            return dict(ref=ref, state="ready", completed=0, total=0, link="online")
                        db.execute("UPDATE jobs SET sent=1 WHERE ref=?", (ref,))
                        db.commit()  # Persist the original key before any POST.
                        db.execute("BEGIN IMMEDIATE")
                        fresh = db.execute("SELECT * FROM jobs WHERE ref=?", (ref,)).fetchone()
                        require(fresh and fresh["sent"] and not fresh["blocked"] and all(
                            fresh[k] == row[k] for k in ("owner", "run", "pin", "digest", "request_key",
                                                          "body", "sha", "cost")))
                        row = fresh
                    link = self._sync(db, row, action, checked=first)
                except InputsMissing:
                    if first and probe and not row["remote"]:
                        db.execute("DELETE FROM uploaded WHERE ref=?", (ref,))
                        db.execute("UPDATE jobs SET sent=0 WHERE ref=?", (ref,))
                        return dict(ref=ref, state="awaiting_inputs", completed=0, total=0, link="online")
                    # No reset after an earlier unacknowledged submit.
                    db.execute("UPDATE jobs SET blocked=1 WHERE ref=?", (ref,))
                    link = "blocked"
                except LeasePaused:
                    link = "paused"
                except (Conflict, Denied, InvalidResult):
                    db.execute("UPDATE jobs SET blocked=1 WHERE ref=?", (ref,))
                    link = "blocked"
                except (OSError, http.client.HTTPException, ValueError, RecursionError):
                    link = "offline"
            row = db.execute("SELECT * FROM jobs WHERE ref=?", (ref,)).fetchone()
            view = dict(ref=ref, state=row["state"], completed=row["completed"],
                        total=row["total"], link=link)
            if action == "result" and row["result"] is not None:
                # Remote free text, identifiers, paths and labels are never agent output.
                view["result"] = ({"processed": row["completed"]} if grant
                                  else json.loads(row["result"]))
            return view

    def ready(self, probe=None):
        s = self.session
        if self.transport is None or not self.lease.active(s):
            return False
        require(self.transport.node == s.node)
        health = (self.transport.request("GET", "/v1/health") if probe is None else
                  self.transport.request("GET", "/v1/inputs/health", probe["body"], probe["request_key"]))
        require(type(health) is dict and type(health.get("ready")) is bool
                and health == dict(**s.identity(), protocol=s.protocol, ready=health["ready"])
                and type(health["generation"]) is int)
        require(self.transport.node == s.node)
        return health["ready"]

    def _sync(self, db, row, action, *, checked=False):
        s = self.session
        remote = row["remote"]
        if not remote and action != "submit":
            return "unconfirmed"
        if not checked and not self.ready():
            return "paused"
        if time.time() >= s.deadline or not self.lease.active(s):
            return "paused"
        path = "/v1/jobs"
        if remote:
            require(hex_id(remote))
            path += "/" + remote
        if not remote:
            require(self.transport.node == s.node)
            remaining(20)
            reply = self.transport.request("POST", path, row["body"], row["request_key"])
        elif action == "cancel":
            reply = self.transport.request("POST", path + "/cancel")
        elif action == "result" and row["state"] == "completed":
            try:
                reply = self.transport.request("GET", path + "/result")
            except Conflict:
                return "unavailable"
            require(type(reply) is dict and set(reply) == {"job_id", "plan_sha256", "result"}
                    and reply["job_id"] == remote and reply["plan_sha256"] == row["digest"]
                    and type(reply["result"]) is dict)
            # The transport bounded the original envelope before parsing.
            data = json.dumps(reply["result"], ensure_ascii=False, allow_nan=False,
                              separators=(",", ":")).encode("utf-8")
            db.execute("UPDATE jobs SET result=? WHERE ref=?", (data, row["ref"]))
            return "online"
        else:
            reply = self.transport.request("GET", path)
        require(type(reply) is dict and set(reply) == {"job_id", "state", "completed", "total"}
                and hex_id(reply["job_id"]) and remote in (None, reply["job_id"])
                and type(reply["state"]) is str and reply["state"] in _NEXT[row["state"]]
                and all(type(reply[k]) is int for k in ("completed", "total"))
                and row["completed"] <= reply["completed"] <= reply["total"] < 2**63
                and row["total"] in (0, reply["total"])
                and (reply["state"] != "completed" or reply["total"] == reply["completed"]))
        unknown = reply["state"] == "unknown"
        db.execute("UPDATE jobs SET remote=?,state=?,completed=?,total=?,blocked=? WHERE ref=?",
                   (reply["job_id"], reply["state"], reply["completed"], reply["total"],
                    unknown, row["ref"]))
        if unknown:
            return "blocked"
        return "online"

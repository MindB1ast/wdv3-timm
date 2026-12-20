"""Operator-only streaming of pinned originals. No HTTP or agent entry point."""

import hashlib
import os
import sqlite3
import stat
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from wdv3_server.contract import Plan
from wdv3_server.manifest import LIMITS, Original

from .pod_client import Denied, PodClient, _reservation, canonical, hex_id, require
from .pod_transport import CHUNK, INPUT_BYTES


def _blocks(stream, size, check):
    while size:
        check()
        length = min(CHUNK, size)
        data = stream.read(length)
        require(len(data) == length)
        size -= length
        yield data
    require(stream.read(1) == b"")


def _send(client, plan, entry, source, deadline):
    session = client.session

    def check():
        require(time.monotonic() < deadline and time.time() < session.deadline
                and client.lease.active(session))

    check()
    before = source.lstat()
    require(stat.S_ISREG(before.st_mode) and before.st_size == entry.size)
    with source.open("rb", buffering=0) as stream:
        require(os.path.samestat(before, os.fstat(stream.fileno())))
        sha = hashlib.sha256()
        pins = []
        for data in _blocks(stream, entry.size, check):
            sha.update(data)
            pins.append(hashlib.sha256(data).digest())
        require(sha.hexdigest() == entry.image_sha256)
        stream.seek(0)

        def verified():
            for block, pin in zip(_blocks(stream, entry.size, check), pins, strict=True):
                require(hashlib.sha256(block).digest() == pin)
                yield block

        check()
        require(client.ready())
        check()
        require(client.transport.node == session.node)
        client.transport.put(entry.ref, plan.sha256, entry.size, verified(), deadline)
        check()


def upload(client: PodClient, ref: str, plan: Plan, entry: Original, source: Path,
           *, grant: str = "") -> None:
    """Return only on 204; never expose a local filename or remote diagnostic."""
    try:
        session = client.session
        deadline = time.monotonic() + min(60, session.deadline - time.time())
        require(hex_id(ref) and type(plan) is Plan and type(entry) is Original
                and plan.protocol == session.protocol and plan.session_id == session.session_id
                and plan.generation == session.generation and plan.role == session.role
                and plan.limits_sha256 == LIMITS and entry.cdn_md5 is None
                and 0 < entry.size <= INPUT_BYTES and plan.inputs.count(entry.commitment) == 1)
        require(session.role in ("prepare", "tag", "search"))
        with client.permission(ref, grant, entry=entry) as (run, expected, _), \
                closing(sqlite3.connect(client.uri, uri=True, timeout=0)) as db, db:
            require(expected is None or expected == plan.sha256)
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT owner,run FROM jobs
                WHERE ref=? AND digest=? AND pin=? AND sent=0 AND blocked=0""",
                             (ref, plan.sha256, canonical(asdict(session)))).fetchone()
            require(row == (grant, run) and not db.execute("SELECT 1 FROM jobs WHERE blocked=1").fetchone())
            require(db.execute("SELECT pin FROM reservation").fetchone()[0] == _reservation(db, session))
            _send(client, plan, entry, source, deadline)
            db.execute("INSERT OR IGNORE INTO uploaded VALUES (?,?,?,?)",
                       (ref, plan.sha256, entry.commitment, len(plan.inputs)))
    except Exception:
        raise Denied("Input transfer not confirmed") from None

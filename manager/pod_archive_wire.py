"""Operator-only reads. Never submit, retry a job or expose a raw transport to MCP."""
from contextlib import closing, contextmanager
from dataclasses import asdict
import hashlib
import http.client
import json
import sqlite3
import time
import zlib

from wdv3_server.inference_export import BLOCK, FRAME, MEDIA
from wdv3_server.archive_stream import V1, V2
from .pod_client import _reservation, canonical, hex_id, require
from .pod_transport import Conflict, unique


@contextmanager
def ledger(client, ref, owner="", run=""):
    require(hex_id(ref))
    with closing(sqlite3.connect(client.uri, uri=True, timeout=0)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        require(db.execute("SELECT pin FROM reservation").fetchone()[0] == _reservation(db, client.session))
        row = db.execute("""SELECT * FROM jobs WHERE ref=? AND owner=? AND run=? AND pin=?
                          AND sent=1 AND blocked=0""",
                         (ref, owner, run, canonical(asdict(client.session)))).fetchone()
        require(row and hex_id(row["remote"]) and hex_id(row["digest"], 64))
        yield db, row


def first_caption(client, ref):
    """Local tag operator API. None means no early result yet."""
    require(client.session.role == "tag")
    with ledger(client, ref) as (db, row):
        db.execute("""CREATE TABLE IF NOT EXISTS first_captions(
            ref TEXT PRIMARY KEY, job TEXT UNIQUE, body BLOB)""")
        job = row["remote"]
        saved = db.execute("SELECT body FROM first_captions WHERE ref=? AND job=?", (ref, job)).fetchone()
        if saved:
            data = json.loads(saved[0], object_pairs_hook=unique)
        else:
            require(time.time() < client.session.deadline and client.ready())
            try:
                data = client.transport._exchange("GET", f"/v1/jobs/{job}/first-caption", "", (), 0, 10)
            except Conflict:
                return None
        require(type(data) is dict and type(data.get("caption")) is str and hex_id(data.get("ref")))
        require(data == dict(event="caption", job_id=job, journal_id=client.session.journal_id,
                             ref=data["ref"], plan_sha256=row["digest"], caption=data["caption"]))
        if client.tag_spec is not None:
            plan, entries = client.tag_spec
            require(plan.sha256 == row["digest"] and entries[0].ref == data["ref"])
        if not saved:
            db.execute("INSERT INTO first_captions VALUES (?,?,?)", (ref, job, canonical(data)))
        return data


def link_for(row, spec, maximum):
    require(row["state"] == "completed" and row["result"] and row["digest"] == spec.plan.sha256)
    require(row["total"] == row["completed"] == len(spec.entries))
    link = json.loads(row["result"], object_pairs_hook=unique)
    require(type(link) is dict and set(link) == {"archive", "size", "schema", "sha256"})
    require(link["schema"] in (V1, V2) and link["archive"] == row["digest"]
            and hex_id(link["sha256"], 64) and type(link["size"]) is int and 0 < link["size"] <= maximum)
    return link


def confirm(client, job, link, check):
    check()
    require(client.ready())
    require(canonical(client.transport.request("GET", f"/v1/jobs/{job}/result")) == canonical(
        dict(job_id=job, plan_sha256=link["archive"], result=link)))
    check()


def _read(response, length):
    try:
        return response.read(length)
    except http.client.IncompleteRead as exc:
        # http.client also wraps malformed chunk lengths in IncompleteRead.
        if isinstance(exc.__cause__, ValueError):
            raise ValueError("Invalid HTTP chunk") from exc
        raise ConnectionError("Interrupted archive response") from exc


def _exact(response, length):
    data = bytearray()
    while len(data) < length:
        part = _read(response, length - len(data))
        if part == b"":
            raise ConnectionError("Interrupted archive block")
        require(type(part) is bytes and len(part) <= length - len(data))
        data.extend(part)
    return data


def receive(client, job, link, offset, check):
    """One bounded SSH exchange, one compressed frame in flight, no implicit retries."""
    confirm(client, job, link, check)
    if offset == link["size"]:
        return
    headers = (f"X-Journal-Id: {client.session.journal_id}\r\nX-Archive-Offset: {offset}\r\n"
               f"X-Archive-SHA256: {link['sha256']}\r\nX-Plan-SHA256: {link['archive']}\r\n")
    seconds = min(60, client.session.deadline - time.time())
    require(seconds > 0)
    with client.transport.response("GET", f"/v1/jobs/{job}/archive", headers, (), 0, seconds) as response:
        require(response.status == 200 and response.getheader("Content-Type") == MEDIA
                and response.getheader("Content-Encoding") is None)
        while offset < link["size"]:
            check()
            header = _exact(response, FRAME.size)
            start, length, packed, sha = FRAME.unpack(header)
            require(start == offset and length == min(BLOCK, link["size"] - offset)
                    and 0 < packed <= BLOCK + 64)
            data = _exact(response, packed)
            decoder = zlib.decompressobj()
            raw = decoder.decompress(data, length + 1)
            require(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail
                    and len(raw) == length and hashlib.sha256(raw).digest() == sha)
            offset += length
            if offset == link["size"]:
                require(_read(response, 1) == b"" and not response.length)
            yield raw, FRAME.size + packed

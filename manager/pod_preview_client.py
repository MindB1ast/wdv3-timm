"""One operator GET after search permission (which can probe the live environment).

Transport timers cover waiting for headers and reading the HTTP body. Synchronous
catalog, lease, owner and filesystem checks must themselves be bounded by the
operator; deadline checks cannot interrupt them or replace an independent Stop.
"""
from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest
import math
import time

from wdv3_server.report_preview import MAX_PACKAGE

from .pod_archive_wire import ledger
from .pod_client import Denied, Session, hex_id, require
from .pod_transport import CHUNK, HTTPProtocol, _deadline, remaining


@dataclass(frozen=True, repr=False)
class PreviewPermit:
    """Trusted operator pins, independent of the supplied token and HTTP reply."""
    session: Session
    ref: str
    owner: str
    run: str
    job: str
    plan_sha256: str
    token_sha256: str  # SHA-256 of the ASCII header value
    maximum: int
    deadline: float  # absolute monotonic cutoff before Stop

    def __post_init__(self):
        require(type(self.session) is Session and self.session.role == "search"
                and type(self.owner) is str and self.owner
                and all(hex_id(x) for x in (self.ref, self.run, self.job))
                and hex_id(self.plan_sha256, 64) and hex_id(self.token_sha256, 64)
                and type(self.maximum) is int and 0 < self.maximum <= MAX_PACKAGE
                and type(self.deadline) in (float, int) and math.isfinite(self.deadline))


def _body(response, maximum, check):
    require(response.status == 200
            and response.getheader("Content-Type") == "application/octet-stream"
            and response.getheader("Transfer-Encoding") is None
            and response.getheader("Content-Encoding") is None)
    # HTTPResponse joins duplicate fields with ", "; accept one canonical length.
    length = response.getheader("Content-Length")
    require(type(length) is str and 0 < len(length) <= len(str(maximum))
            and length.isascii() and length.isdecimal() and length[0] != "0")
    size = int(length)
    require(size <= maximum and response.length == size)
    packet = bytearray()
    while len(packet) < size:
        check()
        limit = min(CHUNK, size - len(packet))
        block = response.read(limit)
        require(type(block) is bytes and 0 < len(block) <= limit)
        packet.extend(block)
    check()
    # http.client stops at Content-Length. This is HTTP message EOF, not proof
    # of physical socket EOF; the single-use transport discards the connection.
    require(response.length == 0 and response.read(1) == b"")
    return bytes(packet)


def _receive(client, permit, token):
    require(type(permit) is PreviewPermit and hex_id(token, 64)
            and compare_digest(sha256(token.encode("ascii")).hexdigest(), permit.token_sha256))
    session = permit.session
    transport, lease = client.transport, client.lease
    require(isinstance(transport, HTTPProtocol))
    bearer = transport.token
    require(type(bearer) is str and bearer and not compare_digest(bearer.lower(), token))

    def check_binding():
        require(client.session == session and client.transport is transport
                and client.lease is lease and transport.node == session.node
                and compare_digest(transport.token, bearer))

    def check():
        check_binding()
        require(time.time() < session.deadline and time.monotonic() < permit.deadline
                and lease.active(session) is True)
        # The lease callback can replace the wire even on the last check.
        check_binding()
        return remaining(min(60, session.deadline - time.time(), permit.deadline - time.monotonic()))

    def verify_job(row):
        require(row["state"] == "completed" and row["remote"] == permit.job
                and row["digest"] == permit.plan_sha256)

    check()
    binding = permit.ref, permit.owner, permit.run
    claim = permit.ref, permit.job, permit.token_sha256
    # Reject stale jobs and replays locally before permission's live probe.
    with ledger(client, *binding) as (db, row):
        verify_job(row)
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='preview_claims'").fetchone():
            require(not db.execute("SELECT 1 FROM preview_claims WHERE ref=? OR job=? OR token_sha256=?",
                                   claim).fetchone())

    # Share the remaining transport budget with the environment exchange.
    check()
    budget = _deadline.set(min(permit.deadline, _deadline.get() or permit.deadline,
                               time.monotonic() + session.deadline - time.time()))
    try:
        with client.permission(*binding) as (run, plan, entries):
            require(run == permit.run and plan == permit.plan_sha256 and entries)
            check()
            # Recheck atomically and commit before sending the preview token.
            # Even an ambiguous failure burns the claim. No ledger lock over I/O.
            with ledger(client, *binding) as (db, row):
                verify_job(row)
                db.execute("""CREATE TABLE IF NOT EXISTS preview_claims(
                    ref TEXT PRIMARY KEY, job TEXT UNIQUE, token_sha256 TEXT UNIQUE)""")
                check_binding()
                db.execute("INSERT INTO preview_claims VALUES (?,?,?)", claim)

            path = f"/v1/jobs/{permit.job}/report-preview"
            headers = f"X-WDV3-Preview: {token}\r\n"
            with transport.response("GET", path, headers, (), 0, check()) as response:
                check()
                packet = _body(response, permit.maximum, check)
            check()
    finally:
        _deadline.reset(budget)
    check()
    return packet


def receive(client, permit: PreviewPermit, *, token: str) -> bytes:
    """Return untrusted bytes only for pod_report_preview.save with independent approval/key."""
    try:
        return _receive(client, permit, token)
    except Exception:
        # A transport exception may include request headers or echoed peer data.
        pass
    raise Denied("Preview unavailable")

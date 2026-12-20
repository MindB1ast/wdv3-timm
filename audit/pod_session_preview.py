"""Operator-only local handoff or one prepaid GET on the archive's SSH transport.

Only a successful summary publishes a private spool name. Neither finding
a file nor a producer's claimed digest constitutes a receipt. Keep the
Manager approval and dedicated key independent of the packet and journal.
"""
import asyncio
from concurrent.futures import Future
from contextlib import closing, contextmanager
from contextvars import copy_context
from dataclasses import dataclass
from hashlib import sha256
import hmac
import json
import secrets
import sqlite3
from threading import Thread
import time

from manager import pod_report_preview as manager
from manager.optimizer_contract import digest as manager_digest
from manager.pod_transport import unique
from wdv3_server import report_preview as wire
from wdv3_server.contract import digest, is_hex
from wdv3_server.manifest import check_manifest

from .remote_rental import Blocked, number
from .pod_session_limits import OVERHEAD, exchange


@dataclass(frozen=True)
class Preview:
    """Public approval pins: SHA-256 of Approval.header() and of the dedicated key.

    The header fixes count, ordered frames and geometry. Reserve the entire
    packet ceiling as download; this local handoff has no outbound request.
    """
    selection_sha256: str
    key_sha256: str
    maximum: int
    timeout_s: int
    close_reserve_s: int

    def traffic(self):
        return 0, self.maximum

    def validate(self, series):
        last = series.portions[-1]
        number(self.close_reserve_s, 5)
        if (last.plan.role != "search" or any((p.run, p.grant) != (last.run, last.grant)
                                              for p in series.portions)
                or not is_hex(self.selection_sha256, 64) or not is_hex(self.key_sha256, 64)
                or number(self.maximum, 1) > wire.MAX_PACKAGE or number(self.timeout_s, 1) > 30):
            raise Blocked("invalid preview scope or limits")


@dataclass(frozen=True)
class RemotePreview(Preview):
    token_sha256: str

    def validate(self, series):
        super().validate(series)
        if not wire.is_pin(self.token_sha256):
            raise Blocked("missing preview token pin")

    def traffic(self):
        # LiveSearchEnvironment POST inside permission(), then the sole GET.
        up, down = exchange(1024)
        return up + OVERHEAD, down + self.maximum + OVERHEAD


@dataclass(frozen=True, repr=False)
class Handoff:
    """Private, detached operator input. Packet bytes are consumed only after import."""
    approved: manager.Approval
    key: bytes
    packet: bytes


@dataclass(frozen=True, repr=False)
class RemoteHandoff:
    approved: manager.Approval
    key: bytes
    token: str


def authorize(series, handoff, entries):
    """Check independent operator inputs, never derive approval from packet bytes."""
    spec = series.preview
    remote = type(spec) is RemotePreview
    if type(handoff) is not (RemoteHandoff if remote else Handoff) or type(handoff.approved) is not manager.Approval:
        raise Blocked("missing preview authorization")
    if remote and (not is_hex(handoff.token, 64) or type(handoff.key) is not bytes
                   or hmac.compare_digest(bytes.fromhex(handoff.token), handoff.key)
                   or not hmac.compare_digest(sha256(handoff.token.encode("ascii")).hexdigest(), spec.token_sha256)):
        raise Blocked("preview token mismatch")
    approved = handoff.approved
    selection = approved.selection
    last = series.portions[-1]
    check_manifest(last.plan, entries)
    images = {e.ref: e for e in entries}
    if (not is_hex(approved.split_id) or approved.split_id != series.split
            or sha256(approved.header()).hexdigest() != spec.selection_sha256
            or type(handoff.key) is not bytes or len(handoff.key) != 32
            or sha256(handoff.key).hexdigest() != spec.key_sha256
            or selection.plan_sha256 != last.plan.sha256
            or selection.sealed_manifest_sha256 != last.plan.split_sha256
            or selection.run_id_sha256 != manager_digest(last.run)
            or approved.originals != frozenset(e.image_sha256 for e in entries)
            or any(f.ref not in images or images[f.ref].image_sha256 != f.image_sha256
                   or sorted((images[f.ref].width, images[f.ref].height)) != sorted((f.width, f.height))
                   for f in selection.frames)):
        raise Blocked("preview binding mismatch")


@contextmanager
def immediate_supervision(rental):
    """Control loop only: live branch of Rental._supervised, with no lock wait
    or recovery. A missing heartbeat or busy journal denies the transfer.
    Never lend the Stop journal lock to the SSH worker.
    """
    with closing(sqlite3.connect(rental.path.resolve().as_uri() + "?mode=rw", uri=True, timeout=0)) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT state FROM journal ORDER BY rowid DESC LIMIT 1").fetchone()
        current = json.loads(row[0], object_pairs_hook=unique)
        beat = current.get("watch")
        recovery = current.get("watch_recovery")
        if (not beat or not rental._same_monitor(current, beat) or current.get("monitor_failure")
                or (recovery and recovery.get("outcome") != "recovered")):
            raise Blocked("preview supervision unavailable")
        yield current


class Transfer:
    """One exchange. Only the loop can admit a write or record a guard refusal."""

    def __init__(self, client, material, imported):
        self.loop = asyncio.get_running_loop()
        self.client, self.material, self.imported = client, material, imported
        self.permit = None
        self.probed = False
        self.used = False
        self.failure = None
        self.denied = self.loop.create_future()

    def check_live(self, transport):
        if (transport.cancelled.is_set() or self.client.transport is not transport
                or transport.guard.now() >= self.cutoff or time.monotonic() >= self.end):
            raise TimeoutError

    def supervise(self, transport):
        reply = Future()

        def verify():
            try:
                self.check_live(transport)
            except TimeoutError:
                reply.set_result(False)
                return
            try:
                transport.guard.supervise(immediate=True)
            except Exception as exc:
                # receive deliberately redacts transport exceptions. Keep this
                # failure on the loop, outside that redaction boundary.
                self.failure = exc
                transport.cancelled.set()
                self.denied.set_result(None)
            reply.set_result(self.failure is None)

        self.check_live(transport)
        self.loop.call_soon_threadsafe(verify)
        if not reply.result(timeout=max(0, self.end - time.monotonic())):
            raise Blocked("preview denied")
        self.check_live(transport)

    def admit(self, transport, method, path, headers, blocks, size):
        self.check_live(transport)
        if self.used or self.permit is None or transport.channel is not None:
            raise Blocked("invalid preview exchange")
        if method == "POST" and path == "/v1/environment" and not self.probed:
            if (not 0 < size <= 1024 or type(blocks) is not tuple or len(blocks) != 1
                    or type(blocks[0]) is not bytes or len(blocks[0]) != size
                    or headers != f"Content-Type: application/json\r\nContent-Length: {size}\r\n"):
                raise Blocked("invalid environment request")
            request = json.loads(blocks[0], object_pairs_hook=unique)
            if not is_hex(request.pop("nonce")) or request != self.permit.session.identity():
                raise Blocked("wrong environment session")
            self.probed = True
        elif (self.probed and method == "GET" and path == f"/v1/jobs/{self.permit.job}/report-preview"
              and headers == f"X-WDV3-Preview: {transport.guard.handoff.token}\r\n"
              and blocks == () and size == 0):
            self.used = True
        else:
            raise Blocked("invalid preview exchange")
        self.supervise(transport)

    def packet(self, token):
        from manager import pod_archive, pod_preview_client
        from manager.pod_archive_wire import ledger, link_for
        from wdv3_server.archive_stream import V2

        transport = self.client.transport
        self.check_live(transport)
        part = transport.portion
        spec = transport.guard.series.preview
        plan = part.plan.sha256
        folder = self.material.archive_root / plan
        if folder.is_symlink():
            raise Blocked("invalid archive folder")
        receipt = pod_archive._load(folder / "receipt.json")
        if (digest(receipt) != self.imported or receipt["schema"] != "pod-import-v1"
                or receipt["status"] != "imported" or receipt["plan"] != plan
                or receipt["journal"] != part.session.journal_id or receipt["link"]["schema"] != V2):
            raise Blocked("unverified preview archive")
        with ledger(self.client, part.ref, part.grant, part.run) as (db, row):
            saved = db.execute("SELECT pin,state FROM archive_transfer WHERE ref=?", (part.ref,)).fetchone()
            if (not saved or saved["pin"] != receipt["pin"]
                    or json.loads(saved["state"], object_pairs_hook=unique)["receipt"] != self.imported
                    or receipt["link"] != link_for(row, self.material.spec, part.archive_bytes)
                    or receipt["job"] != row["remote"]):
                raise Blocked("changed preview job")
            job = row["remote"]
        self.check_live(transport)
        self.permit = pod_preview_client.PreviewPermit(part.session, part.ref, part.grant, part.run, job,
                                                        plan, spec.token_sha256, spec.maximum, self.end)
        packet = pod_preview_client.receive(self.client, self.permit, token=token)
        self.check_live(transport)
        if not self.used:
            raise Blocked("missing preview exchange")
        return packet


def _stage(path, handoff, maximum, decision, result, transfer=None):
    # Neither a late response nor a late disk write can publish a receipt.
    try:
        packet = handoff.packet if transfer is None else transfer.packet(handoff.token)
        if type(packet) is not bytes or not 32 < len(packet) <= maximum or decision.done():
            return
        pin = sha256(packet).hexdigest()
        saved = manager.save(path, packet, approved=handoff.approved, key=handoff.key)
        if not decision.done() and is_hex(saved, 64) and saved == pin and not path.is_symlink():
            with path.open("rb") as stream:
                verified = stream.read(len(packet) + 1) == packet
            if verified:
                result.set_result(pin)
    except Exception:
        pass  # Don't put exception text, paths or key material in the report.
    finally:
        if not result.done():
            result.set_result(None)
        if not decision.result():
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass  # Unreferenced private spools are never consumed.


async def stage(window, directory, transfer=None):
    # Full guard checks belong to Window.step(archive) and the receipt/close
    # path. Remote admission additionally checks a live heartbeat without recovery.
    spec = window.series.preview
    started = time.monotonic()
    now = window.now()
    cutoff = min(window.limit - spec.close_reserve_s, now + spec.timeout_s)
    if cutoff <= now:
        return None
    end = started + (cutoff - now)
    if transfer is not None:
        transfer.cutoff, transfer.end = cutoff, end
    decision = Future()
    result = Future()
    try:
        path = directory / (".preview-" + secrets.token_hex(16))
        # Match Manager I/O: preserve the caller's context (including any
        # tighter transport deadline), but never join a stuck worker before Stop.
        args = (_stage, path, window.handoff, spec.maximum, decision, result, transfer)
        Thread(target=copy_context().run, args=args, daemon=True).start()
    except (OSError, RuntimeError):
        decision.set_result(False)
        return None
    try:
        remaining = min(end - time.monotonic(), cutoff - window.now())
        if remaining <= 0:
            return None
        pending = [asyncio.wrap_future(result)]
        if transfer is not None:
            pending.append(transfer.denied)
        done, _ = await asyncio.wait(pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
        if transfer is not None and transfer.failure is not None:
            return None
        if done and result.result() is not None and window.now() < cutoff and time.monotonic() < end:
            decision.set_result(True)
            return path, result.result()
    finally:
        if not decision.done():
            decision.set_result(False)
    return None


def _reload(path, pin, handoff, result):
    try:
        evidence = manager.reload(path, approved=handoff.approved, key=handoff.key, package_sha256=pin)
        records = evidence["preview_records"]
        if (evidence["package_sha256"] == pin and tuple(records) == handoff.approved.frame_ids
                and evidence["previews_sha256"] == manager_digest(records)):
            result.set_result(evidence["previews_sha256"])
    except Exception:
        pass
    finally:
        if not result.done():
            result.set_result(None)


def confirm(window):
    """Offline after confirmed Stop and billing. Only the control thread publishes."""
    if window.staged is None:
        return
    path, pin = window.staged
    try:
        result = Future()
        timeout = window.series.preview.timeout_s
        end = time.monotonic() + timeout
        Thread(target=_reload, args=(path, pin, window.handoff, result), daemon=True).start()
        records_pin = result.result(timeout=max(0, end - time.monotonic()))
        if is_hex(records_pin, 64):
            # For BeforeReplay this is only the initial package journal;
            # pod_visual_handoff.bind_after_stop must bind independent replay pins.
            journal = manager.journal_pin(approved=window.handoff.approved, package_sha256=pin)
            if not is_hex(journal, 64) or time.monotonic() >= end:
                return
            window.report["preview"] = dict(status="complete", spool=path.name, package_sha256=pin,
                                            previews_sha256=records_pin, journal_sha256=journal,
                                            selection_sha256=window.series.preview.selection_sha256,
                                            receipt=window.report["confirmed"][-1])
    except Exception:
        pass

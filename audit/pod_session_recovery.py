"""Offline evidence for a failed activation. Never clear or rewrite a sent position."""
import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from manager.locking import locked
from manager.pod_client import _reservation, canonical
from wdv3_server.contract import digest, is_hex
from .remote_rental import Blocked


def require(ok):
    if not ok:
        raise Blocked("unproven unsent position")


def pristine(directory, part):
    """A single provisioned job, no wire intent, upload or result. No DB creation."""
    path = directory / "pod-jobs.sqlite"
    require(path.is_file() and not path.is_symlink())
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
        db.execute("BEGIN")
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)])
        pin = _reservation(db, part.session)
        require(db.execute("SELECT pin FROM reservation").fetchall() == [(pin,)])
        body = canonical(part.plan.request(part.session.journal_id))
        require(db.execute("""SELECT ref,pin,owner,run,digest,body,sha,sent,remote,state,completed,total,
                              result,blocked FROM jobs""").fetchall() == [
            (part.ref, canonical(asdict(part.session)), part.grant, part.run, part.plan.sha256,
             body, hashlib.sha256(body).hexdigest(), 0, None, "unknown", 0, 0, None, 0)])
        require(not db.execute("SELECT 1 FROM uploaded LIMIT 1").fetchone())
        require(is_hex(db.execute("SELECT request_key FROM jobs").fetchone()[0]))
        stat = path.stat()
        with path.open("rb") as stream:
            fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
        return digest([pin, str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, fingerprint])


def release_unsent(rental, initial, series, *, catalog: Path, directory: Path, summary_sha256):
    """Separate operator action after Stop; independently pinned summary is mandatory."""
    from .pod_session import next_position, registry

    approval = series.approval(initial)
    path = registry(catalog, series, create=False)
    with locked(path / "lock"), locked(directory / "pod-operator.lock"), rental.locked() as current:
        require(rental._binding(current) == rental._binding(initial))
        require(current["quote"] == initial["quote"] and current["deadline"] == initial["deadline"]
                and current["claimed"] == current["session"] and current["reason"] == "failure")
        require(current["status"] == current["observed"] == current["desired"] == "stopped"
                and current["pending"] is None and not current.get("billing_unverified")
                and current["compatible"] is True and current["currency"] == "RUB")
        summary = json.loads((path / ("summary-" + approval)).read_bytes())
        require(digest(summary) == summary_sha256 and summary["approval"] == approval
                and summary["success"] is False and summary["stopped"] is True
                and summary["billing_verified"] is True and summary.get("guard_error") is None
                and summary.get("original_error") and summary.get("stop_error") is None
                and summary["initial_cost"] == initial["initial_cost"] and summary["cost_kop"] == current["cost_kop"])
        prefix = (*series.prefix, *summary["confirmed"])
        next_position(path, prefix, pending=True)
        index = len(prefix)
        part = series.portions[len(summary["confirmed"])]
        file = path / f"claim-{index}"
        claim = json.loads(file.read_bytes())
        require(summary.get("activation_failed") == digest(claim)
                and claim["approval"] == approval and claim["index"] == index
                and claim["previous"] == (prefix[-1] if prefix else None)
                and claim["plan"] == part.plan.sha256 and claim["ref"] == part.ref
                and claim["pristine"] == pristine(directory, part))
        require(not (path / ("dispatch-" + digest(claim))).exists())
        lease = directory / "pod-lease.json"
        require(not lease.exists() or json.loads(lease.read_bytes()).get("active") is False)
        archive = path / f"unsent-{index}-{approval}"
        require(not archive.exists())
        file.rename(archive)
        return digest(claim)

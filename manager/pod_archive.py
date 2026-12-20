"""Private operator handoff. No submit/cancel, provider, agent route or parity claim."""
from contextlib import contextmanager
from dataclasses import asdict
import errno
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import time

from Scripts.low_ram_monitor import LowRamMonitor
from wdv3_server.contract import digest
from wdv3_server.inference import Inference, SCHEMA
from wdv3_server.inference_export import BLOCK
from wdv3_server.manifest import MIB, RESERVE
from wdv3_server.runtime import check_space, private_directory
from .locking import locked
from .pod_archive_check import dictionary, validate
from .pod_archive_wire import confirm, ledger, link_for, receive
from .pod_client import canonical, hex_id, require
from .pod_transport import unique


def _sync(directory):
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _rollback_sync(directory, error):
    try:
        _sync(directory)
    except OSError as cleanup:
        error.add_note(f"Rollback directory sync failed: {cleanup}")


@contextmanager
def _archive_storage():
    # Includes transaction commit, not just temporary parity tables.
    try:
        yield
    except sqlite3.Error as exc:
        if getattr(exc, "sqlite_errorcode", 0) & 255 == sqlite3.SQLITE_FULL:
            raise OSError(errno.ENOSPC, "archive storage full") from exc
        raise


def _save(path, value):
    temp = path.with_suffix(".tmp")
    require(not temp.is_symlink())
    with temp.open("wb") as stream:
        body = canonical(value)
        require(stream.write(body) == len(body))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    _sync(path.parent)


def _load(path):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 8 * MIB)
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def _hash(stream, length, check, result=None):
    if result is None:
        result = hashlib.sha256()
    while length:
        check()
        block = stream.read(min(length, MIB))
        require(block)
        length -= len(block)
        result.update(block)
    return result


@contextmanager
def _authority(client, spec, ref, grant):
    """Keep the live search authorization and preparation facts in one transaction."""
    if spec.plan.role == "tag":
        require(not grant)
        yield "", None
        return
    from .pod_api import Approval, search_access
    from .pod_preparation import LiveSearchEnvironment, authorize_search, _evidence

    approval = client.approval
    require(type(approval) is Approval and approval.catalog is approval.access.catalog)
    plan, permission = approval.plans[ref]
    require(plan == spec.plan)
    with search_access(approval.access, grant, write=True, surface="queue") as (db, scope, run):
        client.check_owner(ref, grant, run, plan.sha256)
        entries = authorize_search(db, scope, approval.campaign, approval.keys,
            node_sha256=client.transport.node, plan=plan, grant=permission,
            search_environment=LiveSearchEnvironment(client.session, client.transport))
        require(entries == spec.entries)
        # authorize_search just verified every receipt. The seal replaces refs.
        facts = {f["image_sha256"]: f for _, receipt in _evidence(db) for f in receipt["frames"]}
        yield run, {e.ref: dict(facts[e.image_sha256], ref=e.ref) for e in entries}


def _checkpoint(db, path, pin, state):
    # Data fsync precedes SQLite FULL commit. The independent watermark makes
    # a rolled-back ledger distinguishable from an unacknowledged file tail.
    db.execute("UPDATE archive_transfer SET state=? WHERE pin=?", (canonical(state), pin))
    db.commit()
    _save(path / "progress.json", dict(pin=pin, **state))
    db.execute("BEGIN IMMEDIATE")


def _download(client, db, path, pin, state, job, link, check, traffic_limit):
    data = path / "archive.jsonl"
    require(not data.is_symlink() and (not state["offset"] or data.is_file()))
    with data.open("r+b" if data.exists() else "x+b") as output:
        offset = state["offset"]
        require(0 <= offset <= link["size"] and (offset == link["size"] or offset % BLOCK == 0))
        witness = path / "progress.json"
        mark = _load(witness) if witness.exists() else None
        if mark is not None:
            previous = mark["offset"]
            require(mark["pin"] == pin and mark["receipt"] is None and type(previous) is int
                    and 0 <= previous <= offset and offset - previous <= MIB)
            sha = _hash(output, previous, check)
            require(sha.hexdigest() == mark["prefix"])
            if previous < offset:
                require(mark["traffic"] < state["traffic"])
                _hash(output, offset - previous, check, sha)
            else:
                require(mark == dict(pin=pin, **state))
        else:
            require(offset <= MIB)
            sha = _hash(output, offset, check)
        require(sha.hexdigest() == state["prefix"])
        if offset and (mark is None or mark["offset"] != offset):
            _save(witness, dict(pin=pin, **state))
        if offset == link["size"]:
            require(state["prefix"] == link["sha256"] and not output.read(1))
            return
        output.truncate(offset)
        check_space(path, link["size"] - offset)
        traffic = state["traffic"]
        for block, wire in receive(client, job, link, offset, check):
            traffic += wire
            require(traffic <= traffic_limit)
            require(output.write(block) == len(block))
            sha.update(block)
            offset += len(block)
            if offset == link["size"] or offset - state["offset"] >= MIB:
                output.flush()
                os.fsync(output.fileno())
                state.update(offset=offset, prefix=sha.hexdigest(), traffic=traffic)
                _checkpoint(db, path, pin, state)
        require(offset == link["size"] and sha.hexdigest() == link["sha256"])


def _file_pin(info):
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


@contextmanager
def _pinned(data, identity):
    # Compare like probes: on Windows fstat and lstat need not expose the
    # same IDs or timestamp resolution. Never follow a substituted link.
    require(_file_pin(data.lstat()) == identity)
    with data.open("rb") as stream:
        opened = _file_pin(os.fstat(stream.fileno()))
        require(opened[2] == identity[2] and (os.name == "nt" or opened == identity))
        require(_file_pin(data.lstat()) == identity)
        yield stream
        require(_file_pin(os.fstat(stream.fileno())) == opened and _file_pin(data.lstat()) == identity)


class _ValidatedBytes:
    """Hash exactly the bytes consumed by either validator, including framing."""
    def __init__(self, stream):
        self.stream = stream
        self.file_hash = hashlib.sha256()
        self.range_hash = None

    def _record(self, data):
        self.file_hash.update(data)
        if self.range_hash is not None:
            self.range_hash.update(data)
        return data

    def read(self, size):
        return self._record(self.stream.read(size))

    def readline(self, size):
        return self._record(self.stream.readline(size))

    def tell(self):
        # validate marks the first offset after the header, then yields one
        # [offset,stop) range at a time without reading ahead into the next.
        if self.range_hash is None:
            self.start = self.stream.tell()
            self.range_hash = hashlib.sha256()
        return self.stream.tell()

    def finish(self, part):
        require(self.range_hash is not None and part["offset"] == self.start
                and part["stop"] == self.stream.tell() > self.start)
        value = self.range_hash.hexdigest()
        self.range_hash = None
        return value


def _receipts(path, spec, labels, prepared, check, memory, pin, link, early, identity):
    receipts = []
    previous = pin
    data = path / "archive.jsonl"
    with _pinned(data, identity) as source:
        stream = _ValidatedBytes(source)
        for part in validate(stream, spec, labels, memory, prepared, early, schema=link["schema"], scratch=path):
            check()
            receipt = dict(part, previous=previous, sha256=stream.finish(part),
                           inputs=digest(spec.plan.inputs[part["start"]:part["end"]]))
            previous = digest(receipt)
            receipts.append(receipt)
        require(source.tell() == link["size"] and stream.file_hash.hexdigest() == link["sha256"])
    return dict(schema="pod-import-v1", pin=pin, link=link, ranges=receipts,
                head=previous, status="imported", parity="pending")


def _published(path, pin, state, link, check, *, pending=False, repair_progress=False):
    require(path.is_dir() and not path.is_symlink())
    marker = path / ("receipt.pending" if pending else "receipt.json")
    other = path / ("receipt.json" if pending else "receipt.pending")
    require(not other.exists() and not other.is_symlink())
    require("file" in state and state["offset"] == link["size"] and state["prefix"] == link["sha256"])
    data = path / "archive.jsonl"
    with _pinned(data, state["file"]) as stream:
        require(_hash(stream, link["size"], check).hexdigest() == link["sha256"] and not stream.read(1))
        check()
        receipt = _load(marker)
        require(receipt["pin"] == pin and digest(receipt) == state["receipt"] and receipt["link"] == link)
        progress = path / "progress.json"
        expected = dict(pin=pin, **state)
        observed = _load(progress)
        if repair_progress and observed != expected:
            # SQLite committed the receipt but replacing progress failed.
            # Only the exact preceding, complete download checkpoint is legal.
            prior = dict(expected, receipt=None)
            del prior["file"]
            require(observed == prior)
            _save(progress, expected)
            observed = _load(progress)
        require(observed == expected)
    return receipt


def _publish(work, final, pin, state, link, check):
    # The directory may have moved before a crash. Only receipt.json commits
    # visibility. Never put that name in a directory about to be moved.
    if work.exists():
        require(not final.exists() and not (work / "receipt.json").exists())
        _published(work, pin, state, link, check, pending=True, repair_progress=True)
        _sync(work)
        work.rename(final)
    pending = final / "receipt.pending"
    marker = final / "receipt.json"
    try:
        _sync(final.parent)
        _published(final, pin, state, link, check, pending=True)
        require(not marker.exists() and not marker.is_symlink())
        pending.rename(marker)
        _sync(final)
        return _published(final, pin, state, link, check)
    except BaseException as error:
        try:
            if not final.is_symlink() and final.is_dir():
                if marker.exists() and not pending.exists():
                    os.replace(marker, pending)
                    _rollback_sync(final, error)
                if not work.exists():
                    os.rename(final, work)
                    _rollback_sync(work.parent, error)
        except OSError as cleanup:
            error.add_note(f"Archive rollback failed: {cleanup}")
        raise


def import_archive(client, ref, spec, *, root, vocabulary, maximum, traffic_limit, grant="", schema=SCHEMA):
    """One explicit operator attempt for a completed, locally cached result."""
    require(type(spec) is Inference and hex_id(ref) and type(maximum) is int
            and type(traffic_limit) is int and 0 < maximum <= 2**63-1 and traffic_limit > 0)
    spec.__post_init__()
    session = client.session
    plan = spec.plan
    require((plan.role, plan.session_id, plan.generation) ==
            (session.role, session.session_id, session.generation))
    root = Path(root)
    private_directory(root)
    monitor = LowRamMonitor()

    def memory(size):
        require(monitor.preflight()["available_bytes"] >= RESERVE + size)

    def check():
        require(time.time() < session.deadline and client.transport is not None
                and client.transport.node == session.node and client.lease.active(session))

    memory(MIB)
    check()
    labels = dictionary(Path(vocabulary), plan.vocabulary_sha256)
    with locked(root / ".import.lock"), _authority(client, spec, ref, grant) as (run, prepared), \
            _archive_storage(), ledger(client, ref, grant, run) as (db, row):
        link = link_for(row, spec, maximum)
        require(link["schema"] == schema)
        early = None
        if plan.role == "tag" and db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='first_captions'").fetchone():
            saved_caption = db.execute("SELECT body FROM first_captions WHERE ref=?", (ref,)).fetchone()
            if saved_caption:
                early = json.loads(saved_caption[0], object_pairs_hook=unique)
                require(early["job_id"] == row["remote"] and early["plan_sha256"] == plan.sha256
                        and early["journal_id"] == session.journal_id)
        pin = digest(dict(ref=ref, session=asdict(session), job=row["remote"], key=row["request_key"],
                          plan=plan.sha256, link=link, owner=grant, run=run, root=str(root.resolve()),
                          cost=row["cost"], maximum=maximum, traffic_limit=traffic_limit))
        final = root / plan.sha256
        work = root / ("." + plan.sha256 + ".partial")
        require(not final.is_symlink() and not work.is_symlink())
        db.execute("""CREATE TABLE IF NOT EXISTS archive_transfer(
            ref TEXT PRIMARY KEY, pin TEXT UNIQUE NOT NULL, state BLOB NOT NULL)""")
        saved = db.execute("SELECT pin,state FROM archive_transfer WHERE ref=?", (ref,)).fetchone()
        if saved is None:
            require(not final.exists() and not work.exists())
            state = dict(offset=0, prefix=hashlib.sha256().hexdigest(), traffic=0, receipt=None)
            db.execute("INSERT INTO archive_transfer VALUES (?,?,?)", (ref, pin, canonical(state)))
            db.commit()
            db.execute("BEGIN IMMEDIATE")
        else:
            require(saved["pin"] == pin)
            state = json.loads(saved["state"], object_pairs_hook=unique)
        if final.exists():
            require(not work.exists())
            if (final / "receipt.json").exists():
                _sync(final)
                return _published(final, pin, state, link, check)
            require(state["receipt"] and (final / "receipt.pending").is_file())
            confirm(client, row["remote"], link, check)
            return _publish(work, final, pin, state, link, check)
        require(not state["offset"] or work.is_dir())
        private_directory(work)
        witness = work / "progress.json"
        require(not witness.is_symlink())
        if not state["receipt"]:
            require(not (work / "receipt.json").exists())
            _download(client, db, work, pin, state, row["remote"], link, check, traffic_limit)
            require(_load(witness) == dict(pin=pin, **state))
            state["file"] = _file_pin((work / "archive.jsonl").lstat())
            receipt = _receipts(work, spec, labels, prepared, check, memory, pin, link, early, state["file"])
            receipt.update(job=row["remote"], plan=plan.sha256, reserved_cost=row["cost"],
                           traffic=state["traffic"], journal=session.journal_id)
            _save(work / "receipt.pending", receipt)
            state["receipt"] = digest(receipt)
            _checkpoint(db, work, pin, state)
        confirm(client, row["remote"], link, check)
        return _publish(work, final, pin, state, link, check)

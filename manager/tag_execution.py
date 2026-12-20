"""Ordinary tag jobs only. The queue supplies IDs, never paths or credentials."""
from concurrent.futures import CancelledError
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat
import time
from typing import Callable, Literal

from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal, REASON_RESERVE
from wdv3_server.archive_stream import Reader, V2, locations
from wdv3_server.contract import PROTOCOL, Plan, digest
from wdv3_server.inference import Inference
from wdv3_server.manifest import LIMITS, MIB, RESERVE, Memory, Original, schedule
from wdv3_server.runtime import private_directory
from . import catalog as index
from .locking import locked
from .optimizer_contract import validate_profile
from .pod_api import GuardLease, configured_client
from .pod_archive import _load, _published, _save, _sync, import_archive
from .pod_archive_check import dictionary
from .pod_archive_wire import link_for
from .pod_client import (Denied, Plan as Reservation, PodClient, Session, _reservation,
                         canonical, hex_id, provision, require)
from .pod_transport import SSHTransport, unique
from .pod_upload import upload
from .tag_jobs import Item, TagPaused, TagRejected, binding, check_inputs

MAXIMUM = 8 << 30
TRAFFIC_LIMIT = 9 << 30


class OutcomeUnknown(RuntimeError):
    """Keep the queue and placement blocked until operator reconciliation."""


class _PreWriteDenied(Exception):
    """Local refusal before transport handoff, distinct from a network failure."""


class _ResourceStop(Exception):
    """Internal only: shutdown and durable evidence must precede TagPaused."""

    def __init__(self, stage, code):
        self.stage, self.code = stage, code


def _absolute(value):
    require(type(value) is str and "\0" not in value and Path(value).is_absolute()
            and ".." not in Path(value).parts)
    return Path(value)


def _settings(catalog):
    path = catalog.data / "tag-execution.json"
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
    if os.name == "posix":
        require(info.st_uid == os.geteuid() and not info.st_mode & 0o077)
    with path.open("rb") as stream:
        raw = stream.read(MIB + 1)
    require(len(raw) <= MIB)
    cfg = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    require(set(cfg) == {"schema", "profiles"} and cfg["schema"] == "tag-execution-v1"
            and type(cfg["profiles"]) is list)
    result = {}
    for row in cfg["profiles"]:
        require(set(row) == {"id", "profile", "vocabulary", "local", "remote"})
        key = row["id"]
        require(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", key) and key not in result)
        p = validate_profile(row["profile"])
        require(hex_id(p["tagger"]["labels_sha256"], 64) and hex_id(p["tagger"]["weights_sha256"], 64))
        require(all(d["kind"] == "yolo" and d["name"].lower() in ("person", "face")
                    and hex_id(d["model_sha256"], 64) for d in p["detectors"]))
        _absolute(row["vocabulary"])
        local, remote = row["local"], row["remote"]
        require(local is not None or remote is not None)
        if local is not None:
            require(set(local) == {"python", "wd_models", "yolo_models", "devices"})
            for name in ("python", "wd_models", "yolo_models"):
                _absolute(local[name])
            require(type(local["devices"]) is dict and local["devices"]
                    and set(local["devices"]) <= {"cpu", "cuda"})
            for device, settings in local["devices"].items():
                require(set(settings) == {"versions_sha256", "workspace"}
                        and hex_id(settings["versions_sha256"], 64))
                memory = Memory(**settings["workspace"])
                require(memory.ram > 0 and (memory.vram > 0) == (device == "cuda"))
        if remote is not None:
            require(set(remote) == {"directory", "ref", "session_sha256", "plan_sha256",
                                    "own_host", "isolated", "cuda_verified", "versions_verified"})
            _absolute(remote["directory"])
            require(hex_id(remote["ref"]) and hex_id(remote["session_sha256"], 64)
                    and hex_id(remote["plan_sha256"], 64)
                    and all(remote[k] is True for k in
                            ("own_host", "isolated", "cuda_verified", "versions_verified")))
        result[key] = dict(row, profile=p)
    return result


def profiles(catalog) -> list[dict]:
    try:
        return [dict(id=k, name=v["profile"]["name"]) for k, v in _settings(catalog).items()]
    except Exception:
        return []


def _source(db, item, ref):
    row, = check_inputs(db, [Item(**item)])
    require(row["orientation"] in range(1, 9))
    path = index.safe(row["folder"], row["path"])
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode))
    w, h = row["width"], row["height"]
    if row["orientation"] >= 5:
        w, h = h, w
    entry = Original(ref, row["digest"], info.st_size, path.suffix[1:].lower(), w, h)
    return entry, path


def _check_cancel(cancelled):
    if cancelled():
        raise CancelledError("Задание отменено")


def _inputs(catalog, items, cancelled):
    require(type(items) is list and 1 <= len(items) <= 10000)
    seen = set()
    sources = []
    for item in items:
        _check_cancel(cancelled)
        require(set(item) == {"id", "stamp"} and type(item["id"]) is int and item["id"] > 0
                and type(item["stamp"]) is int and item["stamp"] >= 0 and item["id"] not in seen)
        seen.add(item["id"])
        with catalog.open() as db:
            entry, path = _source(db, item, secrets.token_hex(16))
        require(index.digest(path) == entry.image_sha256)
        sources.append((entry, path))
    return sources


class _LocalLease:
    def __init__(self, session):
        self.session = session
        self.refusal = None

    def active(self, session):
        self.refusal = None
        try:
            return (session == self.session and time.time() < session.deadline
                    and LowRamMonitor().preflight()["ok"] is True)
        except LowRamRefusal as error:
            if error.reason == REASON_RESERVE:
                self.refusal = error
            raise


class _InputReserve(Exception):
    """Only raised by a trusted verification callback, never by the wire."""


def _checked_input(check, *args, **kwargs):
    try:
        return check(*args, **kwargs)
    except LowRamRefusal as error:
        if error.reason == REASON_RESERVE:
            raise _InputReserve from None
        raise


class _InputGuard:
    """Use the same typed lease check for streaming and SSH before-write."""

    def __init__(self, lease):
        self.lease = lease

    def active(self, session):
        return _checked_input(self.lease.active, session, tag_input=True)


def _stage_input(client, ref, plan, entry, source):
    from .pod_loopback import LoopbackTransport

    lease, guard = client.lease, client.transport
    wire = guard.transport
    if isinstance(wire, LoopbackTransport):
        def verify(*args, **kwargs):
            return _checked_input(wire.verify, *args, **kwargs)

        guard.transport = replace(wire, verify=verify)
    elif isinstance(lease, GuardLease):
        require(wire.lease is lease)
        checked = _InputGuard(lease)
        guard.transport = replace(wire, lease=checked)
        client.lease = checked
    try:
        upload(client, ref, plan, entry, source)
    except Denied as error:
        cause = error.__context__
        if (isinstance(cause, _InputReserve) or
                (isinstance(lease, _LocalLease) and lease.refusal is not None
                 and cause is lease.refusal)):
            raise _ResourceStop("input", "low_ram") from None
        raise
    finally:
        guard.transport = wire
        client.lease = lease


def _file_id(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_ino
            and path.resolve(strict=True) == path)
    return [info.st_dev, info.st_ino]


def _authority(catalog):
    optimizer = catalog.data / "optimizer-access.json"
    if optimizer.exists() or optimizer.is_symlink():
        _file_id(optimizer)
        key = json.loads(optimizer.read_bytes(), object_pairs_hook=unique)["operator_token_sha256"]
        kind = "optimizer"
    else:
        path = catalog.data / "tag-operator.sha256"
        _file_id(path)
        key = path.read_text("ascii").strip()
        kind = "standalone"
    require(hex_id(key, 64))
    return kind, key


def _permission(db, catalog, job, state):
    queued = db.execute("""SELECT j.id,j.request,j.state,b.fingerprint FROM tag_jobs j
        LEFT JOIN tag_job_bindings b ON b.id=j.id ORDER BY j.rowid DESC LIMIT 1""").fetchone()
    require(queued and queued["id"] == job["id"] and queued["state"] == state
            and canonical(json.loads(queued["request"], object_pairs_hook=unique)) == canonical(job))
    rows = check_inputs(db, [Item(**item) for item in job["items"]])
    authority = _authority(catalog)
    require(binding(authority, rows) == queued["fingerprint"])
    return rows, authority


class _DispatchTransport:
    """Keep only the actual PUT or POST under the same lock as its authorization."""

    def __init__(self, transport, catalog, attempt, sources, work, cancelled):
        self.transport, self.catalog, self.attempt = transport, catalog, attempt
        self.sources, self.work, self.cancelled = sources, work, cancelled
        self.submitted = False
        self.denial = None

    @property
    def node(self):
        return self.transport.node

    @contextmanager
    def permission(self):
        job = self.attempt["job"]
        with self.catalog.open(write=True) as db:
            rows, authority = _permission(db, self.catalog, job, "running")
            settings = self.catalog.data / "tag-execution.json"
            before = settings.lstat()
            require(_file_id(self.catalog.file) == self.attempt["catalog"]
                    and digest(_settings(self.catalog)[job["profile"]]) == self.attempt["settings"]
                    and binding(authority, rows) == self.attempt["fingerprint"])
            for row, (entry, path) in zip(rows, self.sources, strict=True):
                require(row["digest"] == entry.image_sha256 and Path(row["folder"]) / row["path"] == path)

            def live():
                _check_cancel(self.cancelled)
                now = settings.lstat()
                require(os.path.samestat(before, now) and before.st_mtime_ns == now.st_mtime_ns
                        and before.st_ctime_ns == now.st_ctime_ns and before.st_size == now.st_size
                        and _authority(self.catalog) == authority)

            live()
            yield live

    def put(self, ref, plan, size, blocks, deadline):
        with self.permission() as live:
            def guarded():
                for block in blocks:
                    live()
                    yield block

            return self.transport.put(ref, plan, size, guarded(), deadline)

    def request(self, method, path, body=b"", key=""):
        if (method, path) != ("POST", "/v1/jobs"):
            return self.transport.request(method, path, body, key)
        require(not self.submitted)
        self.submitted = True
        armed = handed_off = False
        witness = dict(attempt=digest(self.attempt), key=digest(key))
        try:
            with self.permission() as live:
                _save(self.work / "sending.json", witness)
                armed = True
                live()
                handed_off = True
                return self.transport.request(method, path, body, key)
        except (Denied, ValueError, OSError, CancelledError) as error:
            if handed_off:
                raise
            # PodClient has already committed sent=1. Preserve that reservation;
            # only this one-shot guard can attest it never invoked the transport.
            proof = dict(**witness, phase="prewrite_denied", armed=armed,
                         sha=hashlib.sha256(body).hexdigest(),
                         outcome="cancelled" if isinstance(error, CancelledError) else "failed")
            _save(self.work / "dispatch.json", proof)
            self.denial = proof
            raise _PreWriteDenied from None


def _ledger_path(work, remote):
    directory = work if remote is None else Path(remote["directory"])
    return index.safe(directory, "pod-jobs.sqlite")


def _snapshot(path, attempt, *, accepted=None):
    """Only the exact one-shot client ledger. Never discover/open a worker DB."""
    require(_file_id(path) == attempt["file"])
    session = Session(**attempt["session"])
    uri = path.as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=0)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        require(_file_id(path) == attempt["file"])
        reservation = _reservation(db, session)
        require(db.execute("SELECT pin FROM reservation").fetchone()[0] == reservation
                and attempt.get("reservation", reservation) == reservation)
        row, = db.execute("SELECT * FROM jobs")
        body = canonical(dict(**session.identity(), role="tag", plan_sha256=attempt["plan"]))
        require(session.role == "tag" and row["ref"] == attempt["ref"]
                and row["pin"] == canonical(asdict(session)) and row["owner"] == row["run"] == ""
                and row["digest"] == attempt["plan"] and hex_id(row["request_key"])
                and row["body"] == body and row["sha"] == hashlib.sha256(body).hexdigest()
                and row["sent"] in (0, 1) and row["blocked"] in (0, 1))
        require(type(row["completed"]) is int and type(row["total"]) is int
                and 0 <= row["completed"] <= row["total"] <= len(attempt["entries"]))
        if not row["sent"] or row["remote"] is None:
            require(row["remote"] is None and row["state"] == "unknown"
                    and row["completed"] == row["total"] == 0 and row["result"] is None)
        else:
            require(hex_id(row["remote"]) and row["total"] == len(attempt["entries"])
                    and (row["state"] == "completed" or row["result"] is None))
        if accepted is not None:
            root, spec, expected = accepted
            require(dict(row) == expected)
            return _accepted(db, row, session, root, spec)
        return dict(row), reservation


def _bind(catalog, job, work, row, client, ref, spec, fingerprint):
    remote = row["remote"] if job["mode"] == "remote" else None
    path = _ledger_path(work, remote)
    require(client.uri == path.as_uri() + "?mode=rw")
    attempt = dict(job=job, catalog=_file_id(catalog.file), settings=digest(row),
                   file=_file_id(path), session=asdict(client.session), ref=ref,
                   plan=spec.plan.sha256, entries=[asdict(e) for e in spec.entries],
                   versions=spec.plan.versions_sha256, fingerprint=fingerprint)
    initial, reservation = _snapshot(path, attempt)
    require(not initial["sent"] and not initial["blocked"])
    attempt["reservation"] = reservation
    _save(work / "attempt.json", attempt)
    _checkpoint(work, attempt, initial)
    (work / "preparing.json").rename(work / "bound.json")
    _sync(work)
    return path, attempt


def _dispatch(attempt, saved):
    fields = ("sent", "remote", "state", "completed", "blocked")
    return dict(attempt=digest(attempt), **{k: saved[k] for k in fields})


def _checkpoint(work, attempt, saved):
    _save(work / "dispatch.json", _dispatch(attempt, saved))


def _intent(work, stage, code, ledger=None):
    """Seal the resource decision before cleanup. It is not proof of shutdown."""
    try:
        # A torn witness, including failure of the first JSON write, must not
        # allow recovery to fall back to the ordinary failed checkpoint.
        incomplete = work / "pause-incomplete"
        incomplete.touch(exist_ok=False)
        _sync(work)
        early = stage in ("preflight", "bootstrap")
        checkpoint = work / ("preparing.json" if early else "dispatch.json")
        record = _load(checkpoint)
        if stage == "preflight":
            evidence = record
        elif stage == "bootstrap":
            evidence = _load(work / "placement.json")
        else:
            attempt = _load(work / "attempt.json")
            saved, _ = _snapshot(ledger, attempt)
            require(record == _dispatch(attempt, saved))
            evidence = dict(plan=saved["digest"], key=digest(saved["request_key"]), total=saved["total"])
        proof = dict(stage=stage, code=code, checkpoint=digest(record), evidence=digest(evidence))
        require("pause" not in record and not (work / "pause.json").exists())
        _save(work / "pause.json", proof)
        _save(checkpoint, dict(record, pause=digest(proof)))
        incomplete.unlink()
        _sync(work)
    except Exception:
        raise OutcomeUnknown("Не удалось закрепить причину паузы") from None


@contextmanager
def _record_stop(work, ledger):
    try:
        yield
    except _ResourceStop as stop:
        _intent(work, stop.stage, stop.code, ledger)
        raise
    except Exception as error:
        # A failed ledger row alone cannot distinguish rejection from a
        # resource stop whose very first filesystem operation failed.
        if not isinstance(error, (OutcomeUnknown, CancelledError)) and (work / "dispatch.json").exists():
            _record_failure(work)
        raise


def _record_failure(work):
    try:
        dispatch = _load(work / "dispatch.json")
        _save(work / "failed.json", dict(dispatch=digest(dispatch)))
    except Exception:
        raise OutcomeUnknown("Не удалось подтвердить отказ задания") from None


def _verified_denial(work, attempt, saved, proof):
    witness = dict(attempt=digest(attempt), key=digest(saved["request_key"]))
    require(saved["sent"] == 1 and not saved["blocked"] and saved["remote"] is None
            and saved["state"] == "unknown" and not (work / "accepted").exists()
            and type(proof["armed"]) is bool and proof["outcome"] in ("failed", "cancelled")
            and proof == dict(**witness, phase="prewrite_denied", armed=proof["armed"],
                              sha=saved["sha"], outcome=proof["outcome"]))
    sending = work / "sending.json"
    if proof["armed"]:
        require(_load(sending) == witness)
    else:
        require(not sending.is_symlink() and not sending.exists())
    return proof["outcome"]


def _spec(session_id, generation, entries, profile, versions):
    plan = Plan(PROTOCOL, session_id, generation, "tag", "ordinary", None,
                tuple(e.commitment for e in entries), schedule(entries), digest((profile,)),
                LIMITS, versions, profile["tagger"]["labels_sha256"])
    return Inference(plan, entries, (profile,))


@contextmanager
def _local(row, device, entries, work):
    from .pod_local import LocalResourceRefused, LocalServer, LocalServerExit

    local = row["local"]
    pins = local["devices"][device]
    profile = row["profile"]
    sid, generation = secrets.token_hex(16), secrets.randbelow(2**63 - 1) + 1
    spec = _spec(sid, generation, entries, profile, pins["versions_sha256"])
    plan = spec.plan
    server = LocalServer(Path(local["python"]))
    try:
        info = server.start(dict(session_id=sid, generation=generation, device=device,
                                 directory=str(work / "server"), wd_models=local["wd_models"],
                                 yolo_models=local["yolo_models"], workspace=pins["workspace"],
                                 entries=[asdict(e) for e in entries], profile=profile))
    except Exception as error:
        # start already consumed its single cleanup allowance.
        if server.tree_empty is not True:
            raise OutcomeUnknown("Выход локального сервера не подтверждён") from error
        # start has not returned a transport; neither provision nor upload has run.
        try:
            preparing = _load(work / "preparing.json")
            require(_load(work / "placement.json")["preparing"] == digest(preparing))
            code = None
            if isinstance(error, LocalResourceRefused):
                code = error.code
            elif isinstance(error, LowRamRefusal) and error.reason == REASON_RESERVE:
                code = "low_ram"
            if code is not None:
                _intent(work, "bootstrap", code)
            _save(work / "closed.json", dict(preparing=digest(preparing)))
        except Exception:
            raise OutcomeUnknown("Не удалось подтвердить завершение запуска") from None
        if code is not None:
            raise _ResourceStop("bootstrap", code) from None
        raise
    try:
        require(info["session_id"] == sid and type(info["generation"]) is int
                and info["generation"] == generation and info["device"] == device
                and info["versions_sha256"] == plan.versions_sha256 and info["plan_sha256"] == plan.sha256)
        session = Session(PROTOCOL, server.transport.node, sid, generation, info["journal_id"],
                          "tag", 2, 1, int(time.time()) + 86400)
        ledger = work / "pod-jobs.sqlite"
        ref, = provision(ledger, session, [Reservation(plan.sha256, 1)])
        yield PodClient(ledger, session, _LocalLease(session), server.transport,
                        tag_spec=(plan, entries)), ref, spec
    finally:
        failure = None
        try:
            try:
                server.close()
            except LocalServerExit as error:
                failure = error
                if (work / "pause.json").exists():
                    raise
            # closed.json attests to an empty tree, not success of the job.
            bound = (work / "attempt.json").exists()
            if bound:
                _save(work / "closed.json", dict(attempt=digest(_load(work / "attempt.json"))))
            elif (work / "preparing.json").exists():
                _save(work / "closed.json", dict(preparing=digest(_load(work / "preparing.json"))))
        except Exception:
            raise OutcomeUnknown("Выход локального сервера не подтверждён") from None
        if failure is not None:
            if bound:
                raise OutcomeUnknown("Аварийный выход локального сервера; требуется сверка") from failure
            raise failure


def _remote_directory(remote):
    directory = Path(remote["directory"])
    require(directory.resolve(strict=True) == directory and directory.is_dir())
    # Reject another role before configured_client could open its approval material.
    with index.safe(directory, "pod-v1.json").open("rb") as stream:
        raw = stream.read(8 * MIB + 1)
    require(len(raw) <= 8 * MIB)
    settings = json.loads(raw, object_pairs_hook=unique)
    require(set(settings) == {"session", "ssh", "tag_spec"}
            and settings["session"]["role"] == "tag"
            and digest(settings["session"]) == remote["session_sha256"]
            and set(settings["tag_spec"]) == {"plan", "entries"}
            and digest(settings["tag_spec"]["plan"]) == remote["plan_sha256"])
    return directory


@contextmanager
def _remote(row, device, entries, work):
    remote = row["remote"]
    require(device == "cuda" and remote is not None)
    directory = _remote_directory(remote)
    client = configured_client(directory)
    session = client.session
    require(session.role == "tag" and digest(asdict(session)) == remote["session_sha256"]
            and isinstance(client.transport, SSHTransport) and client.transport.node == session.node
            and client.lease.active(session) and client.tag_spec is not None)
    plan, approved = client.tag_spec
    ref = remote["ref"]
    require(plan.role == "tag" and (plan.session_id, plan.generation) ==
            (session.session_id, session.generation) and plan.sha256 == remote["plan_sha256"]
            and plan.vocabulary_sha256 == row["profile"]["tagger"]["labels_sha256"])
    spec = Inference(plan, approved, (row["profile"],))
    for e, pinned in zip(entries, approved, strict=True):
        require(dict(asdict(e), ref=pinned.ref) == asdict(pinned))
    _file_id(_ledger_path(work, remote))
    client.check_owner(ref, "", "", plan.sha256)
    with closing(sqlite3.connect(client.uri, uri=True)) as db:
        require(db.execute("SELECT ref,sent,blocked FROM jobs").fetchall() == [(ref, 0, 0)]
                and not db.execute("SELECT 1 FROM uploaded").fetchone())
    # Dedicated one-shot operator directory. Never attach a second queue job.
    with (directory / "tag-execution.claim").open("x", encoding="ascii") as claim:
        claim.write(work.name)
    try:
        yield client, ref, spec
    except OutcomeUnknown:
        # Preserve the original operator path for reconciliation of the same key.
        raise
    except Exception:
        _revoke(client)
        raise
    else:
        _revoke(client)


def _revoke(client):
    try:
        client.lease.revoke(client.session)
    except Exception:
        raise OutcomeUnknown("Отзыв удалённого доступа не подтверждён") from None


def _captions(root, receipt, spec, items):
    """Read only one V2 section at a time; bind this pass to the accepted bytes."""
    plan = spec.plan
    link = receipt["link"]
    require(receipt["status"] == "imported" and receipt["plan"] == link["archive"] == plan.sha256
            and link["schema"] == V2)
    monitor = LowRamMonitor()

    def admit(size):
        require(monitor.preflight()["available_bytes"] >= RESERVE + size)

    captions = []
    path = index.safe(root, plan.sha256 + "/archive.jsonl")
    with path.open("rb") as stream:
        reader = Reader(stream, admit)
        require(digest(reader.section("header")) == digest(dict(schema=V2, **asdict(spec))))
        for i, (entry, item) in enumerate(zip(spec.entries, items, strict=True)):
            row = reader.frame(i, 0)
            require(row["identity"]["ref"] == entry.ref and type(row["caption"]) is str)
            captions.append(dict(id=item["id"], caption=row["caption"]))
            for _ in locations(row):
                reader.section("scores")
                reader.section("local")
            for _ in reader.decisions():
                pass
            del row
        require(reader.section("end")["end"] == plan.sha256 and stream.tell() == link["size"]
                and not stream.read(1) and reader.file_hash.hexdigest() == link["sha256"])
    return captions


def _exchange(client, ref, action, path, attempt):
    """One bounded live recovery, before surrendering this generation."""
    view = client.call(ref, action)
    if view["link"] != "offline":
        return view
    row, _ = _snapshot(path, attempt)
    if not row["sent"] or row["blocked"]:
        return view
    if row["remote"] is not None:
        # A lost cancel reply does not authorize another cancel.
        return client.call(ref, "result" if action == "result" else "status")
    # Neither a conflict nor an input probe identifies the accepted job.
    # Without its ID the protocol has no read-only recovery operation.
    return view


def _failed(client, view, saved, path, attempt):
    """A diagnostic can explain a confirmed failure, never establish its outcome."""
    session = client.session
    remote = saved["remote"]
    if not (saved["sent"] == 1 and not saved["blocked"] and hex_id(remote)
            and saved["state"] == "failed" and saved["ref"] == view["ref"]
            and saved["completed"] == view["completed"] and saved["total"] == view["total"]
            and asdict(session) == attempt["session"]):
        raise OutcomeUnknown("Журнал не подтверждает ошибку задания")

    def active():
        return (time.time() < session.deadline and client.lease.active(session) is True
                and client.transport.node == session.node)

    code = None
    try:
        if active():
            reply = client.transport.request("GET", f"/v1/jobs/{remote}/diagnostic")
            if (type(reply) is dict and set(reply) == {"job_id", "plan_sha256", "code"}
                    and reply["job_id"] == remote and reply["plan_sha256"] == saved["digest"]
                    and type(reply["code"]) is str and reply["code"] in ("memory", "low_ram")
                    and active()):
                code = reply["code"]
    except Exception:
        # Optional diagnostic unavailable. Never retry or propagate server text.
        pass
    try:
        current, _ = _snapshot(path, attempt)
        require(current == saved)
    except Exception:
        raise OutcomeUnknown("Не удалось подтвердить журнал задания") from None
    if code is not None:
        raise _ResourceStop("diagnostic", code)
    raise TagRejected("Сервер подтвердил ошибку задания")


def _run(client, ref, count, progress, cancelled, path, attempt):
    acknowledged = False
    try:
        view = _exchange(client, ref, "submit", path, attempt)
        requested = False
        last = -1
        while True:
            require(view["link"] in ("online", "cached"))
            state = view["state"]
            if state in ("completed", "failed", "cancelled"):
                break
            require(state in ("queued", "running", "cancel_requested")
                    and view["total"] in (0, count))
            acknowledged = True
            if view["completed"] > last:
                last = view["completed"]
                progress(last)
            if not requested and cancelled() and state != "cancel_requested":
                requested = True
                view = _exchange(client, ref, "cancel", path, attempt)
            else:
                time.sleep(0.5)
                view = _exchange(client, ref, "status", path, attempt)
    except _PreWriteDenied:
        # The enclosing dispatch checkpoint verifies the durable proof before
        # releasing the placement fence. No proof means an ambiguous outcome.
        proof = client.transport.denial
        if acknowledged or proof is None:
            raise OutcomeUnknown("Отказ до отправки не подтверждён") from None
        if proof["outcome"] == "cancelled":
            raise CancelledError from None
        raise TagRejected("Доступ отозван до постановки") from None
    except Exception as error:
        try:
            saved, _ = _snapshot(path, attempt)
        except Exception:
            raise OutcomeUnknown("Не удалось подтвердить журнал постановки") from None
        if not acknowledged and not saved["sent"]:
            if (isinstance(client.lease, _LocalLease) and isinstance(error, LowRamRefusal)
                    and client.lease.refusal is error):
                raise _ResourceStop("input", "low_ram") from None
            raise ValueError("Постановка не состоялась") from None
        raise OutcomeUnknown("Нет подтверждённого итога WDV3 Server") from None
    if state == "cancelled":
        raise CancelledError("Сервер подтвердил отмену")
    if state == "failed":
        return view
    require(state == "completed" and view["completed"] == view["total"] == count)
    if last < count:
        progress(count)
    result = _exchange(client, ref, "result", path, attempt)
    if result["link"] not in ("online", "cached"):
        raise OutcomeUnknown("Результат не подтверждён")
    require(result["result"]["schema"] == V2)


def _execute(catalog, job, progress, cancelled, work):
    require(job["mode"] in ("local", "remote") and job["device"] in ("cpu", "cuda"))
    row = _settings(catalog)[job["profile"]]
    require(row[job["mode"]] is not None)
    with catalog.open() as db:
        db.execute("BEGIN")
        rows, authority = _permission(db, catalog, job, "running")
        fingerprint = binding(authority, rows)
    try:
        require(LowRamMonitor().preflight()["ok"] is True)
    except LowRamRefusal as error:
        if error.reason == REASON_RESERVE:
            _intent(work, "preflight", "low_ram")
            raise _ResourceStop("preflight", "low_ram") from None
        raise
    preparing = work / "preparing.json"
    _save(preparing, dict(_load(preparing), preflight="passed"))
    vocabulary = Path(row["vocabulary"])
    dictionary(vocabulary, row["profile"]["tagger"]["labels_sha256"])
    sources = _inputs(catalog, job["items"], cancelled)
    entries = tuple(e for e, _ in sources)
    placement = _local if job["mode"] == "local" else _remote
    _check_cancel(cancelled)
    _save(work / "placement.json", dict(settings=digest(row), preparing=digest(_load(work / "preparing.json"))))
    remote = row["remote"] if job["mode"] == "remote" else None
    with placement(row, job["device"], entries, work) as (client, ref, spec), \
            _record_stop(work, _ledger_path(work, remote)):
        path, attempt = _bind(catalog, job, work, row, client, ref, spec, fingerprint)
        original = client.transport
        guard = _DispatchTransport(original, catalog, attempt, sources, work, cancelled)
        client.transport = guard
        for item, source, entry in zip(job["items"], sources, spec.entries, strict=True):
            _check_cancel(cancelled)
            with catalog.open() as db:
                require(_source(db, item, source[0].ref) == source)
            _stage_input(client, ref, spec.plan, entry, source[1])
        _check_cancel(cancelled)
        # A seal may have appeared while later inputs were being staged.
        with catalog.open() as db:
            db.execute("BEGIN")
            current, _ = _permission(db, catalog, job, "running")
            require(all(r["digest"] == e.image_sha256 for r, e in zip(current, entries, strict=True)))
        # A crash inside submit must not leave the pre-dispatch proof in force.
        _save(work / "dispatch.json", dict(attempt=digest(attempt), phase="submitting"))
        uncertain = False
        try:
            failed = _run(client, ref, len(entries), progress, cancelled, path, attempt)
        except OutcomeUnknown:
            uncertain = True
            raise
        finally:
            client.transport = original
            # A rolled-back ledger must not turn a lost ACK into proof of non-dispatch.
            try:
                saved, _ = _snapshot(path, attempt)
                if guard.denial is None:
                    # Preserve the submitting boundary only for a confirmed
                    # unsent request. Never attest to an ambiguous POST.
                    if uncertain and not saved["sent"] and not saved["blocked"] and not guard.submitted:
                        _record_failure(work)
                    else:
                        _checkpoint(work, attempt, saved)
                else:
                    proof = _load(work / "dispatch.json")
                    require(proof == guard.denial)
                    _verified_denial(work, attempt, saved, proof)
            except Exception:
                raise OutcomeUnknown("Не удалось закрепить исход постановки") from None
        if failed is not None:
            _failed(client, failed, saved, path, attempt)
        root = work / "accepted"
        root.mkdir(mode=0o700)
        receipt = import_archive(client, ref, spec, root=root, vocabulary=vocabulary,
                                 maximum=MAXIMUM, traffic_limit=TRAFFIC_LIMIT, schema=V2)
        captions = _captions(root, receipt, spec, job["items"])
        for item, source in zip(job["items"], sources, strict=True):
            with catalog.open() as db:
                require(_source(db, item, source[0].ref) == source)
            require(index.digest(source[1]) == source[0].image_sha256)
        return captions


def execute(catalog, job: dict, progress: Callable[[int], None],
            cancelled: Callable[[], bool]) -> list[dict]:
    """One attempt. A crash or uncertain submission leaves a durable placement fence."""
    try:
        root = catalog.data / "tag-execution"
        private_directory(root)
        with locked(root / ".lock"):
            marker = root / "pending"
            if marker.exists() or marker.is_symlink():
                raise OutcomeUnknown("Требуется сверка предыдущего задания")
            work = root / digest(job["id"])
            work.mkdir(mode=0o700)
            _save(work / "preparing.json", dict(job=digest(job), catalog=_file_id(catalog.file)))
            _sync(root)
            with marker.open("x", encoding="ascii") as output:
                output.write(work.name)
                output.flush()
                os.fsync(output.fileno())
            _sync(root)
            try:
                result = _execute(catalog, job, progress, cancelled, work)
            except OutcomeUnknown:
                raise
            except _ResourceStop as stop:
                try:
                    pause = _recover(catalog, job, work)
                    require(isinstance(pause, TagPaused) and pause.code == stop.code)
                    marker.unlink()
                    _sync(root)
                except Exception:
                    raise OutcomeUnknown("Не удалось подтвердить паузу задания") from None
                raise pause from None
            except Exception:
                marker.unlink()
                raise
            marker.unlink()
            return result
    except (OutcomeUnknown, CancelledError, TagPaused):
        raise
    except Exception:
        raise TagRejected("Тегирование остановлено: проверьте настройки, входы и журнал") from None


def _accepted(db, row, session, root, spec):
    """Offline half of import_archive: no repair, publication or network fallback."""
    link = link_for(row, spec, MAXIMUM)
    require(link["schema"] == V2)
    pin = digest(dict(ref=row["ref"], session=asdict(session), job=row["remote"],
                      key=row["request_key"], plan=spec.plan.sha256, link=link, owner="", run="",
                      root=str(root), cost=row["cost"], maximum=MAXIMUM, traffic_limit=TRAFFIC_LIMIT))
    transfer, = db.execute("SELECT ref,pin,state FROM archive_transfer")
    require(transfer["ref"] == row["ref"] and transfer["pin"] == pin)
    state = json.loads(transfer["state"], object_pairs_hook=unique)
    require(hex_id(state["receipt"], 64) and 0 < state["traffic"] <= TRAFFIC_LIMIT)
    final = index.safe(root, spec.plan.sha256)
    partial = root / ("." + spec.plan.sha256 + ".partial")
    require(not partial.exists() and not partial.is_symlink())
    monitor = LowRamMonitor()

    def check():
        require(monitor.preflight()["available_bytes"] >= RESERVE + MIB)

    receipt = _published(final, pin, state, link, check)
    require(receipt["job"] == row["remote"] and receipt["journal"] == session.journal_id
            and receipt["reserved_cost"] == row["cost"] and receipt["traffic"] == state["traffic"]
            and receipt["schema"] == "pod-import-v1")
    return receipt


def _pause(work, checkpoint, record, stage, evidence):
    """Bind the reason to a verified checkpoint; neither file suffices alone."""
    path = work / "pause.json"
    _file_id(path)
    code = _load(path)["code"]
    allowed = {"preflight": ("low_ram",), "input": ("low_ram",),
               "bootstrap": ("memory", "low_ram", "cuda_unavailable"),
               "diagnostic": ("memory", "low_ram")}
    require(type(code) is str and code in allowed[stage])
    proof = dict(stage=stage, code=code, checkpoint=digest(record), evidence=digest(evidence))
    sealed = dict(record, pause=digest(proof))
    require(_load(path) == proof and _load(checkpoint) == sealed)
    return TagPaused(code)


def _before_attempt(catalog, job, work):
    """Absence of a ledger alone proves nothing. This witness is consumed before PUT."""
    checkpoint = work / "preparing.json"
    proof = _load(checkpoint)
    paused = "pause" in proof
    proof.pop("pause", None)
    initial = dict(job=digest(job), catalog=_file_id(catalog.file))
    names = {path.name for path in work.iterdir()}
    if paused:
        names.discard("pause.json")
    if paused and names == {"preparing.json"}:
        require(proof == initial)
        return _pause(work, checkpoint, proof, "preflight", proof)
    require(proof == dict(initial, preflight="passed"))
    if names == {"preparing.json"}:
        return "failed"
    placement = _load(work / "placement.json")
    require(placement["preparing"] == digest(proof))
    if job["mode"] == "remote":
        require(not paused and names == {"preparing.json", "placement.json"})
        row = _settings(catalog)[job["profile"]]
        require(digest(row) == placement["settings"])
        remote = row["remote"]
        directory = _remote_directory(remote)
        claim = index.safe(directory, "tag-execution.claim")
        # No client database was pinned yet. Never open it to infer absence.
        if claim.exists():
            _file_id(claim)
            require(claim.stat().st_size == 64 and claim.read_text("ascii") == work.name)
            session = Session(**_load(directory / "pod-v1.json")["session"])
            require(digest(asdict(session)) == remote["session_sha256"] and session.role == "tag")
            lease = GuardLease(directory / "pod-lease.json")
            lease.revoke(session)
            require(lease.revoked(session))
        return "failed"
    require(job["mode"] == "local" and names <= {
        "preparing.json", "placement.json", "closed.json", "server", "pod-jobs.sqlite"})
    require(_load(work / "closed.json") == dict(preparing=digest(proof)))
    if paused:
        require(placement["settings"] == digest(_settings(catalog)[job["profile"]])
                and "pod-jobs.sqlite" not in names)
        return _pause(work, checkpoint, proof, "bootstrap", placement)
    return "failed"


def _recover(catalog, job, work):
    incomplete = work / "pause-incomplete"
    require(not incomplete.exists() and not incomplete.is_symlink())
    if not (work / "attempt.json").exists():
        return _before_attempt(catalog, job, work)
    attempt = _load(work / "attempt.json")
    require(canonical(attempt["job"]) == canonical(job) and attempt["catalog"] == _file_id(catalog.file)
            and hex_id(attempt["ref"]) and hex_id(attempt["reservation"], 64))
    row = _settings(catalog)[job["profile"]]
    require(digest(row) == attempt["settings"])
    session = Session(**attempt["session"])
    entries = tuple(Original(**e) for e in attempt["entries"])
    require(session.role == "tag" and len(entries) == len(job["items"])
            and all(e.cdn_md5 is None for e in entries))
    spec = _spec(session.session_id, session.generation, entries, row["profile"], attempt["versions"])
    require(spec.plan.sha256 == attempt["plan"])
    dispatch = _load(work / "dispatch.json")
    require(dispatch["attempt"] == digest(attempt))
    paused = "pause" in dispatch
    dispatch.pop("pause", None)
    if not paused:
        require(not (work / "pause.json").exists() and not (work / "pause.json").is_symlink())
    remote = None
    if job["mode"] == "local":
        require(row["local"]["devices"][job["device"]]["versions_sha256"] == attempt["versions"]
                and _load(work / "closed.json") == dict(attempt=digest(attempt)))
    else:
        remote = row["remote"]
        require(job["mode"] == "remote" and job["device"] == "cuda"
                and remote["session_sha256"] == digest(asdict(session))
                and remote["ref"] == attempt["ref"] and remote["plan_sha256"] == attempt["plan"])
        claim = index.safe(_remote_directory(remote), "tag-execution.claim")
        _file_id(claim)
        require(claim.stat().st_size == 64 and claim.read_text("ascii") == work.name)

    path = _ledger_path(work, remote)
    saved, _ = _snapshot(path, attempt)
    require(not saved["blocked"])
    denial = None
    if dispatch.get("phase") == "prewrite_denied":
        denial = _verified_denial(work, attempt, saved, dispatch)
    elif "phase" in dispatch:
        require(dispatch == dict(attempt=digest(attempt), phase="submitting"))
        # The client commits sent=1 before POST. Do not rely on an unsent
        # snapshot if the independent transport witness shows a later write.
        sending = work / "sending.json"
        if saved["sent"]:
            require(_load(sending) == dict(attempt=digest(attempt), key=digest(saved["request_key"])))
        else:
            require(not sending.exists() and not sending.is_symlink() and not (work / "accepted").exists())
    else:
        require(not dispatch["blocked"] and dispatch["sent"] == saved["sent"]
                and dispatch["remote"] in (None, saved["remote"])
                and dispatch["completed"] <= saved["completed"]
                and (dispatch["state"] in ("unknown", "running", "queued", "cancel_requested")
                     or dispatch["state"] == saved["state"]))
    if paused:
        require(not (work / "failed.json").exists() and not (work / "failed.json").is_symlink())
        require(dispatch == _dispatch(attempt, saved)
                and not (work / "accepted").exists() and not (work / "accepted").is_symlink())
        sending = work / "sending.json"
        if saved["sent"]:
            require(saved["state"] == "failed" and hex_id(saved["remote"])
                    and _load(sending) == dict(attempt=digest(attempt), key=digest(saved["request_key"])))
            stage = "diagnostic"
        else:
            require(not sending.exists() and not sending.is_symlink())
            stage = "input"
        if remote is not None:
            require(GuardLease(path.parent / "pod-lease.json").revoked(session))
        return _pause(work, work / "dispatch.json", dispatch, stage,
                      dict(plan=saved["digest"], key=digest(saved["request_key"]), total=saved["total"]))
    if denial is not None:
        outcome = denial
    elif not saved["sent"]:
        outcome = "failed"
    elif saved["state"] in ("failed", "cancelled"):
        outcome = saved["state"]
    else:
        require(saved["state"] == "completed")
        with catalog.open() as db:
            db.execute("BEGIN")
            rows, authority = _permission(db, catalog, job, "unknown")
            require(binding(authority, rows) == attempt["fingerprint"])
        for item, entry in zip(job["items"], entries, strict=True):
            with catalog.open() as db:
                current, source = _source(db, item, entry.ref)
            require(current == entry and index.digest(source) == entry.image_sha256)
        root = index.safe(work, "accepted")
        receipt = _snapshot(path, attempt, accepted=(root, spec, saved))
        outcome = _captions(root, receipt, spec, job["items"])
    if outcome == "failed" and denial is None:
        _file_id(work / "failed.json")
        require(_load(work / "failed.json") == dict(dispatch=digest(dispatch))
                and (not saved["sent"] or dispatch == _dispatch(attempt, saved)))
    if remote is not None:
        lease = GuardLease(path.parent / "pod-lease.json")
        lease.revoke(session)
        require(lease.revoked(session))
    return outcome


def reconcile(catalog, job: dict) -> Literal["failed", "cancelled", "unknown"] | list[dict]:
    """Resolve offline; raise TagPaused only after verification and fence cleanup."""
    try:
        root = index.safe(catalog.data, "tag-execution")
        with locked(index.safe(root, ".lock")):
            work = index.safe(root, digest(job["id"]))
            marker = index.safe(root, "pending")
            pending = marker.exists()
            if pending:
                _file_id(marker)
                require(marker.stat().st_size == 64 and marker.read_text("ascii") == work.name)
            with catalog.open() as db:
                active = db.execute("SELECT id,request,state FROM tag_jobs ORDER BY rowid DESC LIMIT 1").fetchone()
                require(active and active["id"] == job["id"] and active["state"] == "unknown"
                        and canonical(json.loads(active["request"], object_pairs_hook=unique)) == canonical(job))
            outcome = _recover(catalog, job, work)
            if pending:
                marker.unlink()
                _sync(root)
    except Exception:
        return "unknown"
    if isinstance(outcome, TagPaused):
        raise outcome
    return outcome

"""Offline, single-writer staging for already validated tenant_series plans.

Prepare in a new directory under an operator-controlled parent BEFORE approval.
Pin the ordered journal IDs and manifest SHA in approval. Verify against that
independent SHA before delivery. Keep the manifest outside the SQLite tree.
An interrupted preparation leaves the directory reserved for reconciliation.
"""
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat

from wdv3_server import journal, runtime, standalone
from wdv3_server.contract import Plan, authorize, digest, is_hex, require
from wdv3_server.manifest import LIMITS


@dataclass(frozen=True)
class Prepared:
    journal_ids: tuple[str, ...]
    manifest: bytes

    @property
    def manifest_sha256(self):
        return hashlib.sha256(self.manifest).hexdigest()


def _slots(plans):
    require(type(plans) in (tuple, list) and 1 <= len(plans) <= 256)
    sessions, inputs = set(), set()
    slots = []
    for plan in plans:
        require(type(plan) is Plan and plan.role == "tag" and plan.partition == "ordinary"
                and plan.limits_sha256 == LIMITS and plan.session_id not in sessions
                and inputs.isdisjoint(plan.inputs))
        first = plans[0]
        require(plan.profiles_sha256 == first.profiles_sha256
                and plan.versions_sha256 == first.versions_sha256
                and plan.vocabulary_sha256 == first.vocabulary_sha256)
        sessions.add(plan.session_id)
        inputs.update(plan.inputs)
        grants = dict(protocol=plan.protocol, session_id=plan.session_id,
                      generation=plan.generation, role=plan.role, plans=[plan.sha256])
        authorize((plan,), grants)
        slots.append((plan, grants))
    return slots


def _private(path, mode):
    if os.name == "posix":
        info = path.lstat()
        require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == mode)


def _database(path, table, grants):
    pin = standalone._source(path.parent, path)
    _private(path, 0o600)
    require(0 < pin[2] <= 1024 * 1024)
    with path.open("rb") as stream:
        standalone._check_open_file(path.parent, path, stream, pin)
        data = stream.read(pin[2] + 1)
        require(len(data) == pin[2])
        # Inspect exactly the bytes being hashed, without recovery or sidecars.
        with closing(sqlite3.connect(":memory:")) as db:
            db.deserialize(data)
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA query_only=ON")
            require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)])
            objects = db.execute("SELECT type,name FROM sqlite_master WHERE sql IS NOT NULL")
            require(set(objects) == {("table", "identity"), ("table", table)})
            rows = db.execute("SELECT * FROM identity LIMIT 2").fetchall()
            require(len(rows) == 1 and len(rows[0]) == 2 and is_hex(rows[0][0])
                    and rows[0][1] == digest(grants))
            require(db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is None)
        standalone._check_open_file(path.parent, path, stream, pin)
    return rows[0][0], dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def _inspect(root, slots):
    standalone._directory(root)
    _private(root, 0o700)
    root_pin = runtime.directory_identity(root)
    names = {plan.sha256 for plan, _ in slots}
    require({p.name for p in root.iterdir()} == names)
    ids, records, files = [], [], {}
    for plan, grants in slots:
        folder = standalone._directory(root / plan.sha256)
        _private(folder, 0o700)
        pin = runtime.same_storage(root, folder)
        path = folder / "jobs.sqlite"
        witness = journal.binding_path(path)
        pair = {path.name, witness.name}
        require({p.name for p in folder.iterdir()} == pair)
        jid, files[path.relative_to(root).as_posix()] = _database(path, "jobs", grants)
        other, files[witness.relative_to(root).as_posix()] = _database(witness, "bindings", grants)
        require(jid == other and jid not in ids)
        require(runtime.same_storage(root, folder) == pin and {p.name for p in folder.iterdir()} == pair)
        ids.append(jid)
        records.append(dict(plan_sha256=plan.sha256, journal_id=jid, grants_sha256=digest(grants)))
    require(runtime.directory_identity(root) == root_pin and {p.name for p in root.iterdir()} == names)
    manifest = dict(schema="pod-tenant-journals-v1", slots=records, files=files)
    return Prepared(tuple(ids), json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("ascii"))


def prepare(directory, plans):
    """Create once; never adopt, delete or reinitialize existing state."""
    slots = _slots(plans)
    root = Path(directory)
    standalone._directory(root.parent)
    require(root.name not in ("", ".."))
    root.mkdir(mode=0o700)
    standalone._directory(root)
    _private(root, 0o700)
    ids = []
    for plan, grants in slots:
        folder = root / plan.sha256
        folder.mkdir(mode=0o700)
        runtime.same_storage(root, folder)
        _private(folder, 0o700)
        require(not any(folder.iterdir()))
        jid = journal.initialize(folder / "jobs.sqlite", (plan,), grants)
        require(is_hex(jid) and jid not in ids)
        ids.append(jid)
    result = _inspect(root, slots)
    require(result.journal_ids == tuple(ids))
    return result


def verify(directory, plans, *, expected_manifest_sha256):
    """Rebuild from the ordered plans and actual files, never supplied filenames."""
    require(is_hex(expected_manifest_sha256, 64))
    result = _inspect(Path(directory), _slots(plans))
    require(result.manifest_sha256 == expected_manifest_sha256)
    return result

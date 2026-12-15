"""Pair-level preflight and recoverable SQLite upgrades under the manager lock."""

import sqlite3
from contextlib import closing
from uuid import uuid4

SCHEMAS = {
    "catalog.sqlite3": (0, {"roots", "images", "versions", "tags", "writes"}),
    "knowledge.sqlite3": (
        1464096307,
        {"metadata", "sources", "vocabulary", "heads", "revisions", "descriptions"},
    ),
}
# Entry i upgrades version i+1 to i+2.
STEPS = {name: () for name in SCHEMAS}


def inspect(path):
    if not path.exists():
        return None
    app, tables = SCHEMAS[path.name]
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        actual = {
            r[0]
            for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if (
            db.execute("PRAGMA application_id").fetchone()[0] != app
            or not tables <= actual
            or not 1 <= version <= 1 + len(STEPS[path.name])
        ):
            raise ValueError(
                f"{path.name}: unsupported database or schema version {version}"
            )
        return version


def verify(db):
    if (
        db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
        or db.execute("PRAGMA foreign_key_check").fetchone()
    ):
        raise ValueError("Database integrity check failed")


def copy_db(source, target):
    with (
        closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src,
        closing(sqlite3.connect(target)) as dst,
    ):
        src.backup(dst)
        verify(dst)


def recover(data, journal):
    backup = data / "backups" / journal.read_text("ascii")
    if backup.parent != data / "backups" or not backup.is_dir():
        raise ValueError("Missing recovery directory")
    for name in SCHEMAS:
        if (backup / name).exists():
            copy_db(backup / name, data / name)
    journal.unlink()


def preflight(data):
    journal = data / ".migration"
    if journal.exists():
        recover(data, journal)
    versions = {name: inspect(data / name) for name in SCHEMAS}
    pending = {name: v for name, v in versions.items() if v and v <= len(STEPS[name])}
    if not pending:
        return
    backup = data / "backups" / uuid4().hex
    backup.mkdir(parents=True)
    for name, v in versions.items():
        if v:
            copy_db(data / name, backup / name)
    tmp = journal.with_suffix(".tmp")
    tmp.write_text(backup.name, "ascii")
    tmp.replace(journal)
    try:
        for name, v in pending.items():
            with closing(sqlite3.connect(data / name)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                for step in STEPS[name][v - 1 :]:
                    step(db)
                    v += 1
                    db.execute(f"PRAGMA user_version={v}")
                verify(db)
    except Exception:
        recover(data, journal)
        raise
    journal.unlink()

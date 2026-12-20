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

PROVENANCE = """
CREATE TABLE methods(id INTEGER PRIMARY KEY, stage TEXT NOT NULL, name TEXT NOT NULL,
 parent INTEGER REFERENCES methods, author TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP,
 body TEXT NOT NULL);
CREATE TABLE assignments(id INTEGER PRIMARY KEY, method INTEGER NOT NULL REFERENCES methods,
 author TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE snapshots(hash TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE runs(id TEXT PRIMARY KEY, snapshot TEXT NOT NULL REFERENCES snapshots,
 created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE observations(id INTEGER PRIMARY KEY, run TEXT NOT NULL REFERENCES runs,
 query TEXT NOT NULL, response TEXT NOT NULL);
CREATE INDEX observations_run ON observations(run);
CREATE TABLE facts(id INTEGER PRIMARY KEY, version INTEGER NOT NULL REFERENCES versions,
 scope TEXT NOT NULL, stage TEXT NOT NULL, run TEXT REFERENCES runs, details TEXT NOT NULL);
CREATE INDEX facts_stage ON facts(stage,version);
CREATE TABLE bindings(version INTEGER REFERENCES versions, scope TEXT NOT NULL,
 stage TEXT NOT NULL, fact INTEGER NOT NULL REFERENCES facts, PRIMARY KEY(version,scope,stage));
CREATE TABLE inputs(fact INTEGER REFERENCES facts, source INTEGER REFERENCES facts,
 PRIMARY KEY(fact,source));
CREATE INDEX consumers ON inputs(source);
CREATE TABLE consulted(fact INTEGER REFERENCES facts, observation INTEGER REFERENCES observations,
 revision INTEGER NOT NULL, PRIMARY KEY(fact,observation,revision));
CREATE INDEX by_revision ON consulted(revision);
CREATE TABLE impacts(library TEXT, revision INTEGER, digest TEXT NOT NULL, body TEXT NOT NULL,
 PRIMARY KEY(library,revision));
"""


def provenance(db):
    for sql in PROVENANCE.split(";"):
        if sql.strip():
            db.execute(sql)
    import json

    from .lineage import register

    for vid, parent, kind, scope, state in db.execute(
        "SELECT id,parent,kind,scope,state FROM versions ORDER BY id"
    ):
        restored = None
        if kind == "Отмена группы":
            restored = db.execute(
                "SELECT parent FROM versions WHERE id=?", (parent,)
            ).fetchone()[0]
        register(db, vid, parent, kind, scope, json.loads(state), restored=restored)


JOURNAL = """
CREATE TABLE investigations(task TEXT PRIMARY KEY, kind TEXT NOT NULL, question TEXT NOT NULL,
 image INTEGER REFERENCES images, region TEXT NOT NULL, subject TEXT NOT NULL);
CREATE TABLE attempts(id TEXT PRIMARY KEY, task TEXT NOT NULL REFERENCES investigations,
 run TEXT NOT NULL REFERENCES runs, version INTEGER REFERENCES versions, outcome TEXT NOT NULL,
 body TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX attempts_task ON attempts(task,created);
CREATE INDEX targets ON investigations(image,region,kind);
CREATE TABLE judgements(event TEXT PRIMARY KEY, attempt TEXT NOT NULL REFERENCES attempts,
 role TEXT NOT NULL, author TEXT NOT NULL, verdict TEXT NOT NULL, reason TEXT NOT NULL,
 created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX judgements_attempt ON judgements(attempt,role);
"""


def journal(db):
    for sql in JOURNAL.split(";"):
        if sql.strip():
            db.execute(sql)


OPTIMIZER = """
CREATE TABLE optimizer_profiles(id INTEGER PRIMARY KEY, name TEXT NOT NULL, version INTEGER NOT NULL,
 digest TEXT NOT NULL, parent INTEGER REFERENCES optimizer_profiles, author TEXT NOT NULL,
 body TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP, UNIQUE(name,version));
CREATE INDEX optimizer_profiles_digest ON optimizer_profiles(name,digest);
CREATE TABLE optimizer_snapshots(digest TEXT PRIMARY KEY, body TEXT NOT NULL,
 created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE optimizer_runs(id TEXT PRIMARY KEY, profile INTEGER NOT NULL REFERENCES optimizer_profiles,
 snapshot TEXT NOT NULL REFERENCES optimizer_snapshots, plan_digest TEXT NOT NULL,
 hypothesis TEXT NOT NULL, bounds TEXT NOT NULL, metric TEXT NOT NULL, budget TEXT NOT NULL,
 versions TEXT, status TEXT NOT NULL DEFAULT 'planned', author TEXT NOT NULL,
 created TEXT DEFAULT CURRENT_TIMESTAMP, updated TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX optimizer_runs_profile ON optimizer_runs(profile,created);
CREATE TABLE optimizer_attempts(id TEXT PRIMARY KEY, run TEXT NOT NULL REFERENCES optimizer_runs,
 ordinal INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'reserved', repeat_key TEXT NOT NULL,
 changes TEXT NOT NULL DEFAULT '[]', result TEXT NOT NULL DEFAULT '{}',
 outcome TEXT NOT NULL DEFAULT '', created TEXT DEFAULT CURRENT_TIMESTAMP,
 updated TEXT DEFAULT CURRENT_TIMESTAMP, UNIQUE(run,ordinal));
CREATE INDEX optimizer_attempts_repeat ON optimizer_attempts(repeat_key);
CREATE TABLE optimizer_repeats(repeat_key TEXT NOT NULL, attempt TEXT NOT NULL UNIQUE
 REFERENCES optimizer_attempts, run TEXT NOT NULL REFERENCES optimizer_runs,
 profile_digest TEXT NOT NULL, snapshot_digest TEXT NOT NULL, versions TEXT NOT NULL,
 components TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'reserved',
 created TEXT DEFAULT CURRENT_TIMESTAMP, updated TEXT DEFAULT CURRENT_TIMESTAMP,
 PRIMARY KEY(repeat_key,attempt));
CREATE INDEX optimizer_repeats_key ON optimizer_repeats(repeat_key,created);
CREATE TABLE optimizer_run_attempts(run TEXT NOT NULL REFERENCES optimizer_runs,
 attempt TEXT NOT NULL REFERENCES optimizer_attempts, reused INTEGER NOT NULL DEFAULT 0,
 created TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(run,attempt));
CREATE INDEX optimizer_links_attempt ON optimizer_run_attempts(attempt);
CREATE TABLE optimizer_artifacts(id INTEGER PRIMARY KEY, attempt TEXT NOT NULL REFERENCES optimizer_attempts,
 kind TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT NOT NULL, size INTEGER,
 created TEXT DEFAULT CURRENT_TIMESTAMP, UNIQUE(attempt,kind,path));
CREATE INDEX optimizer_artifacts_hash ON optimizer_artifacts(sha256);
"""


def optimizer(db):
    for sql in OPTIMIZER.split(";"):
        if sql.strip():
            db.execute(sql)


# Statements are kept separate because SQLite triggers contain inner semicolons.
OPTIMIZER_DATA = (
    """CREATE TABLE optimizer_splits(id TEXT PRIMARY KEY, source_digest TEXT NOT NULL,
     closed_snapshot TEXT NOT NULL REFERENCES optimizer_snapshots, manifest_digest TEXT NOT NULL,
     body TEXT NOT NULL, author TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP)""",
    """CREATE TABLE optimizer_split_frames(split TEXT NOT NULL REFERENCES optimizer_splits
     DEFERRABLE INITIALLY DEFERRED, ref TEXT NOT NULL UNIQUE,
     frame_id TEXT NOT NULL, group_key TEXT NOT NULL, part TEXT NOT NULL
     CHECK(part IN ('search','closed','analysis')), image_sha256 TEXT NOT NULL,
     label_sha256 TEXT, frame_body TEXT NOT NULL, PRIMARY KEY(split,frame_id))""",
    "CREATE INDEX optimizer_split_frames_identity ON optimizer_split_frames(image_sha256,label_sha256)",
    """CREATE TABLE optimizer_revealed(content_hash TEXT NOT NULL,
     kind TEXT NOT NULL CHECK(kind IN ('image','pixel','label','group')), reason TEXT NOT NULL,
     source TEXT NOT NULL, split TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP,
     PRIMARY KEY(kind,content_hash))""",
    """CREATE TABLE optimizer_split_reveals(split TEXT PRIMARY KEY REFERENCES optimizer_splits,
     source TEXT NOT NULL, reason TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP)""",
    """CREATE TABLE optimizer_verified_pixels(image TEXT PRIMARY KEY, pixel TEXT NOT NULL)""",
    """CREATE TABLE optimizer_run_splits(run TEXT PRIMARY KEY REFERENCES optimizer_runs,
     split TEXT NOT NULL REFERENCES optimizer_splits)""",
    """CREATE TRIGGER optimizer_split_frames_no_append BEFORE INSERT ON optimizer_split_frames
     WHEN EXISTS(SELECT 1 FROM optimizer_splits WHERE id=NEW.split)
     BEGIN SELECT RAISE(ABORT, 'optimizer split is immutable'); END""",
    """CREATE TRIGGER optimizer_snapshots_no_update BEFORE UPDATE ON optimizer_snapshots
     BEGIN SELECT RAISE(ABORT, 'optimizer snapshot is immutable'); END""",
    """CREATE TRIGGER optimizer_snapshots_no_delete BEFORE DELETE ON optimizer_snapshots
     BEGIN SELECT RAISE(ABORT, 'optimizer snapshot is immutable'); END""",
    """CREATE TRIGGER optimizer_splits_no_update BEFORE UPDATE ON optimizer_splits
     BEGIN SELECT RAISE(ABORT, 'optimizer split is immutable'); END""",
    """CREATE TRIGGER optimizer_splits_no_delete BEFORE DELETE ON optimizer_splits
     BEGIN SELECT RAISE(ABORT, 'optimizer split is immutable'); END""",
    """CREATE TRIGGER optimizer_split_frames_no_update BEFORE UPDATE ON optimizer_split_frames
     BEGIN SELECT RAISE(ABORT, 'optimizer split frames are immutable'); END""",
    """CREATE TRIGGER optimizer_split_frames_no_delete BEFORE DELETE ON optimizer_split_frames
     BEGIN SELECT RAISE(ABORT, 'optimizer split frames are immutable'); END""",
    """CREATE TRIGGER optimizer_revealed_no_update BEFORE UPDATE ON optimizer_revealed
     BEGIN SELECT RAISE(ABORT, 'optimizer reveal log is immutable'); END""",
    """CREATE TRIGGER optimizer_revealed_no_delete BEFORE DELETE ON optimizer_revealed
     BEGIN SELECT RAISE(ABORT, 'optimizer reveal log is immutable'); END""",
    """CREATE TRIGGER optimizer_split_reveals_no_update BEFORE UPDATE ON optimizer_split_reveals
     BEGIN SELECT RAISE(ABORT, 'optimizer reveal log is immutable'); END""",
    """CREATE TRIGGER optimizer_split_reveals_no_delete BEFORE DELETE ON optimizer_split_reveals
     BEGIN SELECT RAISE(ABORT, 'optimizer reveal log is immutable'); END""",
)


OPTIMIZER_DATA += tuple(
    f"""CREATE TRIGGER {table}_no_replace BEFORE INSERT ON {table}
    WHEN EXISTS(SELECT 1 FROM {table} WHERE {match})
    BEGIN SELECT RAISE(ABORT, 'optimizer record is immutable'); END"""
    for table, match in (
        ("optimizer_snapshots", "digest=NEW.digest"),
        ("optimizer_splits", "id=NEW.id"),
        ("optimizer_split_frames", "ref=NEW.ref OR (split=NEW.split AND frame_id=NEW.frame_id)"),
        ("optimizer_revealed", "kind=NEW.kind AND content_hash=NEW.content_hash"),
        ("optimizer_split_reveals", "split=NEW.split"),
        ("optimizer_verified_pixels", "image=NEW.image"),
        ("optimizer_run_splits", "run=NEW.run"),
    )
) + tuple(
    f"""CREATE TRIGGER {table}_no_{action.lower()} BEFORE {action} ON {table}
    BEGIN SELECT RAISE(ABORT, 'optimizer binding is immutable'); END"""
    for table in ("optimizer_verified_pixels", "optimizer_run_splits")
    for action in ("UPDATE", "DELETE")
)


def optimizer_data(db):
    for sql in OPTIMIZER_DATA:
        db.execute(sql)


OPTIMIZER_EVALUATION = (
    """CREATE TABLE optimizer_evaluation_finals(split TEXT PRIMARY KEY REFERENCES optimizer_splits,
     run TEXT NOT NULL UNIQUE REFERENCES optimizer_runs, attempt TEXT NOT NULL REFERENCES optimizer_attempts,
     digest TEXT NOT NULL, body TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP)""",
    """CREATE TABLE optimizer_evaluation_reports(split TEXT PRIMARY KEY REFERENCES optimizer_evaluation_finals,
     body TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP)""",
    *(
        f"""CREATE TRIGGER {table}_no_{action.lower()} BEFORE {action} ON {table}
        {condition} BEGIN SELECT RAISE(ABORT, 'optimizer evaluation is immutable'); END"""
        for table, duplicate in (
            ("optimizer_evaluation_finals", "split=NEW.split OR run=NEW.run"),
            ("optimizer_evaluation_reports", "split=NEW.split"),
        )
        for action, condition in (
            ("UPDATE", ""), ("DELETE", ""),
            ("INSERT", f"WHEN EXISTS(SELECT 1 FROM {table} WHERE {duplicate})"),
        )
    ),
)


def optimizer_evaluation(db):
    for sql in OPTIMIZER_EVALUATION:
        db.execute(sql)


OPTIMIZER_MEMORY = (
    """CREATE TABLE optimizer_feedback(
     ref TEXT PRIMARY KEY, kind TEXT NOT NULL, external TEXT NOT NULL,
     image INTEGER NOT NULL REFERENCES images, version INTEGER NOT NULL REFERENCES versions,
     region TEXT NOT NULL, owner TEXT NOT NULL, tag TEXT NOT NULL, decision TEXT, body TEXT NOT NULL,
     UNIQUE(kind,external))""",
    """CREATE INDEX optimizer_feedback_case ON optimizer_feedback(image,version,region,owner,tag)""",
    """CREATE TABLE optimizer_memory_trials(
     ref TEXT PRIMARY KEY, run TEXT NOT NULL REFERENCES optimizer_runs,
     baseline TEXT NOT NULL REFERENCES optimizer_attempts, candidate TEXT NOT NULL REFERENCES optimizer_attempts,
     basis TEXT NOT NULL, body TEXT NOT NULL, UNIQUE(run,baseline,candidate,basis))""",
    """CREATE INDEX optimizer_memory_trials_run ON optimizer_memory_trials(run)""",
    """CREATE TABLE optimizer_memory_deltas(
     trial TEXT NOT NULL REFERENCES optimizer_memory_trials, frame TEXT NOT NULL,
     region TEXT NOT NULL, tag TEXT NOT NULL, source TEXT NOT NULL, body TEXT NOT NULL,
     PRIMARY KEY(trial,frame,region,tag))""",
    """CREATE INDEX optimizer_memory_deltas_tag ON optimizer_memory_deltas(tag,source,trial)""",
    """CREATE TRIGGER optimizer_feedback_no_replace BEFORE INSERT ON optimizer_feedback
     WHEN EXISTS(SELECT 1 FROM optimizer_feedback WHERE ref=NEW.ref OR
                 (kind=NEW.kind AND external=NEW.external))
     BEGIN SELECT RAISE(ABORT, 'optimizer feedback is immutable'); END""",
    """CREATE TRIGGER optimizer_memory_trials_no_replace BEFORE INSERT ON optimizer_memory_trials
     WHEN EXISTS(SELECT 1 FROM optimizer_memory_trials WHERE ref=NEW.ref OR
                 (run=NEW.run AND baseline=NEW.baseline AND candidate=NEW.candidate AND basis=NEW.basis))
     BEGIN SELECT RAISE(ABORT, 'optimizer trial is immutable'); END""",
    """CREATE TRIGGER optimizer_memory_deltas_no_replace BEFORE INSERT ON optimizer_memory_deltas
     WHEN EXISTS(SELECT 1 FROM optimizer_memory_deltas WHERE trial=NEW.trial AND frame=NEW.frame
                 AND region=NEW.region AND tag=NEW.tag)
     BEGIN SELECT RAISE(ABORT, 'optimizer delta is immutable'); END""",
    *(
        f"""CREATE TRIGGER {table}_no_{action.lower()} BEFORE {action} ON {table}
        BEGIN SELECT RAISE(ABORT, 'optimizer memory is immutable'); END"""
        for table in ("optimizer_feedback", "optimizer_memory_trials", "optimizer_memory_deltas")
        for action in ("UPDATE", "DELETE")
    ),
)


def optimizer_memory(db):
    for sql in OPTIMIZER_MEMORY:
        db.execute(sql)


OPTIMIZER_ACTIVATION = (
    """CREATE TABLE optimizer_profile_history(
     id INTEGER PRIMARY KEY AUTOINCREMENT, profile INTEGER NOT NULL REFERENCES optimizer_profiles,
     profile_digest TEXT NOT NULL, operation TEXT NOT NULL CHECK(operation IN ('initialize','accept','rollback')),
     previous INTEGER REFERENCES optimizer_profile_history, restored INTEGER REFERENCES optimizer_profile_history,
     parity INTEGER REFERENCES optimizer_parity_checks, author TEXT NOT NULL,
     created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
    """CREATE TABLE optimizer_parity_exports(
     id INTEGER PRIMARY KEY AUTOINCREMENT, run TEXT NOT NULL REFERENCES optimizer_runs,
     basis INTEGER NOT NULL REFERENCES optimizer_profile_history, final_digest TEXT NOT NULL,
     profile_digest TEXT NOT NULL, directory TEXT NOT NULL, manifest_sha256 TEXT NOT NULL)""",
    """CREATE TABLE optimizer_parity_checks(
     id INTEGER PRIMARY KEY AUTOINCREMENT, export INTEGER NOT NULL REFERENCES optimizer_parity_exports,
     report_path TEXT NOT NULL, result TEXT NOT NULL, receipt_sha256 TEXT NOT NULL,
     created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
    *(
        f"""CREATE TRIGGER {table}_no_{action.lower()} BEFORE {action} ON {table}
        {condition} BEGIN SELECT RAISE(ABORT, 'optimizer activation is immutable'); END"""
        for table in ("optimizer_profile_history", "optimizer_parity_exports", "optimizer_parity_checks")
        for action, condition in (
            ("UPDATE", ""), ("DELETE", ""),
            ("INSERT", f"WHEN EXISTS(SELECT 1 FROM {table} WHERE id=NEW.id)"),
        )
    ),
)


def optimizer_activation(db):
    for sql in OPTIMIZER_ACTIVATION:
        db.execute(sql)


# Entry i upgrades version i+1 to i+2.
STEPS = {
    "catalog.sqlite3": (provenance, journal, optimizer, optimizer_data, optimizer_evaluation,
                        optimizer_memory, optimizer_activation),
    "knowledge.sqlite3": (),
}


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
        if path.name == "catalog.sqlite3" and version >= 2:
            tables = tables | {"methods", "facts", "bindings", "snapshots"}
            if version >= 3:
                tables = tables | {"investigations", "attempts", "judgements"}
            if version >= 4:
                tables = tables | {
                    "optimizer_profiles",
                    "optimizer_snapshots",
                    "optimizer_runs",
                    "optimizer_attempts",
                    "optimizer_repeats",
                    "optimizer_run_attempts",
                    "optimizer_artifacts",
                }
            if version >= 5:
                tables = tables | {
                    "optimizer_splits",
                    "optimizer_split_frames",
                    "optimizer_revealed",
                    "optimizer_split_reveals",
                    "optimizer_verified_pixels",
                    "optimizer_run_splits",
                }
            if version >= 6:
                tables = tables | {"optimizer_evaluation_finals", "optimizer_evaluation_reports"}
            if version >= 7:
                tables = tables | {"optimizer_feedback", "optimizer_memory_trials", "optimizer_memory_deltas"}
            if version >= 8:
                tables = tables | {"optimizer_profile_history", "optimizer_parity_exports",
                                   "optimizer_parity_checks"}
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

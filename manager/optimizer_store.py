"""Manager storage for optimizer profiles, runs, attempts, artifacts and repeat keys.

Every write validates its input through optimizer_contract before touching SQLite.
Large results are stored as links with a SHA-256 hash, not copied into the database.
"""

import json
import re
from uuid import uuid4

from .optimizer_contract import (
    apply_changes,
    canonical,
    digest,
    input_components,
    profile_digest,
    repeat_key,
    validate_candidate,
    validate_plan,
    validate_profile,
    validate_snapshot,
    validate_versions,
)

ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
ATTEMPT_STATES = ("reserved", "running", "completed", "failed", "unknown", "stopped")
RETRYABLE_STATES = ("failed", "stopped")
COMPARED_FIELDS = ("profile", "snapshot", "models", "rules", "code", "metric_policy")


def _identifier(value, path):
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError(
            f"{path}: идентификатор должен содержать 1..128 латинских букв, цифр, _ или -"
        )
    return value


def _author(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Укажите автора записи")
    return value.strip()


def _text(value, path):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path}: ожидалась непустая строка")
    if "\x00" in value:
        raise ValueError(f"{path}: недопустимый символ")
    return value


def _profile_record(row):
    return {
        "id": row["id"],
        "name": row["name"],
        "version": row["version"],
        "digest": row["digest"],
        "parent": row["parent"],
        "author": row["author"],
        "created": row["created"],
        "profile": json.loads(row["body"]),
    }


def _snapshot_record(row, normalized=None):
    result = {
        "digest": row["digest"],
        "created_at": row["created"],
        "snapshot": (
            normalized if normalized is not None else json.loads(row["body"])
        ),
    }
    if normalized is not None:
        result["frames"] = len(normalized["frames"])
    return result


def _run_record(row):
    return {
        "id": row["id"],
        "profile_id": row["profile"],
        "snapshot_digest": row["snapshot"],
        "plan_digest": row["plan_digest"],
        "hypothesis": json.loads(row["hypothesis"]),
        "bounds": json.loads(row["bounds"]),
        "metric": json.loads(row["metric"]),
        "budget": json.loads(row["budget"]),
        "versions": None if row["versions"] is None else json.loads(row["versions"]),
        "status": row["status"],
        "author": row["author"],
        "created": row["created"],
        "updated": row["updated"],
    }


def _attempt_record(row):
    return {
        "id": row["id"],
        "run": row["run"],
        "ordinal": row["ordinal"],
        "status": row["status"],
        "repeat_key": row["repeat_key"],
        "changes": json.loads(row["changes"]),
        "result": json.loads(row["result"]),
        "outcome": row["outcome"],
        "created": row["created"],
        "updated": row["updated"],
    }


def _artifact_record(row):
    return {
        "id": row["id"],
        "attempt": row["attempt"],
        "kind": row["kind"],
        "path": row["path"],
        "sha256": row["sha256"],
        "size": row["size"],
        "created": row["created"],
    }


def save_profile(db, profile, *, name=None, parent=None, author="local"):
    """Store a validated profile version; identical content is not duplicated."""
    normalized = validate_profile(profile)
    if name is not None:
        normalized["name"] = _text(name, "name")
    name = normalized["name"]
    author = _author(author)
    profile_hash = digest(normalized)
    existing = db.execute(
        "SELECT * FROM optimizer_profiles WHERE name=? AND digest=? ORDER BY version LIMIT 1",
        (name, profile_hash),
    ).fetchone()
    if existing:
        record = _profile_record(existing)
        record["created"] = False
        return record
    if parent is not None:
        if (
            isinstance(parent, bool)
            or not isinstance(parent, int)
            or not db.execute(
                "SELECT 1 FROM optimizer_profiles WHERE id=?", (parent,)
            ).fetchone()
        ):
            raise ValueError("Родительская версия профиля не найдена")
    else:
        row = db.execute(
            "SELECT id FROM optimizer_profiles WHERE name=? ORDER BY version DESC LIMIT 1",
            (name,),
        ).fetchone()
        parent = row["id"] if row else None
    version = db.execute(
        "SELECT coalesce(max(version),0)+1 FROM optimizer_profiles WHERE name=?",
        (name,),
    ).fetchone()[0]
    cursor = db.execute(
        """INSERT INTO optimizer_profiles(name,version,digest,parent,author,body)
        VALUES(?,?,?,?,?,?)""",
        (name, version, profile_hash, parent, author, canonical(normalized)),
    )
    record = _profile_record(
        db.execute(
            "SELECT * FROM optimizer_profiles WHERE id=?", (cursor.lastrowid,)
        ).fetchone()
    )
    record["created"] = True
    return record


def profile(db, profile_id=None, *, name=None, version=None):
    """Read one stored profile version by id or by name/version."""
    if profile_id is not None:
        row = db.execute(
            "SELECT * FROM optimizer_profiles WHERE id=?", (profile_id,)
        ).fetchone()
    else:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Укажите имя или идентификатор профиля")
        if version is None:
            row = db.execute(
                "SELECT * FROM optimizer_profiles WHERE name=? ORDER BY version DESC LIMIT 1",
                (name,),
            ).fetchone()
        else:
            row = db.execute(
                "SELECT * FROM optimizer_profiles WHERE name=? AND version=?",
                (name, version),
            ).fetchone()
    if row is None:
        raise ValueError("Версия профиля не найдена")
    return _profile_record(row)


def profiles(db, name=None):
    """List stored profile versions without full bodies."""
    if name is None:
        rows = db.execute(
            "SELECT id,name,version,digest,parent,author,created FROM optimizer_profiles ORDER BY name,version"
        )
    else:
        rows = db.execute(
            """SELECT id,name,version,digest,parent,author,created
            FROM optimizer_profiles WHERE name=? ORDER BY version""",
            (name,),
        )
    return [dict(row) for row in rows]


def save_snapshot(db, snapshot):
    """Store a validated data snapshot by its content digest."""
    normalized = validate_snapshot(snapshot)
    snapshot_hash = digest(normalized)
    existed = db.execute(
        "SELECT 1 FROM optimizer_snapshots WHERE digest=?", (snapshot_hash,)
    ).fetchone()
    if not existed:
        db.execute(
            "INSERT INTO optimizer_snapshots(digest,body) VALUES(?,?)",
            (snapshot_hash, canonical(normalized)),
        )
    row = db.execute(
        "SELECT * FROM optimizer_snapshots WHERE digest=?", (snapshot_hash,)
    ).fetchone()
    record = _snapshot_record(row, normalized)
    record["created"] = not bool(existed)
    return record


def snapshot(db, snapshot_digest):
    if db.execute(
        "SELECT 1 FROM optimizer_splits WHERE closed_snapshot=? OR source_digest=?",
        (snapshot_digest, snapshot_digest),
    ).fetchone():
        raise ValueError("Снимок данных недоступен")
    row = db.execute(
        "SELECT * FROM optimizer_snapshots WHERE digest=?", (snapshot_digest,)
    ).fetchone()
    if row is None:
        raise ValueError("Снимок данных не найден")
    return _snapshot_record(row)


def create_run(db, plan, *, run_id=None, author="local", versions=None, split_id=None):
    """Store a validated plan as a run, saving its profile version and snapshot."""
    from .optimizer_data import assert_legacy_run_allowed, assert_search_open, search_snapshot

    normalized = validate_plan(plan)
    if split_id is None:
        assert_legacy_run_allowed(db, normalized["snapshot"])
    else:
        assert_search_open(db, split_id)
        if normalized["snapshot"] != search_snapshot(db, split_id):
            raise ValueError("Снимок запуска не соответствует поисковой части раздела")
    author = _author(author)
    versions_value = None if versions is None else validate_versions(versions)
    run_id = uuid4().hex if run_id is None else _identifier(run_id, "run_id")
    if db.execute("SELECT 1 FROM optimizer_runs WHERE id=?", (run_id,)).fetchone():
        raise ValueError("Запуск с этим ID уже существует")
    stored_profile = save_profile(db, normalized["profile"], author=author)
    stored_snapshot = save_snapshot(db, normalized["snapshot"])
    cursor = db.execute(
        """INSERT INTO optimizer_runs(id,profile,snapshot,plan_digest,hypothesis,bounds,
        metric,budget,versions,author) VALUES(?,?,?,?,?,?,?,?,?,?)""",
        (
            run_id,
            stored_profile["id"],
            stored_snapshot["digest"],
            digest(normalized),
            canonical(normalized["hypothesis"]),
            canonical(normalized["bounds"]),
            canonical(normalized["metric"]),
            canonical(normalized["budget"]),
            None if versions_value is None else canonical(versions_value),
            author,
        ),
    )
    row = db.execute(
        "SELECT * FROM optimizer_runs WHERE rowid=?", (cursor.lastrowid,)
    ).fetchone()
    if split_id is not None:
        db.execute("INSERT INTO optimizer_run_splits(run,split) VALUES(?,?)", (run_id, split_id))
    return _run_record(row)


def run(db, run_id):
    row = db.execute("SELECT * FROM optimizer_runs WHERE id=?", (run_id,)).fetchone()
    if row is None:
        raise ValueError("Запуск не найден")
    return _run_record(row)


def runs(db, limit=50):
    """Newest runs first."""
    limit = max(1, min(500, int(limit)))
    return [
        _run_record(row)
        for row in db.execute(
            "SELECT * FROM optimizer_runs ORDER BY rowid DESC LIMIT ?", (limit,)
        )
    ]


def attempt(db, attempt_id):
    row = db.execute(
        "SELECT * FROM optimizer_attempts WHERE id=?", (attempt_id,)
    ).fetchone()
    if row is None:
        raise ValueError("Попытка не найдена")
    return _attempt_record(row)


def attempts(db, run_id=None, limit=200):
    limit = max(1, min(1000, int(limit)))
    if run_id is None:
        rows = db.execute(
            "SELECT * FROM optimizer_attempts ORDER BY rowid DESC LIMIT ?", (limit,)
        )
    else:
        rows = db.execute(
            """SELECT a.* FROM optimizer_attempts a
            JOIN optimizer_run_attempts l ON l.attempt=a.id
            WHERE l.run=? ORDER BY a.rowid DESC LIMIT ?""",
            (run_id, limit),
        )
    return [_attempt_record(row) for row in rows]


def _repeat_record(db, row):
    return {
        "repeat_key": row["repeat_key"],
        "attempt": attempt(db, row["attempt"]),
        "run": row["run"],
        "state": row["state"],
        "profile_digest": row["profile_digest"],
        "snapshot_digest": row["snapshot_digest"],
        "versions": json.loads(row["versions"]),
        "components": json.loads(row["components"]),
        "created": row["created"],
        "updated": row["updated"],
    }


def _latest_repeat_row(db, key):
    return db.execute(
        """SELECT * FROM optimizer_repeats WHERE repeat_key=?
        ORDER BY rowid DESC LIMIT 1""",
        (key,),
    ).fetchone()


def _run_repeat_key(profile_value, snapshot_value, versions_value, split_id):
    key = repeat_key(profile_value, snapshot_value, versions_value)
    if split_id is not None:
        return digest({"split": split_id, "repeat_key": key})
    return key


def repeat(db, key):
    row = _latest_repeat_row(db, key)
    if row is None:
        return None
    return _repeat_record(db, row)


def repeat_history(db, key):
    return [
        _repeat_record(db, row)
        for row in db.execute(
            "SELECT * FROM optimizer_repeats WHERE repeat_key=? ORDER BY rowid DESC",
            (key,),
        )
    ]


def reserve_attempt(db, run_id, changes, *, versions=None, attempt_id=None):
    """Atomically reserve one candidate attempt under its repeat key.

    A non-retryable existing key is returned as ``reused`` instead of creating a
    duplicate attempt. Flag ``requires_reconciliation`` marks reserved, running
    or unknown outcomes that must be checked with the executor before any repeat.
    """
    from .optimizer_data import assert_legacy_run_allowed, assert_search_open, search_snapshot

    run_row = db.execute(
        "SELECT * FROM optimizer_runs WHERE id=?", (run_id,)
    ).fetchone()
    if run_row is None:
        raise ValueError("Запуск не найден")
    binding = db.execute("SELECT split FROM optimizer_run_splits WHERE run=?", (run_id,)).fetchone()
    if binding is None:
        assert_legacy_run_allowed(db, snapshot(db, run_row["snapshot"])["snapshot"])
    else:
        assert_search_open(db, binding["split"])
        if digest(search_snapshot(db, binding["split"])) != run_row["snapshot"]:
            raise ValueError("Снимок запуска больше не соответствует поисковой части")
    if binding is not None and versions is not None:
        raise ValueError("Версии входов зафиксированы в запуске")
    stored_profile = db.execute(
        "SELECT * FROM optimizer_profiles WHERE id=?", (run_row["profile"],)
    ).fetchone()
    if stored_profile is None:
        raise ValueError("Версия профиля запуска не найдена")
    if versions is None:
        if run_row["versions"] is None:
            raise ValueError("Для ключа повтора укажите версии входов")
        versions_value = json.loads(run_row["versions"])
    else:
        versions_value = validate_versions(versions)
    versions_value = validate_versions(versions_value)
    profile_body = json.loads(stored_profile["body"])
    bounds = json.loads(run_row["bounds"])
    normalized_changes = validate_candidate(changes, bounds, profile_body)
    candidate = apply_changes(profile_body, normalized_changes)
    candidate_digest = profile_digest(candidate)
    key = _run_repeat_key(
        candidate_digest, run_row["snapshot"], versions_value,
        None if binding is None else binding["split"],
    )
    existing = _latest_repeat_row(db, key)
    if existing is not None and existing["state"] not in RETRYABLE_STATES:
        if existing["run"] != run_id:
            db.execute(
                """INSERT OR IGNORE INTO optimizer_run_attempts(run,attempt,reused)
                VALUES(?,?,1)""",
                (run_id, existing["attempt"]),
            )
        state = existing["state"]
        return {
            "run": run_id,
            "repeat_key": key,
            "attempt": attempt(db, existing["attempt"]),
            "reused": True,
            "state": state,
            "requires_reconciliation": state in ("reserved", "running", "unknown"),
        }
    attempt_id = uuid4().hex if attempt_id is None else _identifier(attempt_id, "attempt_id")
    if db.execute("SELECT 1 FROM optimizer_attempts WHERE id=?", (attempt_id,)).fetchone():
        raise ValueError("Попытка с этим ID уже существует")
    ordinal = db.execute(
        "SELECT coalesce(max(ordinal),0)+1 FROM optimizer_attempts WHERE run=?",
        (run_id,),
    ).fetchone()[0]
    components = input_components(
        candidate_digest, run_row["snapshot"], versions_value
    )
    flattened = {
        "profile": components["profile"],
        "snapshot": components["snapshot"],
        **components["versions"],
    }
    db.execute(
        """INSERT INTO optimizer_attempts(id,run,ordinal,status,repeat_key,changes)
        VALUES(?,?,?,'reserved',?,?)""",
        (attempt_id, run_id, ordinal, key, canonical(normalized_changes)),
    )
    db.execute(
        """INSERT INTO optimizer_repeats(repeat_key,attempt,run,profile_digest,
        snapshot_digest,versions,components,state) VALUES(?,?,?,?,?,?,?,'reserved')""",
        (
            key,
            attempt_id,
            run_id,
            candidate_digest,
            run_row["snapshot"],
            canonical(versions_value),
            canonical(flattened),
        ),
    )
    db.execute(
        "INSERT INTO optimizer_run_attempts(run,attempt,reused) VALUES(?,?,0)",
        (run_id, attempt_id),
    )
    db.execute(
        "UPDATE optimizer_runs SET updated=CURRENT_TIMESTAMP WHERE id=?", (run_id,)
    )
    return {
        "run": run_id,
        "repeat_key": key,
        "attempt": attempt(db, attempt_id),
        "reused": False,
        "state": "reserved",
        "requires_reconciliation": False,
    }


def update_attempt(db, attempt_id, *, state, outcome=None, result=None):
    """Record attempt progress or outcome; the repeat key state follows it."""
    from .optimizer_data import assert_search_open

    if state not in ATTEMPT_STATES:
        raise ValueError(
            "Неизвестное состояние попытки: ожидалось " + ", ".join(ATTEMPT_STATES)
        )
    row = db.execute(
        "SELECT * FROM optimizer_attempts WHERE id=?", (attempt_id,)
    ).fetchone()
    if row is None:
        raise ValueError("Попытка не найдена")
    binding = db.execute("SELECT split FROM optimizer_run_splits WHERE run=?", (row["run"],)).fetchone()
    if binding is not None:
        assert_search_open(db, binding["split"])
    if outcome is not None and not isinstance(outcome, str):
        raise ValueError("outcome: ожидалась строка")
    outcome_value = row["outcome"] if outcome is None else outcome
    if result is not None:
        if not isinstance(result, dict):
            raise ValueError("result: ожидался JSON-объект")
        result_value = canonical(result)
    else:
        result_value = row["result"]
    db.execute(
        """UPDATE optimizer_attempts SET status=?,outcome=?,result=?,
        updated=CURRENT_TIMESTAMP WHERE id=?""",
        (state, outcome_value, result_value, attempt_id),
    )
    db.execute(
        "UPDATE optimizer_repeats SET state=?,updated=CURRENT_TIMESTAMP WHERE attempt=?",
        (state, attempt_id),
    )
    db.execute(
        "UPDATE optimizer_runs SET updated=CURRENT_TIMESTAMP WHERE id=?", (row["run"],)
    )
    return attempt(db, attempt_id)


def run_attempts(db, run_id):
    return attempts(db, run_id)


def link_artifact(db, attempt_id, kind, path, sha256, size=None):
    """Link an external artifact by path and hash without copying its bytes."""
    if db.execute(
        "SELECT 1 FROM optimizer_attempts WHERE id=?", (attempt_id,)
    ).fetchone() is None:
        raise ValueError("Попытка не найдена")
    kind = _text(kind, "kind")
    path = _text(path, "path")
    if not isinstance(sha256, str) or not SHA256_PATTERN.fullmatch(sha256):
        raise ValueError("sha256: ожидался SHA-256 из 64 шестнадцатеричных символов")
    if size is not None:
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError("size: ожидалось неотрицательное целое число")
    existing = db.execute(
        "SELECT * FROM optimizer_artifacts WHERE attempt=? AND kind=? AND path=?",
        (attempt_id, kind, path),
    ).fetchone()
    if existing is not None:
        if existing["sha256"] != sha256 or existing["size"] != size:
            raise ValueError("Артефакт уже связан с другим хешем или размером")
        record = _artifact_record(existing)
        record["created"] = False
        return record
    cursor = db.execute(
        """INSERT INTO optimizer_artifacts(attempt,kind,path,sha256,size)
        VALUES(?,?,?,?,?)""",
        (attempt_id, kind, path, sha256, size),
    )
    record = _artifact_record(
        db.execute(
            "SELECT * FROM optimizer_artifacts WHERE id=?", (cursor.lastrowid,)
        ).fetchone()
    )
    record["created"] = True
    return record


def artifacts(db, attempt_id):
    attempt(db, attempt_id)
    return [
        _artifact_record(row)
        for row in db.execute(
            "SELECT * FROM optimizer_artifacts WHERE attempt=? ORDER BY id", (attempt_id,)
        )
    ]


def changed_inputs(old, new):
    """Names of input components that differ between two flattened components."""
    return [
        name
        for name in COMPARED_FIELDS
        if canonical(old.get(name)) != canonical(new.get(name))
    ]


def _components_by_key(db, key):
    row = db.execute(
        "SELECT components FROM optimizer_repeats WHERE repeat_key=? LIMIT 1", (key,)
    ).fetchone()
    if row is None:
        raise ValueError("Ключ повтора не найден")
    return json.loads(row["components"])


def compare_repeats(db, left_key, right_key):
    """Compare input components of two stored repeat keys."""
    left = _components_by_key(db, left_key)
    right = _components_by_key(db, right_key)
    return {"same": left_key == right_key, "changed": changed_inputs(left, right)}


def related_repeats(db, profile_value, snapshot_value, versions_value, *, limit=50, split_id=None):
    """Stored repeats next to the requested inputs, with changed components listed.

    A changed key is returned as reference only (``comparable=False``); it is not
    counted as validation of the new inputs.
    """
    components = input_components(profile_value, snapshot_value, versions_value)
    current_key = _run_repeat_key(profile_value, snapshot_value, versions_value, split_id)
    current = {
        "profile": components["profile"],
        "snapshot": components["snapshot"],
        **components["versions"],
    }
    seen = set()
    items = []
    limit = max(1, min(500, int(limit)))
    for row in db.execute(
        """SELECT r.* FROM optimizer_repeats r
        LEFT JOIN optimizer_run_splits b ON b.run=r.run
        WHERE r.repeat_key!=? AND b.split IS ? ORDER BY r.rowid DESC""",
        (current_key, split_id),
    ):
        key = row["repeat_key"]
        if key in seen:
            continue
        seen.add(key)
        stored = json.loads(row["components"])
        changed = changed_inputs(stored, current)
        items.append(
            {
                "repeat_key": key,
                "run": row["run"],
                "attempt": row["attempt"],
                "state": row["state"],
                "components": stored,
                "changed": changed,
                "comparable": not changed,
                "exact": False,
            }
        )
        if len(items) >= limit:
            break
    return {
        "repeat_key": current_key,
        "components": current,
        "items": items,
    }


class OptimizerStore:
    """Convenience wrapper opening validated transactions on one Catalog."""

    def __init__(self, catalog):
        self.catalog = catalog

    def save_profile(self, profile, **kwargs):
        with self.catalog.open(True) as db:
            return save_profile(db, profile, **kwargs)

    def profile(self, profile_id=None, **kwargs):
        with self.catalog.open() as db:
            return profile(db, profile_id, **kwargs)

    def profiles(self, name=None):
        with self.catalog.open() as db:
            return profiles(db, name)

    def save_snapshot(self, snapshot):
        with self.catalog.open(True) as db:
            return save_snapshot(db, snapshot)

    def snapshot(self, snapshot_digest):
        with self.catalog.open() as db:
            return snapshot(db, snapshot_digest)

    def create_run(self, plan, **kwargs):
        with self.catalog.open(True) as db:
            return create_run(db, plan, **kwargs)

    def run(self, run_id):
        with self.catalog.open() as db:
            return run(db, run_id)

    def runs(self, limit=50):
        with self.catalog.open() as db:
            return runs(db, limit)

    def reserve_attempt(self, run_id, changes, **kwargs):
        with self.catalog.open(True) as db:
            return reserve_attempt(db, run_id, changes, **kwargs)

    def update_attempt(self, attempt_id, **kwargs):
        with self.catalog.open(True) as db:
            return update_attempt(db, attempt_id, **kwargs)

    def attempt(self, attempt_id):
        with self.catalog.open() as db:
            return attempt(db, attempt_id)

    def attempts(self, run_id=None, limit=200):
        with self.catalog.open() as db:
            return attempts(db, run_id, limit)

    def link_artifact(self, attempt_id, kind, path, sha256, size=None):
        with self.catalog.open(True) as db:
            return link_artifact(db, attempt_id, kind, path, sha256, size)

    def artifacts(self, attempt_id):
        with self.catalog.open() as db:
            return artifacts(db, attempt_id)

    def repeat(self, key):
        with self.catalog.open() as db:
            return repeat(db, key)

    def repeat_history(self, key):
        with self.catalog.open() as db:
            return repeat_history(db, key)

    def compare_repeats(self, left_key, right_key):
        with self.catalog.open() as db:
            return compare_repeats(db, left_key, right_key)

    def related_repeats(self, profile_value, snapshot_value, versions_value, **kwargs):
        with self.catalog.open() as db:
            return related_repeats(db, profile_value, snapshot_value, versions_value, **kwargs)

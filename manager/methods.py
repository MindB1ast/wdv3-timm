"""Immutable procedures, execution snapshots and context receipts."""

import getpass
import json
from hashlib import sha256
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .catalog import one
from .tag_context import context


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return sha256(encode(value).encode()).hexdigest()


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    temperature: float | None = None
    threshold: float | None = None
    seed: int | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    prompt: str | None = None


class Impact(BaseModel):
    mode: Literal["unknown", "editorial", "semantic"] = "unknown"
    stage: str = ""
    source: str = ""
    tags: list[str] = []


class Method(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    stage: str = Field(min_length=1)
    name: str = Field(min_length=1)
    parent: int | None = None
    procedure: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    parameters: Parameters = Parameters()
    impact: Impact = Impact(mode="semantic")


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stage: str
    parameters: Parameters = Parameters()


def methods(db):
    return {
        r["id"]: dict(
            json.loads(r["body"]), id=r["id"], author=r["author"], created=r["created"]
        )
        for r in db.execute("SELECT * FROM methods")
    }


def accepted(db):
    return dict(
        db.execute("""SELECT m.stage,a.method FROM assignments a
        JOIN methods m ON m.id=a.method ORDER BY a.id""")
    )


def boundary(kdb):
    """Hash the ordered prefix, including absent/mutated records after a restore."""
    uid = one(kdb, "SELECT value FROM metadata WHERE key='catalog'")["value"]
    prefix = sha256()
    hashes = {0: prefix.hexdigest()}
    for row in kdb.execute("SELECT * FROM revisions ORDER BY version"):
        prefix.update(encode(dict(row)).encode())
        hashes[row["version"]] = prefix.hexdigest()
    return uid, hashes


def snapshot(db, run):
    return json.loads(
        one(
            db,
            """SELECT body FROM snapshots s JOIN runs r
        ON r.snapshot=s.hash WHERE r.id=?""",
            run,
        )["body"]
    )


def valid(snap, library, hashes):
    return snap["library"] == library and hashes.get(snap["at"]) == snap["prefix"]


def observe(cat, kb, run, query):
    with cat.open(True) as db, kb.open() as kdb:
        snap = snapshot(db, run)
        if not valid(snap, *boundary(kdb)):
            raise ValueError("Исторический контекст недоступен")
        if query["at"] not in (None, snap["at"]):
            raise ValueError("Другая граница знаний")
        query["at"] = snap["at"]
        response = context(kb, **query)
        if response["status"] == "error":
            raise ValueError(response["detail"])
        if (
            response["status"] == "no_match"
            and not response.get("candidates")
            and query["q"]
        ):
            response["search_observation"] = [
                r["name"] for r in kb.search(query["q"], limit=10)["items"]
            ]
        oid = db.execute(
            "INSERT INTO observations(run,query,response) VALUES(?,?,?)",
            (run, encode(query), encode(response)),
        ).lastrowid
        return dict(response, observation=oid)


def procedures(app, cat, kb):
    @app.get("/api/methods")
    def list_methods(left: int = 0, right: int = 0):
        with cat.open() as db:
            db.execute("BEGIN")
            rows = methods(db)
            changes = {}
            if left or right:
                if left not in rows or right not in rows:
                    raise ValueError("Выберите две версии")
                a, b = rows[left], rows[right]
                changes = {k: [a[k], b[k]] for k in a if a[k] != b[k]}
            return {
                "versions": list(rows.values()),
                "accepted": accepted(db),
                "changes": changes,
            }

    @app.post("/api/methods")
    def create(edit: Method):
        with cat.open(True) as db:
            if edit.parent is not None:
                one(
                    db,
                    "SELECT id FROM methods WHERE id=? AND stage=? AND name=?",
                    edit.parent,
                    edit.stage,
                    edit.name,
                )
            return db.execute(
                """INSERT INTO methods(stage,name,parent,author,body)
                VALUES(?,?,?,?,?)""",
                (
                    edit.stage,
                    edit.name,
                    edit.parent,
                    getpass.getuser(),
                    encode(edit.model_dump()),
                ),
            ).lastrowid

    @app.post("/api/methods/{mid}/accept")
    def assign(mid: int, expected: int):
        with cat.open(True) as db:
            stage = one(db, "SELECT stage FROM methods WHERE id=?", mid)["stage"]
            if accepted(db).get(stage, 0) != expected:
                raise ValueError("Стандарт изменился. Обновите список.")
            db.execute(
                "INSERT INTO assignments(method,author) VALUES(?,?)",
                (mid, getpass.getuser()),
            )
            return accepted(db)

    @app.post("/api/runs")
    def begin(task: Start):
        with cat.open(True) as db, kb.open() as kdb:
            selected = accepted(db)
            if task.stage not in selected:
                raise ValueError("Сначала назначьте методику этапа")
            library, hashes = boundary(kdb)
            at = max(hashes)
            procedure = methods(db)[selected[task.stage]]
            snap = {
                "stage": task.stage,
                "methods": selected,
                "library": library,
                "at": at,
                "prefix": hashes[at],
                "parameters": procedure["parameters"]
                | task.parameters.model_dump(exclude_none=True),
            }
            key = digest(snap)
            db.execute(
                "INSERT OR IGNORE INTO snapshots VALUES(?,?)", (key, encode(snap))
            )
            run = uuid4().hex
            db.execute("INSERT INTO runs(id,snapshot) VALUES(?,?)", (run, key))
            return dict(snap, run=run, snapshot=key, method=procedure)

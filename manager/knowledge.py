"""Model-free, revisioned knowledge and disposable vocabulary indexes."""

import csv
import hashlib
import io
import json
import re
import sqlite3
import threading
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from uuid import uuid4

from Scripts.tag_names import canonical_tag

SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE sources(model TEXT PRIMARY KEY, digest TEXT NOT NULL);
CREATE TABLE vocabulary(model TEXT REFERENCES sources ON DELETE CASCADE, external INTEGER,
 name TEXT NOT NULL, category INTEGER, frequency INTEGER, PRIMARY KEY(model,external), UNIQUE(model,name));
CREATE INDEX by_name ON vocabulary(name);
CREATE TABLE revisions(version INTEGER PRIMARY KEY, id TEXT NOT NULL, kind TEXT NOT NULL,
 parent INTEGER REFERENCES revisions, created TEXT DEFAULT CURRENT_TIMESTAMP,
 author TEXT NOT NULL, payload TEXT NOT NULL);
CREATE INDEX history ON revisions(id,version);
CREATE TABLE heads(id TEXT PRIMARY KEY, version INTEGER REFERENCES revisions,
 kind TEXT, name TEXT, UNIQUE(kind,name));
CREATE VIRTUAL TABLE descriptions USING fts5(id UNINDEXED, description);
PRAGMA application_id=1464096307;
PRAGMA user_version=1;
COMMIT;
"""


def key(text):
    return canonical_tag(text).casefold()


def name_of(text):
    if (
        not isinstance(text, str)
        or not text.strip()
        or any(c in text for c in ",\r\n\0")
    ):
        raise ValueError("Укажите одно название тега")
    return key(text)


def get(db, uid, version=None):
    if version is None:
        row = db.execute(
            "SELECT r.* FROM revisions r JOIN heads h USING(id,version) WHERE id=?",
            (uid,),
        ).fetchone()
    else:
        row = db.execute(
            "SELECT * FROM revisions WHERE id=? AND version=?", (uid, version)
        ).fetchone()
    if not row:
        raise ValueError("Версия не найдена")
    return unpack(row)


def unpack(row):
    item = dict(row)
    item.update(json.loads(item.pop("payload")))
    return item


def commit(db, uid, parent, kind, payload, author="local"):
    head = db.execute("SELECT version,kind FROM heads WHERE id=?", (uid,)).fetchone()
    if (head and tuple(head) != (parent, kind)) or (not head and parent is not None):
        raise ValueError("Карточка изменилась. Откройте её заново.")
    name = payload.get("name")
    if (
        name
        and db.execute(
            "SELECT 1 FROM heads WHERE kind=? AND name=? AND id!=?", (kind, name, uid)
        ).fetchone()
    ):
        raise ValueError("Карточка с этим именем уже есть")
    vid = db.execute(
        "INSERT INTO revisions(id,parent,kind,author,payload) VALUES(?,?,?,?,?)",
        (uid, parent, kind, author, json.dumps(payload, ensure_ascii=False)),
    ).lastrowid
    db.execute(
        """INSERT INTO heads VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET
        version=excluded.version,name=excluded.name""",
        (uid, vid, kind, name),
    )
    if kind == "tag":
        db.execute("DELETE FROM descriptions WHERE id=?", (uid,))
        db.execute(
            "INSERT INTO descriptions VALUES(?,?)", (uid, definition(payload) or "")
        )
    return get(db, uid, vid)


def definition(card):
    if card.get("description") is not None:
        return card["description"]
    return (card.get("external") or {}).get("body")


def aliases(card):
    external = card.get("external") or {}
    return set(card["aliases"] + card["former"]) | (
        set(external.get("aliases", [])) - set(card["disabled"])
    )


def cards(db, at=None):
    if at is None:
        rows = db.execute(
            "SELECT r.* FROM revisions r JOIN heads USING(id,version) WHERE r.kind='tag'"
        )
    else:
        rows = db.execute(
            """SELECT * FROM revisions WHERE version IN
            (SELECT max(version) FROM revisions WHERE version<=? AND kind='tag' GROUP BY id)""",
            (at,),
        )
    return {item["name"]: item for item in map(unpack, rows)}


def match_rank(q, name, aka):
    if not q or q == name:
        return 0
    if q in aka:
        return 1
    if name.startswith(q) or any(t.startswith(q) for t in aka):
        return 2
    if q in name or any(q in t for t in aka):
        return 3
    return 4


def save_card(db, edit, *, external=None):
    uid = edit.id or uuid4().hex
    old = get(db, uid) if edit.id else {}
    name = name_of(edit.name)
    former = old.get("former", [])
    if old and old["name"] != name:
        former = sorted((set(former) | {old["name"]}) - {name})
    payload = {
        "name": name,
        "former": former,
        "description": edit.description,
        "internal": edit.internal,
        "external": old.get("external"),
        "examples": old.get("examples", []),
        "wiki": name_of(edit.wiki or old.get("wiki") or name),
    }
    if old.get("external") and payload["wiki"] != old["wiki"]:
        payload["external"] = None
    for field in ("aliases", "implies", "bases", "similar", "disabled"):
        payload[field] = sorted({name_of(t) for t in getattr(edit, field)} - {name})
    if external is not None:
        payload["external"] = external
        return commit(db, uid, edit.version, "tag", payload, "Danbooru")
    return commit(db, uid, edit.version, "tag", payload)


class Knowledge:
    def __init__(self, cat):
        self.cat = cat
        self.file = cat.data / "knowledge.sqlite3"
        self.lock = threading.Lock()
        self.signature = None
        self.models_signature = None
        with self.open() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if not version and not db.execute("SELECT 1 FROM sqlite_master").fetchone():
                db.executescript(SCHEMA)
                db.execute("INSERT INTO metadata VALUES('catalog',?)", (uuid4().hex,))
                db.commit()
            elif (
                version != 1
                or db.execute("PRAGMA application_id").fetchone()[0] != 1464096307
            ):
                raise ValueError("Неизвестная версия knowledge.sqlite3")
            db.commit()
            db.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def open(self, write=False):
        with closing(sqlite3.connect(self.file, timeout=15)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def import_csv(self, model, path):
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        with self.open(True) as db:
            if db.execute(
                "SELECT 1 FROM sources WHERE model=? AND digest=?", (model, digest)
            ).fetchone():
                return False
            rows = []
            ids = set()
            names = set()
            for item in csv.DictReader(
                io.StringIO(data.decode("utf-8-sig")), strict=True
            ):
                tag = name_of(item.get("name"))
                external = int(item.get("tag_id") or "")
                category = int(item.get("category") or "")
                count = int(item.get("count") or "")
                if (
                    category not in (0, 4, 9)
                    or count < 0
                    or tag in names
                    or external in ids
                ):
                    raise ValueError(f"Некорректная запись {tag}")
                names.add(tag)
                ids.add(external)
                rows.append((model, external, tag, category, count))
            if not rows:
                raise ValueError("Пустой словарь")
            db.execute("DELETE FROM sources WHERE model=?", (model,))
            db.execute("INSERT INTO sources VALUES(?,?)", (model, digest))
            db.executemany("INSERT INTO vocabulary VALUES(?,?,?,?,?)", rows)
            return True

    def import_models(self, root):
        errors = []
        for path in sorted(root.rglob("selected_tags.csv")):
            model = path.parent.relative_to(root).as_posix()
            try:
                self.import_csv(model, path)
            except (ValueError, OSError, csv.Error, OverflowError) as exc:
                errors.append(f"{model}: {exc}")
        return errors

    def statistics(self):
        # Compare working heads, not file mtimes (SQLite may use WAL).
        with self.lock, self.cat.open() as db:
            db.execute("BEGIN")
            signature = tuple(
                tuple(r)
                for r in db.execute(
                    "SELECT id,root,head FROM images WHERE present ORDER BY id"
                )
            )
            if signature != self.signature:
                counts = defaultdict(Counter)
                for root, tag, n in db.execute("""SELECT root,tag,count(DISTINCT i.id)
                    FROM images i JOIN tags t ON t.version=i.head
                    WHERE present AND region='' GROUP BY root,tag"""):
                    counts[root][tag] = n
                    counts[0][tag] += n
                self.counts = counts
                self.signature = signature
            return self.counts

    def models(self, db):
        with self.lock:
            signature = tuple(
                tuple(r) for r in db.execute("SELECT * FROM sources ORDER BY model")
            )
            if signature != self.models_signature:
                models = defaultdict(list)
                for row in db.execute("SELECT * FROM vocabulary ORDER BY model"):
                    models[row["name"]].append(dict(row))
                self.vocabulary = models
                self.models_signature = signature
            return self.vocabulary

    def search(self, q="", root=0, source="", page=1, limit=40):
        q = key(q)
        counts = self.statistics()
        local = counts.get(root, {})
        total = counts[0]
        with self.open() as db:
            models = self.models(db)
            known = cards(db)
            words = re.findall(r"[^\W_]+", q)[:16]
            described = set()
            if words:
                expression = " AND ".join(f'"{w}"' for w in words)
                described = {
                    r[0]
                    for r in db.execute(
                        "SELECT id FROM descriptions WHERE descriptions MATCH ?",
                        (expression,),
                    )
                }
            model_names = [
                r[0] for r in db.execute("SELECT model FROM sources ORDER BY model")
            ]
        candidates = set(models) | total.keys() | known.keys()
        if source == "dataset":
            candidates = set(local)
        elif source == "cards":
            candidates = set(known)
        elif source == "models":
            candidates = set(models)
        elif source:
            candidates = {
                n
                for n, entries in models.items()
                if any(e["model"] == source for e in entries)
            }
        ranked = []
        for name in candidates:
            card = known.get(name)
            if q and not card and q not in name:
                continue
            rank = match_rank(q, name, aliases(card) if card else ())
            if rank == 4 and (not card or card["id"] not in described):
                continue
            ranked.append((rank, -local.get(name, 0), -total.get(name, 0), name))
        ranked.sort()
        limit = max(1, min(100, limit))
        start = max(0, page - 1) * limit
        items = []
        for rank, here, count, name in ranked[start : start + limit]:
            card = known.get(name, {})
            items.append(
                {
                    "name": name,
                    "id": card.get("id"),
                    "internal": card.get("internal", False),
                    "models": models.get(name, []),
                    "local": -here,
                    "count": -count,
                    "reason": ("имя", "алиас", "начало", "часть", "описание")[rank],
                }
            )
        return {"items": items, "count": len(ranked), "models": model_names}

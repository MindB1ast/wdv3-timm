"""Compare immutable execution evidence with a single target per request."""

import json

from .catalog import one
from .knowledge import key, unpack
from .methods import Impact, accepted, boundary, digest, encode, methods, valid
from .tag_context import Graph


def rule_scope(kdb, row):
    tags = set(row["tags"])
    if row["descendants"]:
        graph = Graph(kdb, row["version"])
        pending = [graph.resolve(t) for t in tags]
        seen = set()
        while pending:
            name = pending.pop()
            if name not in seen:
                seen.add(name)
                pending.extend(graph.children[name])
        tags.update(seen)
    return {"tags": sorted(tags), "stage": row["task"], "source": ""}


def changes(db, kdb, library):
    configured = {
        r["revision"]: r
        for r in db.execute("SELECT * FROM impacts WHERE library=?", (library,))
    }
    rows = {}
    for r in kdb.execute("SELECT * FROM revisions ORDER BY version"):
        item = unpack(r)
        vid = item["version"]
        setting = configured.get(vid)
        fingerprint = digest(dict(r))
        default = Impact().model_dump()
        if item["kind"] == "rule":
            default.update(rule_scope(kdb, item))
        impact = (
            json.loads(setting["body"])
            if setting and setting["digest"] == fingerprint
            else default
        )
        selectors = [impact]
        if item["parent"] in rows:
            previous = rows[item["parent"]]
            if (
                previous["impact"]["mode"] == "semantic"
                and previous["impact"] != Impact(mode="semantic").model_dump()
            ):
                selectors.append(previous["impact"])
        if item["kind"] == "rule":
            selectors.append(default)
            if item["parent"] in rows:
                selectors.append(rows[item["parent"]]["default"])
        rows[vid] = {
            "revision": vid,
            "uid": item["id"],
            "digest": fingerprint,
            "label": item.get("name") or item.get("text", "")[:160],
            "impact": impact,
            "selectors": selectors,
            "default": default,
        }
    return rows


def configure(app, cat, kb):
    @app.get("/api/impacts")
    def list_changes():
        with cat.open() as db, kb.open() as kdb:
            library, _ = boundary(kdb)
            return {
                "library": library,
                "changes": list(reversed(changes(db, kdb, library).values())),
            }

    @app.post("/api/impacts/{revision}")
    def classify(revision: int, library: str, expected: str, edit: Impact):
        with cat.open(True) as db, kb.open() as kdb:
            row = one(kdb, "SELECT * FROM revisions WHERE version=?", revision)
            if library != boundary(kdb)[0] or expected != digest(row):
                raise ValueError("Библиотека изменилась")
            db.execute(
                "INSERT OR REPLACE INTO impacts VALUES(?,?,?,?)",
                (library, revision, expected, encode(edit.model_dump())),
            )
            return edit


def path_to_root(rows, mid):
    result = []
    while mid:
        result.append(mid)
        mid = rows[mid]["parent"]
    return result


def method_changes(rows, old, new):
    a, b = path_to_root(rows, old), path_to_root(rows, new)
    while a and b and a[-1] == b[-1]:
        a.pop()
        b.pop()
    return [
        rows[n]["impact"] for n in a + b if rows[n]["impact"]["mode"] != "editorial"
    ]


def matches(selector, stage, source, tags):
    if selector["stage"] and stage not in ("txt", "edit", selector["stage"]):
        return False
    if selector["source"] and selector["source"] != source:
        return False
    return not selector["tags"] or bool(tags.intersection(map(key, selector["tags"])))


class Assessment:
    def __init__(self, db, kdb):
        self.db = db
        self.library, self.hashes = boundary(kdb)
        self.changes = changes(db, kdb, self.library)
        self.methods = methods(db)
        self.accepted = accepted(db)
        self.uncertain = [
            n for n, c in self.changes.items() if c["impact"]["mode"] == "unknown"
        ]
        self.cache = {}

    def evaluate(self, fid):
        if fid in self.cache:
            return self.cache[fid]
        db = self.db
        fact = one(
            db,
            """SELECT f.*,s.body FROM facts f LEFT JOIN runs r ON f.run=r.id
            LEFT JOIN snapshots s ON s.hash=r.snapshot WHERE f.id=?""",
            fid,
        )
        details = json.loads(fact["details"])
        stage, scope = fact["stage"], fact["scope"]
        snap = json.loads(fact["body"]) if fact["body"] else None
        reasons = []

        def reason(status, why, **extra):
            reasons.append(
                {
                    "fact": fid,
                    "stage": stage,
                    "scope": scope,
                    "status": status,
                    "why": why,
                    **extra,
                }
            )

        inputs = [
            self.evaluate(r[0])
            for r in db.execute("SELECT source FROM inputs WHERE fact=?", (fid,))
        ]
        for inp in inputs:
            for entry in inp["reasons"]:
                reason(
                    "unknown" if entry["status"] == "unknown" else "review",
                    "Зависимость: " + entry["why"],
                    source_fact=entry.get("source_fact", entry["fact"]),
                    change=entry.get("change"),
                )
        tags = {key(t) for t in details.get("before", [])}
        if self.changes or snap:
            tags.update(
                r[0]
                for r in db.execute(
                    "SELECT tag FROM tags WHERE version=? AND region=?",
                    (fact["version"], scope),
                )
            )
            for inp in inputs:
                tags.update(inp["tags"])
        source = details["source"]
        if snap and not valid(snap, self.library, self.hashes):
            reason("unknown", "Историческая библиотека недоступна")
            snap = None
        if not snap:
            reason("unknown", "Методика не зафиксирована")
        else:
            old = snap["methods"][stage]
            new = self.accepted.get(stage)
            if not new:
                reason("unknown", "Нет принятой методики")
            elif old != new:
                for selector in method_changes(self.methods, old, new):
                    if selector["mode"] == "unknown":
                        reason(
                            "unknown",
                            "Охват изменения не определён",
                            change=f"{old} → {new}",
                        )
                    elif matches(selector, stage, source, tags):
                        reason("different", "Смена методики", change=f"{old} → {new}")
                    elif not tags and selector["tags"]:
                        reason(
                            "unknown",
                            "Недостаточно тегов для проверки",
                            change=f"{old} → {new}",
                        )
            declared = details["declared"]
            if not declared["models"] or not declared["tools"]:
                reason("unknown", "Исполнитель не указал модели или инструменты")
        at = snap["at"] if snap else 0
        used = {
            self.changes[r[0]]["uid"]: r[0]
            for r in db.execute(
                "SELECT revision FROM consulted WHERE fact=? AND revision>0", (fid,)
            )
            if snap and r[0] in self.changes
        }
        for vid, c in self.changes.items():
            if vid <= at or c["impact"]["mode"] == "editorial":
                continue
            direct = c["uid"] in used
            if c["impact"]["mode"] == "unknown":
                if direct:
                    reason(
                        "unknown",
                        "Изменена использованная запись; влияние не определено",
                        change=vid,
                    )
                continue
            if direct:
                reason(
                    "different",
                    "Изменена использованная запись",
                    change=f"{used[c['uid']]} → {vid}",
                )
            elif any(matches(s, stage, source, tags) for s in c["selectors"]):
                matched = sorted(
                    {
                        key(t)
                        for s in c["selectors"]
                        if matches(s, stage, source, tags)
                        for t in s["tags"]
                        if key(t) in tags
                    }
                )
                reason(
                    "review",
                    "Совпадение области проверки: "
                    + c["label"]
                    + (" · " + ", ".join(matched) if matched else ""),
                    change=vid,
                )
            elif not tags and any(s["tags"] for s in c["selectors"]):
                reason("unknown", "Недостаточно тегов для проверки", change=vid)
        self.cache[fid] = {"tags": tags, "reasons": reasons}
        return self.cache[fid]

    def report(self, ids, version):
        reasons = {encode(r): r for fid in ids for r in self.evaluate(fid)["reasons"]}
        # A regional edit can supersede an explicit input of a shared final fact.
        # Never compare a fact to its own earlier processing stage in the same scope.
        for r in self.db.execute(
            """SELECT f.id,f.stage,f.scope,src.id AS previous,b.fact AS replacement
                FROM bindings b JOIN facts src ON src.scope=b.scope
                JOIN inputs i ON i.source=src.id JOIN facts f ON f.id=i.fact
                JOIN bindings active ON active.fact=f.id AND active.version=b.version
                WHERE b.version=? AND src.id!=b.fact AND f.scope!=src.scope""",
            (version,),
        ):
            if r["id"] in ids:
                reason = {
                    "fact": r["id"],
                    "scope": r["scope"],
                    "stage": r["stage"],
                    "status": "review",
                    "why": "Изменился входной результат",
                    "change": f"{r['previous']} → {r['replacement']}",
                }
                reasons[encode(reason)] = reason
        statuses = {r["status"] for r in reasons.values()}
        if not ids:
            statuses.add("unknown")
        status = next(
            (s for s in ("different", "review", "unknown") if s in statuses), "current"
        )
        return {
            "status": status,
            "complete": "unknown" not in statuses,
            "reasons": list(reasons.values()),
            "unclassified": self.uncertain,
            "target": {
                "methods": self.accepted,
                "at": max(self.hashes),
                "library": self.library,
            },
        }

    def filter(self, rows, status, page):
        matched = []
        for row in rows:
            ids = [
                r[0]
                for r in self.db.execute(
                    "SELECT fact FROM bindings WHERE version=?", (row["head"],)
                )
            ]
            summary = self.report(ids, row["head"])
            if status in ("all", summary["status"]):
                matched.append(
                    dict(row, status=summary["status"], complete=summary["complete"])
                )
        offset = max(0, page - 1) * 48
        return {
            "count": len(matched),
            "items": matched[offset : offset + 48],
            "unclassified": self.uncertain,
        }

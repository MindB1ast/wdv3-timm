"""Use one global revision boundary to reproduce a graph and its instructions."""

import json
import sqlite3
from collections import defaultdict
from io import BytesIO
from uuid import uuid4

from PIL import Image

from .catalog import frame, oriented
from .gallery import check_image
from .history import state_for
from .knowledge import aliases, cards, commit, definition, get, key, name_of, unpack


def revise(db, uid, version, author, **updates):
    row = db.execute(
        "SELECT payload FROM revisions WHERE id=? AND version=? AND kind='tag'",
        (uid, version),
    ).fetchone()
    if not row:
        raise ValueError("Карточка не найдена")
    return commit(db, uid, version, "tag", json.loads(row[0]) | updates, author)


def save_instruction(db, edit):
    if not edit.text.strip() or not edit.tags:
        raise ValueError("Нужны инструкция и теги")
    return commit(
        db,
        edit.id or uuid4().hex,
        edit.version,
        "rule",
        {
            "tags": sorted({name_of(t) for t in edit.tags}),
            "text": edit.text,
            "descendants": edit.descendants,
            "task": edit.task,
        },
    )


class Graph:
    def __init__(self, db, at=None):
        self.at = (
            at
            if at is not None
            else db.execute(
                "SELECT coalesce(max(version),0) FROM revisions"
            ).fetchone()[0]
        )
        self.cards = cards(db, self.at)
        self.by_alias = defaultdict(set)
        self.edges = defaultdict(set)
        self.children = defaultdict(set)
        self.rules = [
            unpack(r)
            for r in db.execute(
                """SELECT * FROM revisions WHERE version IN
            (SELECT max(version) FROM revisions WHERE kind='rule' AND version<=? GROUP BY id)""",
                (self.at,),
            )
        ]
        for name, card in self.cards.items():
            for alias in aliases(card):
                self.by_alias[alias].add(name)
        for name, card in self.cards.items():
            for field in ("implies", "bases"):
                for parent in card[field]:
                    self.edge(name, parent, field, card, "local")
            external = card["external"] or {}
            for parent in external.get("implies", []):
                self.edge(name, parent, "implies", card, "danbooru")
            for child in external.get("children", []):
                self.edge(child, name, "implies", card, "danbooru")

    def resolve(self, name):
        choices = self.by_alias.get(name, set())
        return (
            next(iter(choices))
            if name not in self.cards and len(choices) == 1
            else name
        )

    def edge(self, child, parent, kind, card, origin):
        child, parent = self.resolve(child), self.resolve(parent)
        if origin == "danbooru" and (
            parent in self.cards.get(child, {}).get("disabled", [])
            or child in self.cards.get(parent, {}).get("disabled", [])
        ):
            return
        if child != parent:
            self.edges[child].add((parent, kind, origin, card["version"]))
            self.children[parent].add(child)

    def details(self, name):
        visited = {}
        pending = [name]
        while pending:
            child = pending.pop()
            if child not in visited:
                visited[child] = sorted(self.edges[child])
                pending.extend(p for p, *_ in visited[child])
        instructions = []
        for rule in self.rules:
            matched = {self.resolve(t) for t in rule["tags"]} & (
                visited.keys() if rule["descendants"] else {name}
            )
            if matched:
                instructions.append(dict(rule, matched=sorted(matched)))
        return {
            "at": self.at,
            "parents": visited[name],
            "paths": visited,
            "children": sorted(self.children[name]),
            "instructions": instructions,
        }


def context(kb, q, task="tag", area=None, uid=None, at=None):
    """Only unambiguous exact matches are evidence; other hits are suggestions."""
    result = {"task": task, "area": area, "q": q, "status": "no_match"}
    try:
        with kb.open() as db:
            graph = Graph(db, at)
            result["at"] = graph.at
            name = key(q)
            matches = graph.by_alias.get(name, set()) | (
                {name} if name in graph.cards else set()
            )
            if uid:
                matches = {n for n, c in graph.cards.items() if c["id"] == uid}
            if len(matches) == 1:
                target = next(iter(matches))
                card = graph.cards[target]
                details = graph.details(target)
                meaning = definition(card)
                useful = (
                    meaning
                    or details["instructions"]
                    or details["parents"]
                    or details["children"]
                    or card["examples"]
                    or card["similar"]
                )
                if meaning or task != "definition" and useful:
                    return dict(
                        result,
                        **details,
                        status="found",
                        card=card,
                        definition=meaning,
                        reason="id" if uid else "name" if name == target else "alias",
                        definition_source="local"
                        if card["description"] is not None
                        else "danbooru"
                        if meaning
                        else None,
                    )
            result["candidates"] = sorted(matches)
        if not matches and not uid and at is None and name:
            result["candidates"] = [r["name"] for r in kb.search(q, limit=10)["items"]]
        return result
    except (OSError, sqlite3.Error, ValueError) as exc:
        return dict(result, status="error", detail=str(exc))


def reference(cat, db, image, version, region):
    with cat.open() as catalog:
        row = frame(catalog, image)
        state = state_for(catalog, image, version)
    path = check_image(row)
    box = None
    snapshot = None
    if region:
        if region not in state.get("regions", {}):
            raise ValueError("Область отсутствует в этой версии")
        snapshot = state["record"]["snapshot_id"]
        box = state["regions"][region]["bbox"]
    catalog_id = db.execute(
        "SELECT value FROM metadata WHERE key='catalog'"
    ).fetchone()[0]
    return {
        "catalog": catalog_id,
        "image": image,
        "path": str(path),
        "digest": row["digest"],
        "version": version,
        "region": region,
        "snapshot": snapshot,
        "bbox": box,
    }


def preview(cat, db, uid, version, index):
    card = get(db, uid, version)
    if card["kind"] != "tag" or not 0 <= index < len(card["examples"]):
        raise ValueError("Нет примера")
    example = card["examples"][index]
    ref = reference(cat, db, example["image"], example["version"], example["region"])
    if any(example[k] != v for k, v in ref.items()):
        raise ValueError("Пример недоступен")
    with Image.open(ref["path"]) as raw:
        im = oriented(raw)
        if ref["bbox"]:
            im = im.crop(ref["bbox"])
        im.thumbnail((400, 400))
        out = BytesIO()
        im.convert("RGB").save(out, "JPEG")
        return out.getvalue()

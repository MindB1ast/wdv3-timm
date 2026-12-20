"""Bounded public Danbooru lookups for a pinned research attempt."""

import re
from datetime import UTC, datetime
from io import BytesIO
from typing import Literal
from urllib.parse import quote

import httpx
from fastapi import Response
from PIL import Image
from pydantic import BaseModel, Field

from . import danbooru
from .catalog import one
from .knowledge import aliases, cards, name_of, save_card
from .methods import encode, snapshot
from .tag_context import revise


class Lookup(BaseModel):
    run: str
    mode: Literal[
        "names",
        "wiki",
        "aliases",
        "children",
        "parents",
        "posts",
        "example",
        "remember",
    ]
    query: str = Field(min_length=1, max_length=150)
    page: int = Field(default=1, ge=1, le=20)


def reserve(cat, lookup, path):
    with cat.open(True) as db:
        run = lookup.run
        if snapshot(db, run)["stage"] != "tag_discovery":
            raise ValueError("Нужен запуск tag_discovery")
        age = one(
            db, "SELECT unixepoch()-unixepoch(created) AS age FROM runs WHERE id=?", run
        )["age"]
        count, examples = db.execute(
            """SELECT count(*),sum(json_extract(query,'$.preview')=1)
            FROM observations WHERE run=? AND json_extract(query,'$.service')='danbooru'""",
            (run,),
        ).fetchone()
        preview = path.startswith("https://cdn.donmai.us/")
        if age >= 180 or count >= 16 or (preview and (examples or 0) >= 3):
            raise ValueError("limit: исчерпан бюджет Danbooru")
        query = lookup.model_dump() | {
            "service": "danbooru",
            "path": path,
            "preview": preview,
        }
        return db.execute(
            "INSERT INTO observations(run,query,response) VALUES(?,?,?)",
            (run, encode(query), '{"status":"requested"}'),
        ).lastrowid


def remember(kb, name, fetch):
    rows = fetch(
        "/tags.json", {"search[name]": name, "only": "name,is_deprecated,post_count"}
    )
    if not any(
        r["name"] == name and not r["is_deprecated"] and r["post_count"] > 0
        for r in rows
    ):
        raise ValueError("Нет действующего точного тега")
    data = danbooru.download(name, fetch)
    if not (data["body"] or "").strip() or data["alias_of"]:
        raise ValueError("Нет определения Wiki или имя является алиасом")
    with kb.open(True) as db:
        from .library import Card

        matches = [
            c for c in cards(db).values() if name in {c["name"], c["wiki"], *aliases(c)}
        ]
        if len(matches) > 1 or (
            matches and (matches[0]["internal"] or matches[0]["wiki"] != name)
        ):
            raise ValueError("Требуется ручная привязка Wiki")
        if not matches:
            card = save_card(
                db,
                Card(name=name),
                external=data | {"checked": datetime.now(UTC).isoformat()},
            )
        else:
            card = matches[0]
        if (card.get("external") or {}).get("digest") != data["digest"]:
            card = revise(
                db,
                card["id"],
                card["version"],
                "Danbooru",
                external=data | {"checked": datetime.now(UTC).isoformat()},
            )
        return {
            "id": card["id"],
            "version": card["version"],
            "source": data["url"],
            "updated": data["updated"],
        }


def search(lookup, fetch, kb):
    mode = lookup.mode
    name = name_of(lookup.query)
    if mode == "remember":
        return remember(kb, name, fetch)
    if mode == "wiki":
        path = f"/wiki_pages/{quote(name, safe='')}.json"
        wiki = fetch(path, {"only": "title,body,updated_at"})
        if wiki and wiki["title"] != name:
            raise ValueError("Неожиданное имя Wiki")
        return {"source": danbooru.BASE + path, "wiki": wiki}
    params = {"limit": 12, "page": lookup.page}
    if mode == "names":
        path = "/tags.json"
        params.update(
            {
                "search[name_matches]": f"*{name}*",
                "search[order]": "count",
                "only": "name,post_count,is_deprecated",
            }
        )
    elif mode in ("aliases", "children", "parents"):
        path = "/tag_aliases.json" if mode == "aliases" else "/tag_implications.json"
        field = "antecedent_name" if mode == "parents" else "consequent_name"
        params.update(
            {
                f"search[{field}]": name,
                "search[status]": "active",
                "only": "antecedent_name,consequent_name",
            }
        )
    else:
        path = "/posts.json"
        if mode == "example":
            if not lookup.query.isdecimal():
                raise ValueError("Нужен ID поста")
            path = f"/posts/{int(lookup.query)}.json"
            row = fetch(path, {"only": "id,md5,rating"})
            md5 = row.get("md5") or ""
            if row["rating"] != "g" or not re.fullmatch("[0-9a-f]{32}", md5):
                raise ValueError("Нет общедоступного примера rating:g")
            return fetch(
                f"https://cdn.donmai.us/180x180/{md5[:2]}/{md5[2:4]}/{md5}.jpg"
            )
        tags = lookup.query.split()
        if len(tags) > 2 or any(":" in t for t in tags):
            raise ValueError("Один или два тега без метатегов")
        params.update(
            tags=" ".join(tags) + " rating:g", only="id,rating,tag_string_general"
        )
    rows = fetch(path, params)
    if not isinstance(rows, list):
        raise TypeError("Ожидался список результатов Danbooru")
    return {
        "source": str(httpx.URL(danbooru.BASE + path, params=params)),
        "items": rows,
    }


def discovery(app, cat, kb):
    @app.post("/api/discovery")
    def lookup_remote(lookup: Lookup):
        with httpx.Client(
            base_url=danbooru.BASE,
            timeout=10,
            headers={"User-Agent": "WDV3-Dataset-Manager/1.0"},
        ) as client:

            def download(path, params):
                if path.startswith("https://cdn.donmai.us/"):
                    response = client.get(path).raise_for_status()
                    with Image.open(
                        BytesIO(response.content), formats=["JPEG"]
                    ) as image:
                        if image.width > 1024 or image.height > 1024:
                            raise ValueError("Превышен размер миниатюры")
                        image.verify()
                    return Response(response.content, media_type="image/jpeg")
                return danbooru.request(client, path, params)

            def fetch(path, params=None):
                oid = reserve(cat, lookup, path)
                receipt = {"status": "error"}
                try:
                    value = download(path, params)
                    receipt = {
                        "status": "received",
                        "data": value if not isinstance(value, Response) else path,
                    }
                    return value
                finally:
                    with cat.open(True) as db:
                        db.execute(
                            "UPDATE observations SET response=? WHERE id=?",
                            (encode(receipt), oid),
                        )

            try:
                return search(lookup, fetch, kb)
            except (httpx.HTTPError, OSError, KeyError, TypeError) as exc:
                raise ValueError(f"Danbooru: {exc}") from exc

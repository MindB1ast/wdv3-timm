"""Explicit, atomic refresh of one tag. Only the public tag name leaves the app."""

import hashlib
import json
import threading
import time
from datetime import UTC, datetime
from urllib.parse import quote

import httpx

from .knowledge import get, name_of
from .tag_context import revise

BASE = "https://danbooru.donmai.us"
LIMIT = 100
_gate = threading.Lock()
_next = 0.0


def request(client, path, params=None):
    global _next
    with _gate:
        time.sleep(max(0, _next - time.monotonic()))
        _next = time.monotonic() + 0.55
    response = client.get(path, params=params)
    if response.status_code == 404 and path.startswith("/wiki_pages/"):
        return None
    response.raise_for_status()
    return response.json()


def related(fetch, endpoint, name, field):
    opposite = "consequent_name" if field == "antecedent_name" else "antecedent_name"
    found = set()
    for page in range(1, 101):
        rows = fetch(
            f"/{endpoint}.json",
            {
                f"search[{field}]": name,
                "search[status]": "active",
                "limit": LIMIT,
                "page": page,
            },
        )
        if not isinstance(rows, list):
            raise TypeError("Ожидался список связей")
        for r in rows:
            if (
                not isinstance(r, dict)
                or r.get(field) != name
                or r.get("status") != "active"
            ):
                raise ValueError("Неожиданный ответ по связям")
            found.add(name_of(r.get(opposite)))
        if len(rows) < LIMIT:
            return sorted(found)
    raise ValueError("Получены не все страницы связей")


def download(name, fetch):
    title = quote(name, safe="")
    wiki = fetch(f"/wiki_pages/{title}.json")
    if wiki is not None and (
        not isinstance(wiki, dict)
        or wiki.get("title") != name
        or not isinstance(wiki.get("body"), str)
    ):
        raise ValueError("Неожиданный ответ Wiki")
    wiki = wiki or {}
    data = {
        "name": name,
        "url": f"{BASE}/wiki_pages/{title}",
        "body": wiki.get("body"),
        "id": wiki.get("id"),
        "updated": wiki.get("updated_at"),
    }
    for endpoint, field in [
        ("tag_aliases", "aliases"),
        ("tag_implications", "children"),
    ]:
        data[field] = related(fetch, endpoint, name, "consequent_name")
    data["implies"] = related(fetch, "tag_implications", name, "antecedent_name")
    data["alias_of"] = related(fetch, "tag_aliases", name, "antecedent_name")
    data["digest"] = hashlib.sha256(
        json.dumps(data, sort_keys=True).encode()
    ).hexdigest()
    return data


def sync(kb, uid, version, fetch=None):
    with kb.open() as db:
        card = get(db, uid, version)
        if card["kind"] != "tag":
            raise ValueError("Ожидалась карточка тега")
    try:
        if fetch:
            data = download(card["wiki"], fetch)
        else:
            with httpx.Client(
                base_url=BASE,
                timeout=12,
                headers={"User-Agent": "WDV3-Dataset-Manager/1.0"},
            ) as client:
                data = download(
                    card["wiki"],
                    lambda path, params=None: request(client, path, params),
                )
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        raise ValueError(f"Danbooru: данные не обновлены. {exc}") from exc
    checked = datetime.now(UTC).isoformat()
    with kb.open(True) as db:
        if get(db, uid)["version"] != version:
            raise ValueError("Карточка изменилась во время загрузки")
        if (card.get("external") or {}).get("digest") != data["digest"]:
            card = revise(
                db, uid, version, "Danbooru", external=dict(data, checked=checked)
            )
        db.execute(
            "INSERT OR REPLACE INTO metadata VALUES(?,?)",
            (f"checked:{card['version']}", checked),
        )
        return card

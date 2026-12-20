"""Operator-only inventory. Never print HTTP payloads, filenames or exceptions."""
import base64
import hashlib
import http.client
import json
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

USER = 959816
HOME = Path.home() / "Downloads"
SOURCE = HOME / "WDV3-Danbooru-959816"
ROOT = HOME / "WDV3-Cohort-959816-v1"
TEMP = Path(os.environ["TEMP"]) / "opencode" if "TEMP" in os.environ else None
DOT = "dot-research-af-preflight-20261218"
FIELDS = ("id", "uploader_id", "created_at", "updated_at", "rating", "is_deleted",
          "parent_id", "tag_string_general", "md5", "file_ext", "file_url")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, sort_keys=True, ensure_ascii=False), "utf-8")
    for attempt in range(6):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.1)


def inventory(versions, local, facts=None):
    first = {}
    ids = set()
    for row in versions:
        pid = row["post_id"]
        ids.add(pid)
        if row["version"] == 1 and row["updater_id"] == USER:
            if pid in first:
                raise ValueError
            first[pid] = row
    old = {r["id"]: r for r in local}
    if len(old) != len(local) or set(old) != ids:
        raise ValueError
    if facts is not None:
        expected = {r["post"]: r["user_first"] for r in facts}
        if (len(expected) != len(facts) or set(expected) != ids or
                any(flag is not (i in first) for i, flag in expected.items())):
            raise ValueError
    counts = Counter("deleted" if old[i]["is_deleted"] else
                     "general" if old[i]["rating"] == "g" else "other" for i in first)
    return {"first": first, "local": old, "edits_only": sorted(ids - first.keys()),
            "counts": dict(counts, revisions=len(versions), posts=len(ids),
                           first=len(first), edits_only=len(ids)-len(first))}


def decoded(response):
    if response.status != 200 or response.getheader("Content-Type", "").split(";")[0] != "application/json":
        raise ValueError
    return json.loads(response.read(8 << 20))


def api(path, authorization=None):
    time.sleep(1.1)
    headers = {"User-Agent": "WDV3-cohort/1.0", "Accept": "application/json"}
    if authorization:
        headers["Authorization"] = authorization
    conn = http.client.HTTPSConnection("danbooru.donmai.us", timeout=30)
    try:
        conn.request("GET", path, headers=headers)
        return decoded(conn.getresponse())
    finally:
        conn.close()


def login():
    user = api(f"/users/{USER}.json")
    if user["id"] != USER or not re.fullmatch(r"[^:\s]+", user["name"]):
        raise ValueError
    key = (HOME / "tok/danbooru_read.txt").read_text("utf-8-sig").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
        raise ValueError
    auth = "Basic " + base64.b64encode((user["name"] + ":" + key).encode()).decode()
    if api("/profile.json", auth)["id"] != USER:
        raise ValueError
    return auth


def classify(row):
    if not row or not set(FIELDS[:8]) <= row.keys() or type(row["is_deleted"]) != bool:
        return "incomplete"
    try:
        created, updated = (datetime.fromisoformat(row[k]) for k in ("created_at", "updated_at"))
        if not created.tzinfo or not updated.tzinfo or created > updated:
            return "incomplete"
    except (TypeError, ValueError):
        return "incomplete"
    if type(row["uploader_id"]) != int or row["rating"] not in ("g", "s", "q", "e"):
        return "incomplete"
    if row["uploader_id"] != USER:
        return "other_uploader"
    if row["is_deleted"]:
        return "deleted"
    if row["rating"] != "g":
        return "other_rating"
    if not all(row.get(k) for k in FIELDS[7:]):
        return "incomplete"
    return "candidate"


def reconcile(inv, rows):
    current = {r["id"]: r for r in rows}
    reasons = {i: classify(current.get(i)) for i in inv["first"]}
    counts = Counter(reasons.values())
    if len(rows) != len(current):
        raise ValueError
    changes = Counter()
    for i in inv["edits_only"]:
        uploader = current.get(i, {}).get("uploader_id")
        if type(uploader) is not int or uploader <= 0 or uploader == USER:
            changes["unresolved_first"] += 1
    for i, status in reasons.items():
        if status != "incomplete":
            first = inv["first"][i]
            if first.get("updated_at") and first["updated_at"][:10] != current[i]["created_at"][:10]:
                changes["first_date"] += 1
            for key in ("rating", "is_deleted", "tag_string_general"):
                if current[i][key] != inv["local"][i][key]:
                    changes[key] += 1
    return dict(current=current, reasons=reasons, counts=dict(counts),
                changes=dict(changes), complete=not counts["incomplete"] and
                not changes["first_date"] and not changes["unresolved_first"])


def check_extra(extra):
    files = extra["files"]
    rows = extra["rows"]
    if (extra.get("source") != "local-shinobu" or len(files) != 2 or len(set(files)) != 2
            or not {r["md5"] for r in rows} <= set(files)
            or len({r["id"] for r in rows}) != len(rows)
            or any(type(r.get("id")) is not int or r["id"] <= 0 or "parent_id" not in r for r in rows)):
        raise ValueError("unresolved prior links")


def local_sources():
    copies = {}
    for suffix in ("", "-bounded"):
        folder = TEMP / ("wdv3-optimizer-pilot-20261218" + suffix)
        manifest = read(folder / "inputs.json")
        if [r["id"] for r in manifest["frames"]] != ["target.jpg", "reserve.jpg"]:
            raise ValueError
        for src, frame in zip(manifest["sources"], manifest["frames"], strict=True):
            original = Path(src).resolve(strict=True)
            copy = folder / "frames" / frame["id"]
            if "shinobu" not in {p.lower() for p in original.parts}:
                raise ValueError
            for path in (original, copy):
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != frame["image_sha256"]:
                        raise ValueError
            if copies.setdefault(frame["id"], (original, frame)) != (original, frame):
                raise ValueError
    return list(copies.values())


def local_links():
    files = []
    for path, _ in local_sources():
        with path.open("rb") as stream:
            files.append(hashlib.file_digest(stream, "md5").hexdigest())
    old = ROOT / "prior-extra.json"
    previous = read(old) if old.exists() else dict(files=files, rows=[])
    if sorted(previous["files"]) != sorted(files) or previous.get("source", "local-shinobu") != "local-shinobu":
        raise ValueError
    evidence = dict(source="local-shinobu", files=sorted(files), rows=previous["rows"])
    check_extra(evidence)
    return evidence


def validate_links(rows, previous, history, ancestors, extra):
    check_extra(extra)
    current = {r["id"]: r for r in rows}
    if len(current) != len(rows) or len(previous) != 12 or set(previous) != set(history):
        raise ValueError
    for i in previous:
        r = current.get(i, {})
        if not set(FIELDS) <= r.keys() or r["md5"] != history[i] or not r.get("at"):
            raise ValueError
    identities = {}
    external = {r["id"] for r in ancestors}
    if len(external) != len(ancestors) or external.intersection(current):
        raise ValueError
    for r in rows + ancestors + extra["rows"]:
        if "id" not in r or "parent_id" not in r:
            raise ValueError
        md5 = r.get("md5")
        identity = md5, r["parent_id"]
        if ((md5 is not None or r["id"] not in external) and not re.fullmatch("[0-9a-f]{32}", md5 or "")):
            raise ValueError
        if (type(r["id"]) != int or r["id"] <= 0
                or (r["parent_id"] is not None and (type(r["parent_id"]) != int or r["parent_id"] <= 0))
                or identities.setdefault(r["id"], identity) != identity):
            raise ValueError
    reached = set()
    for node in current.keys() | {r["id"] for r in extra["rows"]}:
        chain = set()
        while node is not None and node not in reached:
            if node in chain or node not in identities:
                raise ValueError
            chain.add(node)
            node = identities[node][1]
        reached.update(chain)
    if reached != identities.keys():
        raise ValueError


def historical_posts():
    known = [r["post"] for r in read(SOURCE / "reference.json")]
    accepted = read(TEMP / DOT / "manifest.json")["accepted"]
    if len(known) != 4 or len(accepted) != 8:
        raise ValueError
    known.extend(r["post_id"] for r in accepted)
    seen = set()
    posts = {}
    for r in read(SOURCE / "posts.json"):
        if r["id"] in seen:
            raise ValueError
        seen.add(r["id"])
        if r["id"] in known:
            posts[r["id"]] = r["md5"]
    if len(posts) != 12 or any(posts[r["post_id"]] != r["md5"] for r in accepted):
        raise ValueError
    return posts


def parent_facts(rows):
    seen = set()
    facts = []
    for row in rows:
        if (type(row.get("id")) != int or row["id"] <= 0 or row["id"] in seen or
                "parent_id" not in row or (row["parent_id"] is not None and
                (type(row["parent_id"]) != int or row["parent_id"] <= 0))):
            raise ValueError
        seen.add(row["id"])
        md5 = row.get("md5")
        if md5 is not None and not re.fullmatch("[0-9a-f]{32}", md5):
            raise ValueError
        facts.append(dict(id=row["id"], parent_id=row["parent_id"], md5=md5))
    return sorted(facts, key=lambda x: x["id"])


def verify_parent_receipt(receipt, raw):
    expected = parent_facts(json.loads(raw)["rows"])
    if (receipt["complete"] is not True or receipt["snapshot_sha256"] != hashlib.sha256(raw).hexdigest()
            or receipt["fields"] != "id,parent_id,md5" or parent_facts(receipt["rows"]) != expected
            or datetime.fromisoformat(receipt["at"]).tzinfo is None):
        raise ValueError


def require_parent_receipt():
    receipts = sorted((ROOT / "parent-checks").glob("*.json"))
    if not receipts:
        raise ValueError
    verify_parent_receipt(read(receipts[-1]), (ROOT / "ancestors-v3.json").read_bytes())
    return receipts[-1]


def repeat_parents():
    """Write a new attempt before GET so failed retries invalidate older success."""
    directory = ROOT / "parent-checks"
    directory.mkdir(exist_ok=True)
    started = datetime.now(timezone.utc)
    path = directory / started.strftime("%Y%m%dT%H%M%S%fZ.json")
    receipt = dict(at=started.isoformat(), complete=False, fields="id,parent_id,md5", rows=[])
    with path.open("x", encoding="utf-8") as out:
        json.dump(receipt, out)
    raw = (ROOT / "ancestors-v3.json").read_bytes()
    receipt["snapshot_sha256"] = hashlib.sha256(raw).hexdigest()
    expected = parent_facts(json.loads(raw)["rows"])
    state = read(ROOT / "inventory-api-v3.json")
    validate_links(list(state["current"].values()), state["previous"], historical_posts(),
                   expected, local_links())
    auth = login()
    for start in range(0, len(expected), 50):
        batch = expected[start:start+50]
        query = urlencode(dict(tags="status:any id:" + ",".join(str(r["id"]) for r in batch),
                               only=receipt["fields"], limit=50))
        page = parent_facts(api("/posts.json?" + query, auth))
        if page != batch:
            raise ValueError
        receipt["rows"].extend(page)
    receipt.update(complete=True, at=now())
    verify_parent_receipt(receipt, (ROOT / "ancestors-v3.json").read_bytes())
    save(path, receipt)
    print("verified parents", len(expected), "missing MD5 unchanged",
          sum(r["md5"] is None for r in expected), "at", receipt["at"])


def prior_links(auth, rows):
    evidence = local_links()
    posts = rows + evidence["rows"]

    ids = {p["id"] for p in posts}
    ancestors = []
    while missing := {r["parent_id"] for r in posts if r["parent_id"]} - ids:
        posts = []
        for start in range(0, len(missing), 50):
            batch = sorted(missing)[start:start+50]
            query = urlencode(dict(tags="status:any id:" + ",".join(map(str, batch)),
                                   only="id,parent_id,md5", limit=50))
            page = api("/posts.json?" + query, auth)
            if len(page) != len(batch) or {r["id"] for r in page} != set(batch):
                raise ValueError
            posts.extend(page)
        ancestors.extend(posts)
        ids.update(missing)
    history = historical_posts()
    validate_links(rows, list(history), history, ancestors, evidence)
    save(ROOT / "prior-local-v3.json", evidence)
    save(ROOT / "ancestors-v3.json", dict(at=now(), rows=ancestors))


def local_inventory():
    return inventory(read(SOURCE / "versions1.json") + read(SOURCE / "versions2.json"),
                     read(SOURCE / "current-metadata.json"), read(SOURCE / "changes-911.json"))


def refresh():
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "current.json").exists() or (ROOT / "inventory-api-v3.json").exists():
        raise ValueError
    inv = local_inventory()
    save(ROOT / "inventory.json", inv)
    print(inv["counts"], flush=True)
    previous = {r["post"] for r in read(SOURCE / "reference.json")}
    previous.update(r["post_id"] for r in read(TEMP / DOT / "manifest.json")["accepted"])
    if len(previous) != 12:
        raise ValueError
    ids = sorted(previous | inv["local"].keys())
    rows = []
    auth = login()
    for start in range(0, len(ids), 50):
        batch = ids[start:start+50]
        query = urlencode(dict(tags="status:any id:" + ",".join(map(str, batch)),
                               limit=50, only=",".join(FIELDS)))
        page = api("/posts.json?" + query, auth)
        if not isinstance(page, list) or any(r["id"] not in batch for r in page):
            raise ValueError
        rows.extend({**{k: r[k] for k in FIELDS if k in r}, "at": now()} for r in page)
        save(ROOT / "partial.json", dict(complete=False, rows=rows))
    result = reconcile(inv, rows)
    result["previous"] = sorted(previous)
    result["complete"] &= all(i in result["current"] and "parent_id" in result["current"][i]
                              for i in previous)
    print(result["counts"], result["changes"], "complete", result["complete"])
    save(ROOT / ("inventory-api-v3.json" if result["complete"] else "partial.json"), result)
    if not result["complete"]:
        raise ValueError
    prior_links(auth, rows)
    (ROOT / "partial.json").unlink()


if __name__ == "__main__":
    try:
        refresh()
    except Exception:
        raise SystemExit("Inventory incomplete; no collection authorized.") from None

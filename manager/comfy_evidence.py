"""Local operator evidence. Never resolve a trust root from the imported pair."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from .catalog import digest, frame, one, safe


ROOT = Path.home()/".wdv3"/"comfy-review"


def direct_export(db, pair):
    source = frame(db, pair["jobs"][0]["image"])
    if (not source["present"] or [source["width"], source["height"]] != pair["size"]
            or digest(safe(source["folder"], source["path"])) != source["digest"]):
        raise ValueError("Original dimensions changed")
    pins = []
    for job in pair["jobs"]:
        body = one(db, "SELECT body FROM attempts WHERE id=?", job["direct"])["body"]
        report = json.loads(body)
        if (report["kind"] != "direct" or report["outcome"] != "success"
                or report.get("reason") or report["trial"] or report["image"] != source["id"]
                or report["image"] != job["image"] or report["version"] != job["version"]
                or job["direct"] != "direct-" + report["run"]
                or job["prompt"] != ", ".join(report["reviewed_tags"])):
            raise ValueError("Direct binding changed")
        obs = one(db, "SELECT query,response FROM observations WHERE id=? AND run=?",
                  report["used"][0], report["run"])
        look = json.loads(obs["query"])["direct"]
        version = one(db, "SELECT state FROM versions WHERE id=? AND image=?", job["version"], job["image"])
        if (look["image"] != job["image"] or look["version"] != job["version"] or look["trial"]
                or json.loads(obs["response"])["tags"] != report["reviewed_tags"]
                or json.loads(version["state"])["tags"] != report["reviewed_tags"]):
            raise ValueError("Direct observation changed")
        pins.append(sha256(body.encode()).hexdigest())
    return dict(original=source["digest"], size=pair["size"], reports=pins)


def local_export(directory, pair):
    path = (Path(directory)/"catalog.sqlite3").resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True, timeout=1)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        return direct_export(db, pair)


def receipt(pair):
    path = ROOT/"receipts"/(pair+".json")
    if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Missing trusted local receipt")
    return json.loads(path.read_bytes())

"""Direct review: bind the initial visual observation to an exact caption and regions."""

import json
from collections import defaultdict
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field

from . import danbooru
from .catalog import one
from .journal import Attempt, Text, record
from .knowledge import key
from .methods import boundary, encode, snapshot, valid
from .review_types import Finding
from .tag_context import context

STAGE = "tag_description_review"
SEVERITY = ("critical", "important", "detail")


class FirstLook(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    run: Text
    image: int
    version: int
    scene: Text
    trial: str = ""


def describe(state):
    regions = {}
    occurrences = defaultdict(list)
    for uid, area in state.get("regions", {}).items():
        regions[uid] = {
            k: area.get(k) for k in ("source", "bbox", "parent_key", "tags")
        }
        for tag in {key(t) for t in area["tags"]}:
            occurrences[tag].append(uid)
    return {
        "tags": state["tags"],
        "regions": regions,
        "shared": {k: v for k, v in occurrences.items() if len(v) > 1},
        "stale": state.get("stale", False),
    }


class InputRef(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    run: Text
    observation: int


class Definition(InputRef):
    tag: Text
    online: bool = False


class Report(InputRef):
    used: list[int] = []
    task: Text
    model: Text
    summary: Text
    coverage: list[Text] = Field(min_length=1)
    findings: list[Finding]
    limitations: list[Text] = []
    incomplete: str = ""


class Reviewed(Attempt):
    findings: list[Finding]
    limitations: list[Text]
    trial: str
    reviewed_tags: list[str]


def original(db, ref):
    row = one(
        db,
        "SELECT query,response FROM observations WHERE id=? AND run=?",
        ref.observation,
        ref.run,
    )
    look = json.loads(row["query"]).get("direct")
    if not look:
        raise ValueError("Нужен исходный осмотр кадра")
    return look, json.loads(row["response"])


def direct(app, cat):
    @app.post("/api/review/trial")
    def trial(image: int, version: int, run: str, tags: list[Text]):
        """Store an isolated test input, never a caption version."""
        with cat.open(True) as db:
            one(db, "SELECT id FROM versions WHERE id=? AND image=?", version, image)
            if snapshot(db, run)["stage"] != STAGE:
                raise ValueError("Нужен запуск проверки")
            return str(
                db.execute(
                    "INSERT INTO observations(run,query,response) VALUES(?,?,?)",
                    (run, encode({"trial": [image, version]}), encode({"tags": tags})),
                ).lastrowid
            )

    @app.post("/api/review/input")
    def start(look: FirstLook):
        with cat.open(True) as db:
            if snapshot(db, look.run)["stage"] != STAGE:
                raise ValueError("Нужен запуск tag_description_review")
            state = json.loads(
                one(
                    db,
                    "SELECT state FROM versions WHERE id=? AND image=?",
                    look.version,
                    look.image,
                )["state"]
            )
            data = describe(state)
            if look.trial:
                row = one(
                    db, "SELECT query,response FROM observations WHERE id=?", look.trial
                )
                if json.loads(row["query"]).get("trial") != [look.image, look.version]:
                    raise ValueError("Другая версия контрольного кадра")
                data["tags"] = json.loads(row["response"])["tags"]
            obs = db.execute(
                "INSERT INTO observations(run,query,response) VALUES(?,?,?)",
                (look.run, encode({"direct": look.model_dump()}), encode(data)),
            ).lastrowid
            return data | {"observation": obs}

    @app.post("/api/review/definition")
    def definition(ref: Definition):
        name = key(ref.tag)
        with cat.open() as db, app.state.kb.open() as kdb:
            _, data = original(db, ref)
            if not any(
                key(tag) == name
                for area in [data, *data["regions"].values()]
                for tag in area["tags"]
            ):
                raise ValueError("Разрешены только теги проверяемой версии")
            snap = snapshot(db, ref.run)
            if not valid(snap, *boundary(kdb)):
                raise ValueError("Снимок знаний недоступен")
        ctx = context(app.state.kb, name, task="definition", at=snap["at"])
        if ctx["status"] == "error":
            raise ValueError("Ошибка чтения определения")
        answer = {
            "definition": ctx.get("definition"),
            "source": ctx.get("definition_source"),
            "revision": ctx.get("card", {}).get("version"),
        }
        if ref.online and ctx["status"] == "no_match" and not ctx.get("candidates"):
            path = f"/wiki_pages/{quote(name, safe='')}.json"
            try:
                with httpx.Client(base_url=danbooru.BASE, timeout=10) as client:
                    wiki = danbooru.request(
                        client, path, {"only": "title,body,updated_at"}
                    )
            except httpx.HTTPError as exc:
                raise ValueError("Wiki недоступна") from exc
            if wiki and wiki.get("title") == name:
                answer = {
                    "definition": wiki.get("body"),
                    "source": danbooru.BASE + path,
                    "revision": wiki.get("updated_at"),
                }
        with cat.open(True) as db:
            oid = db.execute(
                "INSERT INTO observations(run,query,response) VALUES(?,?,?)",
                (ref.run, encode({"definition": ref.model_dump()}), encode(answer)),
            ).lastrowid
        return answer | {"observation": oid}

    @app.post("/api/review/report")
    def finish(report: Report):
        with cat.open(True) as db:
            look, data = original(db, report)
            for oid in report.used:
                one(
                    db,
                    "SELECT id FROM observations WHERE run=? AND id=? AND json_extract(query,'$.definition.observation')=?",
                    report.run,
                    oid,
                    report.observation,
                )
            findings = sorted(report.findings, key=lambda f: SEVERITY.index(f.severity))
            for f in findings:
                if not set(f.regions) <= data["regions"].keys():
                    raise ValueError("Замечание относится к неизвестному региону")
            attempt = Reviewed(
                event="direct-" + report.run,
                task=report.task,
                kind="direct",
                question="Проверка тегов · Direct",
                subject="Сцена",
                image=look["image"],
                version=look["version"],
                run=report.run,
                agent="tag-description-review",
                agent_version=report.model,
                actions=report.coverage,
                used=[report.observation, *report.used],
                outcome="partial" if report.incomplete else "success",
                result=("Контрольный вариант · " if look["trial"] else "")
                + report.summary,
                reason=report.incomplete,
                evidence=[f"{f.subject}: {f.comment}" for f in findings]
                + ["Первый осмотр: " + look["scene"], *report.limitations],
                findings=findings,
                limitations=report.limitations,
                trial=look["trial"],
                reviewed_tags=data["tags"],
            )
            return record(db, attempt) | {
                "outcome": attempt.outcome,
                "count": len(findings),
            }

"""Second inspection of original pixels, linked to a completed Comparative."""

import json
from hashlib import sha256

from fastapi import Response
from pydantic import BaseModel, ConfigDict

from .catalog import frame, one
from .direct import STAGE
from .gallery import check_image
from .journal import Attempt, Text, record
from .methods import encode, snapshot
from .review_types import OriginalCoverage, OriginalFinding


class Link(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    run: Text
    pair: Text


class Report(Link):
    task: Text
    model: Text
    summary: Text
    coverage: OriginalCoverage
    findings: list[OriginalFinding]
    incomplete: str = ""


class Reviewed(Attempt):
    pair: Text
    coverage: OriginalCoverage
    findings: list[OriginalFinding]
    common_omissions: list[str]


def original(db, link):
    if snapshot(db, link.run)["stage"] != STAGE:
        raise ValueError("Нужен запуск проверки описания")
    pair = json.loads(
        one(db, "SELECT body FROM attempts WHERE id=?", link.pair)["body"]
    )
    if (
        pair["kind"] != "comparative"
        or pair["outcome"] != "success"
        or "comparison" not in pair
    ):
        raise ValueError("Нужен завершённый Comparative")
    row = frame(db, pair["image"])
    query = encode(
        {
            "comparison_original": link.pair,
            "image": pair["image"],
            "digest": row["digest"],
        }
    )
    return pair, row, query


def original_review(app, cat):
    @app.post("/api/review/compare/original")
    def view(ref: Link):
        with cat.open(True) as db:
            _, row, query = original(db, ref)
            raw = check_image(row).read_bytes()
            if sha256(raw).hexdigest() != row["digest"]:
                raise ValueError("Оригинал изменился")
            db.execute(
                "INSERT INTO observations(run,query,response) VALUES(?,?,?)",
                (ref.run, query, encode({"sha256": row["digest"]})),
            )
        return Response(
            raw,
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/review/compare/original/report")
    def finish(ref: Report):
        with cat.open(True) as db:
            pair, row, query = original(db, ref)
            views = [
                r[0]
                for r in db.execute(
                    "SELECT id FROM observations WHERE run=? AND query=? ORDER BY id",
                    (ref.run, query),
                )
            ]
            reasons = [ref.incomplete] if ref.incomplete else []
            try:
                check_image(row)
            except (OSError, ValueError):
                reasons.append("Оригинал недоступен или изменился")
            if len(views) < 2:
                reasons.append("Нет двух просмотров оригинала")
            coverage = ref.coverage.model_dump()
            missing = [key for key, value in coverage.items() if not value]
            if missing:
                reasons.append("Не проверено: " + ", ".join(missing))
            common = []
            evidence = [f"{k}: {v}" for k, v in coverage.items() if v]
            for f in ref.findings:
                if f.before == f.after == "omitted":
                    if f.effect != "unrated":
                        raise ValueError("Общий пропуск нельзя засчитать как изменение")
                    common.append(f.subject)
                if "unchecked" in (f.before, f.after):
                    reasons.append("Не проверено: " + f.subject)
                if {"uncertain", "unchecked"}.intersection(
                    (f.before, f.after)
                ) and f.effect != "unrated":
                    raise ValueError("Не ранжируйте непроверенное или неясное")
                evidence.append(
                    f"{f.subject} · {f.region}: {f.before} → {f.after} "
                    f"({f.effect}, {f.severity}, {f.confidence}). {f.evidence}"[:4000]
                )
            outcome = "partial" if reasons else "success"
            saved = record(
                db,
                Reviewed(
                    event="original-" + ref.run,
                    task=ref.task,
                    kind="comparison_original",
                    question="Повторный обход оригинала A/B",
                    subject="Сцена",
                    image=pair["image"],
                    version=pair["version"],
                    pair=ref.pair,
                    run=ref.run,
                    agent="tag-description-review",
                    agent_version=ref.model,
                    actions=[ref.pair],
                    used=views,
                    coverage=ref.coverage,
                    findings=ref.findings,
                    common_omissions=common,
                    evidence=evidence,
                    outcome=outcome,
                    reason="; ".join(reasons),
                    result=ref.summary,
                ),
            )
            return saved | {
                "outcome": outcome,
                "reasons": reasons,
                "common_omissions": common,
            }

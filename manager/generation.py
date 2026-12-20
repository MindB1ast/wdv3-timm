"""Bind prompt execution to a completed local job and a separate scene comparison."""

import json
from difflib import SequenceMatcher
from hashlib import sha256
from typing import Literal
from uuid import UUID

from fastapi import Response
from pydantic import BaseModel, ConfigDict, Field

from . import comfy_review
from .catalog import frame, one
from .gallery import check_image
from .direct import STAGE, InputRef
from .journal import Attempt, Text, record
from .methods import encode, snapshot
from .review_types import PromptCheck


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run: Text
    job: Text
    provider: Literal["horde", "comfyui"] = "horde"
    reference: UUID | None = None


class Comparison(InputRef):
    task: Text
    model: Text
    summary: Text
    checks: list[PromptCheck]
    scene: Text
    preparation: Text
    limitations: list[Text] = Field(default_factory=list)
    incomplete: str = ""


class Evaluated(Attempt):
    generation: dict
    checks: list[PromptCheck]
    scene: Text
    preparation: Text
    limitations: list[Text]


def prompt_parts(job):
    if job.get("provider") == "comfyui":
        positive, negative = job["prompt"], job["settings"]["negative_prompt"]
    else:
        positive, _, negative = job["request"]["prompt"].partition("###")
    return [
        {"side": side, "text": part.strip()}
        for side, text in (("positive", positive), ("negative", negative))
        for part in text.split(",")
        if part.strip()
    ]


def changes(tags, parts):
    sent = [p["text"] for p in parts if p["side"] == "positive"]
    return [
        {"operation": op, "before": tags[a:b], "after": sent[c:d]}
        for op, a, b, c, d in SequenceMatcher(
            None, tags, sent, autojunk=False
        ).get_opcodes()
        if op != "equal"
    ]


def generation(app, cat, horde):
    comfy_review.routes(app, cat)

    def artifact(db, uid, provider):
        if provider == "comfyui":
            return comfy_review.artifact(cat, db, str(uid))
        uid = UUID(str(uid))
        job = horde.read(uid)
        if job["state"] != "ready":
            raise ValueError("Нет готового результата: " + job["state"])
        raw = (horde.folder / f"{uid}.png").read_bytes()
        return job | {"sha256": sha256(raw).hexdigest(), "provider": "horde"}, raw

    @app.get("/api/review/generation/image")
    def image(job: str, provider: Literal["horde", "comfyui"] = "horde"):
        with cat.open() as db:
            _, raw = artifact(db, job, provider)
        return Response(
            raw, media_type="image/png", headers={"Cache-Control": "no-store"}
        )

    @app.post("/api/review/generation")
    def start(ref: Source):
        with cat.open(True) as db:
            if snapshot(db, ref.run)["stage"] != STAGE:
                raise ValueError("Нужен запуск проверки")
            job, _ = artifact(db, ref.job, ref.provider)
            parts = prompt_parts(job)
            data = {"job": job, "parts": parts, "image": None, "version": None}
            if job.get("direct"):
                if ref.reference:
                    raise ValueError("Сравнивайте с исходным кадром")
                prior = json.loads(
                    one(db, "SELECT body FROM attempts WHERE id=?", job["direct"])[
                        "body"
                    ]
                )
                if prior["kind"] != "direct" or prior["image"] != (
                    job["image"]
                    if ref.provider == "comfyui"
                    else job["resolution"]["image"]
                ):
                    raise ValueError("Несовместимый отчёт")
                data.update(
                    image=prior["image"],
                    version=prior["version"],
                    trial=prior["trial"],
                    tags=prior["reviewed_tags"],
                    findings=prior["findings"],
                    direct_outcome=prior["outcome"],
                )
                if ref.provider == "comfyui":
                    observed = one(db, "SELECT response FROM observations WHERE id=? AND run=?",
                                   prior["used"][0], prior["run"])
                    regions = json.loads(observed["response"])["regions"]
                    data["region_context"] = [
                        dict(region=key, owner=area.get("parent_key"), bbox=area.get("bbox"),
                             tags=area["tags"])
                        for key, area in regions.items() if area["tags"]
                    ]
            elif ref.reference and ref.reference != UUID(ref.job):
                reference, _ = artifact(db, ref.reference, "horde")
                if reference["request"]["prompt"] != job["request"]["prompt"]:
                    raise ValueError("Контроль требует одинакового prompt")
                data.update(reference=reference, tags=None)
            else:
                raise ValueError(
                    "Нужна привязка Direct или отдельный контрольный результат"
                )
            data["changes"] = (
                changes(data["tags"], parts) if data["tags"] is not None else None
            )
            oid = db.execute(
                "INSERT INTO observations(run,query,response) VALUES(?,?,?)",
                (
                    ref.run,
                    encode({"generation": job["id"], "provider": ref.provider}),
                    encode(data),
                ),
            ).lastrowid
            return data | {"observation": oid}

    def pixels(db, data, side):
        if side == "original" and "reference" not in data:
            row = frame(db, data["image"])
            raw = check_image(row).read_bytes()
            expected = row["digest"]
        else:
            job = data["job" if side == "generated" else "reference"]
            _, raw = artifact(db, job["id"], job.get("provider", "horde"))
            expected = job["sha256"]
        if sha256(raw).hexdigest() != expected:
            raise ValueError("Generation pixels changed")
        return raw, expected

    @app.post("/api/review/generation/pixels")
    def view(ref: InputRef, side: Literal["generated", "original"], job: str,
             provider: Literal["horde", "comfyui"]):
        with cat.open(True) as db:
            row = one(db, "SELECT query,response FROM observations WHERE id=? AND run=?",
                      ref.observation, ref.run)
            if "generation" not in json.loads(row["query"]):
                raise ValueError("Generation observation required")
            data = json.loads(row["response"])
            saved = data["job"]
            if (saved.get("provider", "horde") != provider or
                    job not in (saved["id"], saved.get("prompt_id"))):
                raise ValueError("Wrong generation source")
            raw, digest = pixels(db, data, side)
            db.execute("INSERT INTO observations(run,query,response) VALUES(?,?,?)",
                       (ref.run, encode({"generation_pixels": ref.observation, "side": side}),
                        encode({"sha256": digest})))
        return Response(raw, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})

    @app.post("/api/review/generation/report")
    def finish(report: Comparison):
        with cat.open(True) as db:
            row = one(
                db,
                "SELECT query,response FROM observations WHERE id=? AND run=?",
                report.observation,
                report.run,
            )
            if "generation" not in json.loads(row["query"]):
                raise ValueError("Нужно наблюдение Generation")
            data = json.loads(row["response"])
            used = [report.observation]
            if not report.incomplete:
                for side in ("generated", "original"):
                    _, digest = pixels(db, data, side)
                    issued = one(db, "SELECT id FROM observations WHERE run=? AND query=? AND response=?",
                                 report.run, encode({"generation_pixels": report.observation, "side": side}),
                                 encode({"sha256": digest}))
                    used.append(issued["id"])
            for name in ("job", "reference"):
                if name not in data:
                    continue
                saved = data[name]
                current, _ = artifact(db, saved["id"], saved.get("provider", "horde"))
                if (
                    current["sha256"] != saved["sha256"]
                    or current["provider"] == "comfyui"
                    and current != saved
                ):
                    raise ValueError("Изменился результат генерации")
            indices = [c.index for c in report.checks]
            expected = set(range(len(data["parts"])))
            if (
                len(set(indices)) != len(indices)
                or not set(indices) <= expected
                or (not report.incomplete and set(indices) != expected)
            ):
                raise ValueError("Проверьте каждый пункт prompt ровно один раз")
            reason = report.incomplete or (
                "Неполный Direct"
                if data.get("direct_outcome", "success") != "success"
                else ""
            )
            control = "reference" in data
            attempt = Evaluated(
                event="generation-" + report.run,
                task=report.task,
                kind="generation",
                question="Generation · контроль"
                if control
                else "Generation · проверка тегов",
                subject="Сцена",
                image=data["image"],
                version=data["version"],
                run=report.run,
                agent="tag-description-review",
                agent_version=report.model,
                used=used,
                actions=["Подготовка prompt", "Исполнение prompt", "Сравнение сцен"],
                outcome="partial" if reason else "success",
                reason=reason,
                result=(
                    "Контроль двух генераций · "
                    if control
                    else "Контрольные теги · "
                    if data.get("trial")
                    else ""
                )
                + report.summary,
                evidence=[report.preparation, report.scene, *report.limitations],
                generation=data,
                checks=report.checks,
                scene=report.scene,
                preparation=report.preparation,
                limitations=report.limitations,
            )
            return record(db, attempt) | {"outcome": attempt.outcome}

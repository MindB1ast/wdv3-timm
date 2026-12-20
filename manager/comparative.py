"""Pair completed Generation reports, preserving exact prompts and evidence."""

import json
from collections import Counter

from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from . import comfy_review
from .catalog import one
from .direct import STAGE
from .generation import prompt_parts
from .journal import Attempt, Text, record
from .methods import encode, snapshot
from .original_review import original_review
from .review_types import FeaturePair


class Pair(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    run: Text
    task: Text
    before: Text
    after: Text
    features: list[FeaturePair] = Field(default_factory=list)


class Paired(Attempt):
    comparison: dict


def settings(job):
    if job.get("provider", "horde") == "comfyui":
        return comfy_review.Facts.model_validate(job.get("settings")).model_dump()
    request = job["request"]
    params = request["params"]
    if (
        not job.get("model")
        or job.get("seed") in (None, "")
        or not {
            "seed",
            "width",
            "height",
            "steps",
            "cfg_scale",
            "scheduler",
            "sampler_name",
        }
        <= params.keys()
    ):
        raise ValueError("Недостаточно данных о модели, seed или параметрах")
    return {
        "model": job["model"],
        "seed": str(job["seed"]),
        "negative_prompt": request["prompt"].partition("###")[2],
        "request": {k: v for k, v in request.items() if k != "prompt"},
    }


def items(report):
    checks = {c["index"]: c for c in report["checks"]}
    parts = report["generation"]["parts"]
    if (
        report["outcome"] != "success"
        or not parts
        or set(checks) != set(range(len(parts)))
        or len(checks) != len(report["checks"])
    ):
        raise ValueError("Нужны два полных отчёта")
    return [p | checks[i] for i, p in enumerate(parts)]


def compare(a, b, features):
    if not a.get("image") or a["image"] != b["image"]:
        raise ValueError("Нужны отчёты одного исходного кадра")
    jobs = [r["generation"]["job"] for r in (a, b)]
    provider = jobs[0].get("provider", "horde")
    if provider not in ("horde", "comfyui") or provider != jobs[1].get(
        "provider", "horde"
    ):
        raise ValueError("Разные или неизвестные источники генерации")
    if jobs[0]["id"] == jobs[1]["id"]:
        raise ValueError("Нужны разные генерации")
    if provider == "comfyui":
        if (
            jobs[0]["manifest_sha256"] != jobs[1]["manifest_sha256"]
            or jobs[0]["pair"] != jobs[1]["pair"]
            or jobs[0]["prompt_id"] == jobs[1]["prompt_id"]
            or jobs[0]["direct"] == jobs[1]["direct"]
            or a["version"] == b["version"]
        ):
            raise ValueError("Нужна одна пара двух версий ComfyUI")
        for side, report, job in zip("AB", (a, b), jobs, strict=True):
            data = report["generation"]
            if (
                job["pair_size"] != 2
                or job["id"] != job["pair"] + "-" + side
                or report["image"] != job["image"]
                or report["version"] != job["version"]
                or data["direct_outcome"] != "success"
                or data["parts"] != prompt_parts(job)
            ):
                raise ValueError(
                    "Нарушена привязка A/B к Direct или фактическому prompt"
                )
    config = settings(jobs[0])
    other = settings(jobs[1])
    if config["negative_prompt"] != other["negative_prompt"]:
        raise ValueError("Различается negative_prompt")
    if encode(config) != encode(other):
        raise ValueError("Различаются модели, seed или настройки генерации")
    left, right = items(a), items(b)

    def key(p):
        return p["side"], p["text"]

    keys_a, keys_b = [list(map(key, x)) for x in (left, right)]
    rows = []
    taken = [set(), set()]

    def add(name, indices, explicit):
        groups = []
        for used, source, ids in zip(taken, (left, right), indices, strict=True):
            if (
                len(set(ids)) != len(ids)
                or used.intersection(ids)
                or any(i < 0 or i >= len(source) for i in ids)
            ):
                raise ValueError("Неверный или повторный индекс признака")
            used.update(ids)
            groups.append([source[i] for i in ids])
        old, new = groups
        if not old and not new:
            raise ValueError("Пустая пара")
        if not old or not new:
            op = "add" if new else "remove"
        elif len(old) > 1 and len(new) == 1:
            op = "merge"
        elif len(old) == 1 and len(new) > 1:
            op = "split"
        elif list(map(key, old)) != list(map(key, new)):
            op = "replace"
        else:
            op = "same"
        rank = {"missed": 0, "partial": 1, "met": 2}
        effect = "unrated"
        if len(old) == len(new) == 1 and old[0]["side"] == new[0]["side"]:
            x, y = [rank.get(g[0]["verdict"]) for g in groups]
            if x is not None and y is not None:
                effect = "loss" if x > y else "gain" if x < y else "stable"
        rows.append(
            {
                "feature": name,
                "operation": op,
                "before": old,
                "after": new,
                "explicit": explicit,
                "effect": effect,
            }
        )

    for f in features:
        add(f.feature, (f.before, f.after), True)
    counts_a, counts_b = Counter(keys_a), Counter(keys_b)
    positions = {k: i for i, k in enumerate(keys_b)}
    for i, k in enumerate(keys_a):
        if i in taken[0]:
            continue
        if counts_a[k] == counts_b[k] == 1 and positions[k] not in taken[1]:
            add(k[1], ([i], [positions[k]]), False)
        elif not counts_b[k]:
            add(k[1], ([i], []), False)
    for j, k in enumerate(keys_b):
        if j not in taken[1] and not counts_a[k]:
            add(k[1], ([], [j]), False)
    unmatched = [
        [p for p in group if p["index"] not in used]
        for group, used in zip((left, right), taken, strict=True)
    ]
    matched = sorted(
        (r["before"][0]["index"], r["after"][0]["index"])
        for r in rows
        if r["operation"] == "same" and len(r["before"]) == 1
    )
    order = [j for _, j in matched]
    return {
        "provider": provider,
        "settings": config,
        "rows": rows,
        "unmatched": unmatched,
        "reordered": order != sorted(order),
        "sources": [
            {
                "event": r["event"],
                "version": r["version"],
                "trial": r["generation"]["trial"],
                "job": j["id"],
                "provider": provider,
                "prompt": j["prompt"]
                if provider == "comfyui"
                else j["request"]["prompt"],
                "scene": r["scene"],
                "reviewer": r["agent_version"],
            }
            for r, j in zip((a, b), jobs, strict=True)
        ],
    }


def render(group):
    return " + ".join(f"{p['text']} ({p['verdict']})" for p in group) or "—"


def comparative(app, cat):
    original_review(app, cat)

    @app.post("/api/review/compare")
    def pair(ref: Pair):
        with cat.open(True) as db:
            if snapshot(db, ref.run)["stage"] != STAGE:
                raise ValueError("Нужен запуск проверки описания")
            reports = []
            for event in (ref.before, ref.after):
                r = json.loads(
                    one(db, "SELECT body FROM attempts WHERE id=?", event)["body"]
                )
                if r["kind"] != "generation" or "generation" not in r:
                    raise ValueError("Нужен отчёт Generation")
                reports.append(r)
            comfy = [
                r["generation"]["job"]
                for r in reports
                if r["generation"]["job"].get("provider") == "comfyui"
            ]
            try:
                for saved in comfy:
                    current, _ = comfy_review.artifact(cat, db, saved["id"])
                    if current != saved:
                        raise ValueError("Изменились свидетельства ComfyUI")
                data = compare(*reports, ref.features)
            except (OSError, ValueError) as error:
                if not comfy:
                    raise
                reason = str(error)[:4000]
                result = record(
                    db,
                    Attempt(
                        event="pair-" + ref.run,
                        task=ref.task,
                        run=ref.run,
                        kind="comparative",
                        question="Comparative · проверка изменений",
                        subject="Сцена",
                        image=reports[1]["image"],
                        version=reports[1]["version"],
                        agent="WDV3",
                        agent_version="comparative-v2",
                        actions=[ref.before, ref.after],
                        outcome="partial",
                        reason=reason,
                    ),
                )
                return JSONResponse(
                    result | {"detail": reason, "outcome": "partial"}, status_code=409
                )
            losses = [
                r["feature"]
                for r in data["rows"]
                if r["effect"] == "loss" and not r["explicit"]
            ]
            summary = "Возможные побочные потери: " + (
                ", ".join(losses) or "не выявлены среди однозначно совпадающих пунктов"
            )
            notes = [
                "Одна пара не устанавливает причину. Изменённые формулировки могут отличаться по строгости."
            ]
            if not comfy:
                notes.append("Точная ревизия весов неизвестна.")
            else:
                notes.append(
                    "Сопоставлены только пункты prompt. Нужен отдельный повторный обход оригинала."
                )
            if any(data["unmatched"]):
                notes.append(
                    "Есть несопоставленные пункты; проверьте повторения и привязки."
                )
            if data["reordered"]:
                notes.append("Изменён относительный порядок общих пунктов.")
            for r in data["rows"]:
                if r["explicit"] or r["effect"] == "loss" or r["operation"] != "same":
                    notes.append(
                        f"{r['feature']}: {render(r['before'])} → {render(r['after'])}"[
                            :4000
                        ]
                    )
            b = reports[1]
            result = record(
                db,
                Paired(
                    event="pair-" + ref.run,
                    task=ref.task,
                    run=ref.run,
                    kind="comparative",
                    question="Comparative · проверка изменений",
                    subject="Сцена",
                    image=b["image"],
                    version=b["version"],
                    agent="WDV3",
                    agent_version="comparative-v2",
                    actions=[ref.before, ref.after],
                    outcome="success",
                    result=summary,
                    evidence=notes,
                    comparison=data,
                ),
            )
            return result | {"summary": summary, "comparison": data}

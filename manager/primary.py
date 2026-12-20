"""Pinned frame selections and progress for the primary tagging role."""

import json
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .catalog import frame, one
from .gallery import check_image
from .journal import Attempt, Text, record
from .methods import encode, methods, snapshot


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run: Text
    root: int = Field(gt=0)
    instruction: Text
    mode: Literal["new", "extend", "check"]
    path: str = ""
    image: int | None = None
    images: list[int] = []
    all_frames: bool = False
    limit: int | None = Field(None, gt=0)
    missing_txt: bool = False


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run: Text
    image: int
    version: int
    status: Literal["draft", "text", "partial"]
    summary: Text
    direct: str = ""


def select(db, q):
    if sum(map(bool, (q.image, q.images, q.path, q.all_frames))) != 1:
        raise ValueError("Укажите одно из image, images, path, all_frames")
    rows = [
        dict(r)
        for r in db.execute(
            """SELECT id AS image,path,head,stamp,base IS NULL AS missing_txt
        FROM images WHERE present AND root=? AND (?=0 OR base IS NULL)
        ORDER BY path COLLATE NOCASE,id""",
            (q.root, q.missing_txt),
        )
    ]
    if q.path:
        path = q.path.replace("\\", "/").casefold()
        rows = [
            r
            for r in rows
            if (r["path"] if "/" in path else r["path"].split("/")[-1]).casefold()
            == path
        ]
        if len(rows) > 1:
            raise ValueError(
                "Уточните путь или ID: "
                + str([(r["image"], r["path"]) for r in rows[:8]])
            )
    if q.image or q.images:
        index = {r["image"]: r for r in rows}
        ids = list(dict.fromkeys(q.images or [q.image]))
        if not set(ids) <= index.keys():
            raise ValueError("Кадр отсутствует в выборке")
        rows = [index[i] for i in ids]
    if not rows:
        raise ValueError("Нет подходящих кадров")
    return rows[: q.limit]


def manifest(db, run):
    row = db.execute(
        "SELECT body FROM attempts WHERE id=? AND run=?", ("selection-" + run, run)
    ).fetchone()
    if not row:
        return None
    plan = json.loads(row[0])
    return {
        "instruction": plan["question"],
        "mode": plan["subject"],
        "frames": [json.loads(item) for item in plan["actions"]],
    }


def progress(db, run, plan=None):
    plan = plan or manifest(db, run)
    if not plan:
        raise ValueError("Задание не найдено")
    events = {}
    for row in db.execute(
        """SELECT a.outcome,a.version,json_extract(a.body,'$.reason') AS reason,i.image
            FROM attempts a JOIN investigations i USING(task)
            WHERE a.run=? AND i.kind='primary_tag' ORDER BY a.rowid""",
        (run,),
    ):
        events[row["image"]] = row
    result = {
        "run": run,
        "instruction": plan["instruction"],
        "mode": plan["mode"],
        "total": len(plan["frames"]),
        "completed": 0,
        "next": None,
    }
    for item in plan["frames"]:
        image = item["image"]
        event = events.get(image)
        if event and event["outcome"] == "success":
            result["completed"] += 1
            continue
        row = frame(db, image)
        tip = item["head"]
        conflict = ""
        for draft in db.execute(
            """SELECT DISTINCT v.id,v.parent FROM versions v JOIN facts f
            ON f.version=v.id WHERE f.run=? AND v.image=? ORDER BY v.id""",
            (run, image),
        ):
            if draft["parent"] != tip:
                conflict = "Разветвление истории"
                break
            tip = draft["id"]
        if not row["present"] or (row["head"], row["stamp"]) != (
            item["head"],
            item["stamp"],
        ):
            conflict = "Рабочая версия изменилась или файл отсутствует"
        result["next"] = item | {
            "version": tip,
            "read_only": bool(row["ro"]),
            "conflict": conflict,
            "summary": event["reason"] if event else "",
            "unreported": tip != (event["version"] if event else item["head"]),
        }
        break
    return result


def guard(db, image, change):
    if not change.run or not (plan := manifest(db, change.run)):
        return
    state = progress(db, change.run, plan)
    current = state["next"]
    if (
        not current
        or current["conflict"]
        or state["mode"] == "check"
        or (image, change.parent, change.stamp)
        != (current["image"], current["version"], current["stamp"])
    ):
        raise ValueError("Запись вне текущего шага. Сверьте tag_progress")


def primary(app, cat):
    @app.post("/api/tag/selection")
    def selection(q: Selection):
        with cat.open(True) as db:
            if snapshot(db, q.run)["stage"] != "tag":
                raise ValueError("Нужен запуск tag")
            if manifest(db, q.run):
                raise ValueError("Выборка уже закреплена. Используйте tag_progress")
            if db.execute("SELECT 1 FROM facts WHERE run=?", (q.run,)).fetchone():
                raise ValueError("Для новой выборки нужен отдельный запуск")
            frames = select(db, q)
            record(
                db,
                Attempt(
                    event="selection-" + q.run,
                    task="selection-" + q.run,
                    kind="primary_selection",
                    run=q.run,
                    question=q.instruction,
                    subject=q.mode,
                    actions=[encode(item) for item in frames],
                    agent="wdv3-tagger",
                    agent_version="1",
                    outcome="success",
                    result=f"Выбрано кадров: {len(frames)}",
                    evidence=[f"root:{q.root}"],
                ),
            )
            return progress(db, q.run)

    @app.get("/api/tag/progress/{run}")
    def resume(run: str):
        with cat.open() as db:
            db.execute("BEGIN")
            result = progress(db, run)
            mid = snapshot(db, run)["methods"]["tag"]
            return result | {"method": methods(db)[mid]}

    @app.post("/api/tag/checkpoint")
    def checkpoint(q: Checkpoint):
        with cat.open(True) as db:
            state = progress(db, q.run)
            current = state["next"]
            if (
                not current
                or current["conflict"]
                or (current["image"], current["version"]) != (q.image, q.version)
            ):
                raise ValueError("Сверьте версию с tag_progress")
            if q.status == "draft":
                check_image(frame(db, q.image))
                final = one(
                    db,
                    "SELECT scope,state FROM versions WHERE id=? AND image=?",
                    q.version,
                    q.image,
                )
                data = json.loads(final["state"])
                if (
                    current["head"] == q.version
                    or final["scope"]
                    or data.get("stale")
                    or not data["tags"]
                ):
                    raise ValueError("Нужен итоговый черновик")
            evidence = [f"version:{q.version}"]
            if q.direct:
                report = json.loads(
                    one(db, "SELECT body FROM attempts WHERE id=?", q.direct)["body"]
                )
                checked = report["version"]
                if (
                    report["kind"] != "direct"
                    or report["image"] != q.image
                    or report.get("trial")
                    or (report["outcome"] != "success" and q.status != "partial")
                    or not db.execute(
                        "SELECT 1 FROM facts WHERE run=? AND version=?",
                        (q.run, checked),
                    ).fetchone()
                ):
                    raise ValueError("Отчёт не относится к черновику задания")
                evidence.extend([q.direct, f"checked:{checked}"])
            partial = q.status == "partial"
            entry = Attempt(
                event="tag-" + uuid4().hex,
                task=f"tag-{q.run}-{q.image}",
                run=q.run,
                image=q.image,
                version=q.version,
                question=state["instruction"],
                kind="primary_tag",
                agent="wdv3-tagger",
                agent_version="1",
                actions=[q.status],
                evidence=evidence,
                outcome="partial" if partial else "success",
                reason=q.summary if partial else "",
                result="" if partial else q.summary,
            )
            return record(db, entry) | progress(db, q.run)

"""Append-only research attempts. A successful search is not a verified answer."""

import getpass
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .catalog import one
from .methods import encode, snapshot

Text = Annotated[str, Field(min_length=1, max_length=4000)]
Verdict = Literal["confirmed", "rejected", "pending"]
Outcome = Literal["success", "no_answer", "partial", "error", "limit"]


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    event: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,128}$")


class Attempt(Event):
    task: Text
    kind: Text
    question: Text
    subject: str = ""
    image: int | None = None
    version: int | None = None
    region: str = ""
    run: Text
    agent: Text
    agent_version: Text
    actions: list[Text] = Field(min_length=1)
    evidence: list[Text] = []
    used: list[int] = []
    outcome: Outcome
    result: str = ""
    reason: str = ""
    duration_ms: int | None = Field(default=None, ge=0)


class Feedback(Event):
    verdict: Verdict
    reason: Text


class AgentFeedback(Feedback):
    role: Literal["self", "reviewer"]
    author: Text


def record(db, a):
    if a.outcome == "success" and not (a.result and a.evidence):
        raise ValueError("Укажите ответ и свидетельства")
    if a.outcome != "success" and not a.reason:
        raise ValueError("Укажите причину остановки")
    if a.image is None:
        if a.version is not None or a.region:
            raise ValueError("Нет кадра для указанной версии или области")
    else:
        one(db, "SELECT id FROM versions WHERE id=? AND image=?", a.version, a.image)
        if a.region:
            one(
                db,
                "SELECT fact FROM bindings WHERE version=? AND scope=?",
                a.version,
                a.region,
            )
    snapshot(db, a.run)
    for obs in a.used:
        one(db, "SELECT id FROM observations WHERE id=? AND run=?", obs, a.run)
    target = (a.task, a.kind, a.question, a.image, a.region, a.subject)
    db.execute("INSERT OR IGNORE INTO investigations VALUES(?,?,?,?,?,?)", target)
    if (
        tuple(
            db.execute(
                "SELECT * FROM investigations WHERE task=?", (a.task,)
            ).fetchone()
        )
        != target
    ):
        raise ValueError(
            "Идентификатор задачи уже связан с другим вопросом или объектом"
        )
    body = encode(a.model_dump())
    db.execute(
        """INSERT OR IGNORE INTO attempts(id,task,run,version,outcome,body)
       VALUES(?,?,?,?,?,?)""",
        (a.event, a.task, a.run, a.version, a.outcome, body),
    )
    if one(db, "SELECT body FROM attempts WHERE id=?", a.event)["body"] != body:
        raise ValueError("Попытка с этим ID уже сохранена")
    return {"attempt": a.event, "task": a.task}


def judge(db, attempt, feedback, role, author):
    one(db, "SELECT id FROM attempts WHERE id=?", attempt)
    values = (feedback.event, attempt, role, author, feedback.verdict, feedback.reason)
    db.execute(
        """INSERT OR IGNORE INTO judgements(event,attempt,role,author,verdict,reason)
       VALUES(?,?,?,?,?,?)""",
        values,
    )
    saved = db.execute(
        """SELECT event,attempt,role,author,verdict,reason FROM judgements
                        WHERE event=?""",
        (feedback.event,),
    ).fetchone()
    if tuple(saved) != values:
        raise ValueError("Для исправления используйте новый ID оценки")
    return {"event": feedback.event}


def journal(app, cat):
    @app.post("/api/attempts")
    def create_attempt(a: Attempt):
        with cat.open(True) as db:
            return record(db, a)

    @app.post("/api/attempts/{attempt}/feedback")
    def user_feedback(attempt: str, edit: Feedback):
        with cat.open(True) as db:
            return judge(db, attempt, edit, "user", getpass.getuser())

    @app.post("/api/attempts/{attempt}/assessment")
    def assessment(attempt: str, edit: AgentFeedback):
        with cat.open(True) as db:
            return judge(db, attempt, edit, edit.role, edit.author)

    @app.get("/api/attempts")
    def attempts(
        image: int | None = None,
        region: str | None = None,
        task: str | None = None,
        kind: str | None = None,
        outcome: Outcome | None = None,
        verdict: Verdict | None = None,
        page: int = 1,
        query: str = "",
        event: str | None = None,
    ):
        filters = {
            "image": image,
            "region": region,
            "task": task,
            "kind": kind,
            "outcome": outcome,
            "decision": verdict,
            "id": event,
        }
        active = {k: v for k, v in filters.items() if v is not None}
        where = " AND ".join(f"{k}=?" for k in active) or "1"
        if query.strip():
            where += """ AND instr(fold(i_subject || ' ' || question || ' ' ||
              json_extract(body,'$.result')), ?) > 0"""
        sql = (
            """ FROM (SELECT a.rowid AS seq,a.*,i.image,i.region,i.kind,i.subject AS i_subject,i.question,
              coalesce((SELECT verdict FROM judgements j WHERE j.attempt=a.id AND role='user'
                        ORDER BY j.rowid DESC LIMIT 1),'pending') AS decision
              FROM attempts a JOIN investigations i USING(task)) WHERE """
            + where
        )
        args = list(active.values())
        with cat.open() as db:
            if query.strip():

                def fold(text):
                    return text.casefold().replace("_", " ")

                db.create_function("fold", 1, fold)
                args.append(fold(query.strip()))
            db.execute("BEGIN")
            count = db.execute("SELECT count(*)" + sql, args).fetchone()[0]
            items = []
            for r in db.execute(
                "SELECT *" + sql + " ORDER BY seq DESC LIMIT 24 OFFSET ?",
                [*args, max(0, page - 1) * 24],
            ):
                item = json.loads(r["body"])
                snap = snapshot(db, r["run"])
                item.update(
                    created=r["created"],
                    verdict=r["decision"],
                    stage=snap["stage"],
                    method=snap["methods"][snap["stage"]],
                    at=snap["at"],
                    feedback=[
                        dict(j)
                        for j in db.execute(
                            "SELECT * FROM judgements WHERE attempt=? ORDER BY rowid DESC",
                            (r["id"],),
                        )
                    ],
                )
                items.append(item)
            return {"count": count, "items": items}

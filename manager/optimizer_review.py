"""User-only optimizer review, with a separate local browser capability."""

import getpass
import json
from collections import defaultdict, deque
from hashlib import sha256
from hmac import new as hmac_new
from io import BytesIO
from itertools import groupby
from secrets import token_bytes
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from . import optimizer_data as data, optimizer_memory as memory
from .catalog import frame, oriented, safe
from .optimizer_contract import canonical

PREFIX = "/api/optimizer-review"
PAGE_SIZE = 24


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["yes", "no", "unknown"]
    previous: str | None = Field(max_length=32)


def _visible_frames(db, split):
    data._split(db, split)
    return {ref: image for image, ref in data._eligible_frames(db, split, "search")}


def _feedback_targets(db, visible):
    for ref, source in visible.items():
        for row in db.execute(
            """SELECT DISTINCT f.image,f.version,f.region,f.owner,f.tag
            FROM optimizer_feedback f JOIN images i ON f.image=i.id
            WHERE i.path=? AND i.digest=? AND i.present""", (source["id"], source["image_sha256"])
        ):
            yield (ref, *tuple(row))


def _trials(db, split):
    rows = db.execute(
        """SELECT DISTINCT b.run FROM optimizer_run_splits b
        JOIN optimizer_memory_trials t ON t.run=b.run WHERE b.split=?""", (split,)
    )
    for (run,) in rows:
        try:
            yield from memory._trial_rows(db, data.AccessContext("memory", split, run))
        except (data.AccessDenied, data.SplitError):
            continue


def _handle(key, split, identity):
    return hmac_new(key, canonical([split, *identity]).encode(), sha256).hexdigest()


def _questions(db, split, key):
    visible = _visible_frames(db, split)
    access = data.AccessContext("review", split)
    matches = defaultdict(dict)
    for identity in _feedback_targets(db, visible):
        matches[identity]
    for trial, frozen, deltas, _ in _trials(db, split):
        pair = tuple(sorted((trial["baseline"], trial["candidate"])))
        outcome = memory._outcome(frozen, deltas)
        for delta in deltas:
            if delta["binding"] is None:
                continue
            identity = (delta["frame"], *delta["binding"], delta["region"], delta["owner"], delta["tag"])
            # Repeated use of the same pair across runs gives one comparison.
            matches[identity].setdefault(pair, {
                "before": not delta["added"], "after": delta["added"], "source": delta["source"],
                "outcome": outcome,
            })

    groups = {
        image["pixel_sha256"]: group
        for group, images, _ in data._groups(db, [visible[identity[0]] for identity in matches])
        for image in images
    } if matches else {}
    items = []
    for identity, comparisons in matches.items():
        ref, image, version, region, owner, tag = identity
        if not db.execute("SELECT 1 FROM images WHERE id=? AND present", (image,)).fetchone():
            continue
        try:
            proof = memory.feedback_history(db, access, ref, image=image, version=version, region=region, tag=tag)
        except (data.AccessDenied, data.SplitError):
            continue
        if proof["owner"] != owner:
            continue
        history = []
        latest_models = {}
        for evidence in proof["events"]:
            payload = evidence["body"]
            row = {"kind": evidence["kind"], "answer": evidence["decision"]}
            if row["kind"] == "model":
                row.update(model=payload["model"], version=payload["version"])
                latest_models[(row["model"], row["version"])] = row["answer"]
            elif row["kind"] == "journal":
                row["verdict"] = evidence["journal_verdict"]
            else:
                row["author"] = payload["author"]
                if row["kind"] == "tag_delta":
                    row["observed"] = payload["observed"]
            history.append(row)
        if not comparisons and not history:
            continue
        source = visible[ref]
        items.append({
            "id": _handle(key, split, identity),
            "path": source["id"], "version": version, "region": region, "owner": owner, "tag": tag,
            "decision": proof["decision"], "head": proof["head"], "model_conflict": proof["model_conflict"],
            "comparisons": list(comparisons.values()), "history": history,
            "model_answers": [{"model": model, "version": version, "answer": verdict}
                              for (model, version), verdict in latest_models.items()],
            "identity": identity, "group": groups[source["pixel_sha256"]],
        })
    return items


def _rank(items):
    support = defaultdict(set)
    for item in items:
        if item["decision"] == "unknown" and (item["model_conflict"] or item["comparisons"]):
            support[item["tag"]].add(item["group"])
    for item in items:
        item["priority"] = {
            "independent_groups": len(support[item["tag"]]),
            "comparisons": len(item["comparisons"]),
            "regressions": sum(row["outcome"] == "regressed" for row in item["comparisons"]),
            "model_conflict": item["model_conflict"],
        }

    def rank(item):
        counts = item["priority"]
        return (item["decision"] != "unknown", -counts["independent_groups"],
                -counts["regressions"], -counts["comparisons"], not counts["model_conflict"])

    ordered = sorted(items, key=lambda item: (
        rank(item), item["path"], item["region"], item["tag"], -item["version"],
    ))
    result = []
    for _, tied in groupby(ordered, key=rank):
        groups = defaultdict(deque)
        for item in tied:
            groups[item["group"]].append(item)
        pending = deque(groups.values())
        while pending:
            group = pending.popleft()
            result.append(group.popleft())
            if group:
                pending.append(group)
    return result


def _view(item, *, detail=False):
    hidden = {"identity", "group"}
    if not detail:
        hidden.update({"history", "model_answers", "comparisons"})
    return {key: value for key, value in item.items() if key not in hidden}


def _find(db, split, key, handle):
    for item in _rank(_questions(db, split, key)):
        if item["id"] == handle:
            return item
    raise HTTPException(404, "Вопрос недоступен")


def _image(db, split, item):
    ref, image, *_ = item["identity"]
    source = data.resolve_frame(db, data.AccessContext("review", split), ref)
    row = frame(db, image)
    if not row["present"]:
        raise HTTPException(409, "Исходный кадр недоступен")
    raw = safe(row["folder"], row["path"]).read_bytes()
    if sha256(raw).hexdigest() != source["image_sha256"]:
        raise HTTPException(409, "Исходный кадр изменился")
    return raw


def _preview(db, split, item, crop):
    raw = _image(db, split, item)
    with Image.open(BytesIO(raw)) as original, oriented(original).convert("RGB") as image:
        view = image
        if crop:
            _, image_id, version, region, _, _ = item["identity"]
            if not region:
                raise HTTPException(404, "У вопроса нет вырезки")
            row = db.execute("SELECT state FROM versions WHERE id=? AND image=?", (version, image_id)).fetchone()
            x0, y0, x1, y1 = json.loads(row["state"])["regions"][region]["bbox"]
            if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                raise HTTPException(409, "Границы вырезки не соответствуют кадру")
            view = image.crop((x0, y0, x1, y1))
        try:
            view.thumbnail((1200, 1200))
            buf = BytesIO()
            view.save(buf, "PNG")
            return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})
        finally:
            if view is not image:
                view.close()


def optimizer_review(app, cat):
    handles = token_bytes(32)
    router = APIRouter(prefix=PREFIX)

    def authorize(request: Request, response: Response):
        # Set only by Manager's optimizer access middleware after credential checks.
        if getattr(request.state, "optimizer_role", None) != "operator":
            raise HTTPException(403, "Требуется вход оператора")
        response.headers["Cache-Control"] = "no-store"

    @router.get("/splits", dependencies=[Depends(authorize)])
    def splits():
        with cat.open() as db:
            db.execute("BEGIN")
            result = []
            for row in db.execute("SELECT id,created FROM optimizer_splits ORDER BY rowid DESC"):
                try:
                    if _visible_frames(db, row["id"]):
                        result.append(dict(row))
                except data.SplitError:
                    continue
            return result

    @router.get("/{split}/questions", dependencies=[Depends(authorize)])
    def questions(split: str, page: int = Query(1, ge=1), answered: bool = False):
        with cat.open() as db:
            db.execute("BEGIN")
            result = [item for item in _rank(_questions(db, split, handles))
                      if (item["decision"] != "unknown") == answered]
            start = (page - 1) * PAGE_SIZE
            return {"total": len(result), "page_size": PAGE_SIZE,
                    "items": [_view(item) for item in result[start:start + PAGE_SIZE]]}

    @router.get("/{split}/questions/{handle}", dependencies=[Depends(authorize)])
    def detail(split: str, handle: str):
        with cat.open() as db:
            db.execute("BEGIN")
            return _view(_find(db, split, handles, handle), detail=True)

    @router.get("/{split}/questions/{handle}/preview", dependencies=[Depends(authorize)])
    def preview(split: str, handle: str, crop: bool = False):
        with cat.open() as db:
            db.execute("BEGIN")
            return _preview(db, split, _find(db, split, handles, handle), crop)

    @router.post("/{split}/questions/{handle}/answer", dependencies=[Depends(authorize)])
    def answer(split: str, handle: str, body: Answer):
        with cat.open(True) as db:
            item = _find(db, split, handles, handle)
            _image(db, split, item)
            ref, image, version, region, _, tag = item["identity"]
            head = memory.record_user(
                db, data.AccessContext("review", split), ref, image=image, version=version,
                region=region, tag=tag, event=uuid4().hex, author=getpass.getuser(),
                decision=body.decision, previous=body.previous,
            )
            return {"head": head, "decision": body.decision}

    app.include_router(router)

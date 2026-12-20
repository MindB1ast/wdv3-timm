from pathlib import Path

from fastapi import Response
from pydantic import BaseModel

from .danbooru import sync
from .discovery import discovery
from .knowledge import Knowledge, get, save_card
from .methods import observe, procedures
from .tag_context import Graph, context, preview, reference, revise, save_instruction
from .vocabularies import load


class Card(BaseModel):
    id: str | None = None
    version: int | None = None
    name: str
    description: str | None = None
    internal: bool = False
    wiki: str = ""
    aliases: list[str] = []
    implies: list[str] = []
    bases: list[str] = []
    similar: list[str] = []
    disabled: list[str] = []


class Instruction(BaseModel):
    id: str | None = None
    version: int | None = None
    tags: list[str]
    text: str
    task: str
    descendants: bool = False


class Example(BaseModel):
    version: int
    image: int
    region: str = ""
    positive: bool
    note: str = ""
    tag_version: int


class RequestContext(BaseModel):
    run: str | None = None
    q: str
    task: str = "tag"
    area: dict | None = None
    uid: str | None = None
    at: int | None = None


def library(app, cat, models):
    kb = Knowledge(cat)
    procedures(app, cat, kb)
    discovery(app, cat, kb)
    app.state.kb = kb
    root = (
        Path(models)
        if models is not None
        else Path(__file__).resolve().parents[1] / "models/taggers"
    )
    app.state.import_errors = load(kb, root)

    @app.get("/api/library")
    def search(
        q: str = "", root: int = 0, source: str = "", page: int = 1, limit: int = 40
    ):
        result = kb.search(q, root, source, page, limit)
        result["warnings"] = app.state.import_errors
        return result

    @app.post("/api/library/import")
    def refresh():
        app.state.import_errors = load(kb, root)
        return app.state.import_errors

    @app.post("/api/library/cards")
    def save(edit: Card):
        with kb.open(True) as db:
            return save_card(db, edit)

    @app.get("/api/library/cards/{uid}")
    def read(uid: str, version: int | None = None):
        with kb.open() as db:
            item = get(db, uid, version)
            if item["kind"] != "tag":
                raise ValueError("Ожидалась карточка тега")
            item.update(Graph(db, version).details(item["name"]))
            checked = db.execute(
                "SELECT value FROM metadata WHERE key=?",
                (f"checked:{item['version']}",),
            ).fetchone()
            item["checked"] = (
                checked[0] if checked else (item["external"] or {}).get("checked")
            )
            item["history"] = [
                dict(r)
                for r in db.execute(
                    "SELECT version,parent,created,author FROM revisions WHERE id=? ORDER BY version DESC",
                    (uid,),
                )
            ]
            return item

    @app.post("/api/library/cards/{uid}/sync")
    def update(uid: str, version: int):
        return sync(kb, uid, version)

    @app.post("/api/library/instructions")
    def instruction(edit: Instruction):
        with kb.open(True) as db:
            return save_instruction(db, edit)

    @app.post("/api/library/context")
    def retrieve(query: RequestContext):
        params = query.model_dump(exclude={"run"})
        if query.run is not None:
            return observe(cat, kb, query.run, params)
        return context(kb, **params)

    @app.post("/api/library/cards/{uid}/examples")
    def example(uid: str, edit: Example):
        with kb.open(True) as db:
            card = get(db, uid)
            ref = reference(cat, db, edit.image, edit.version, edit.region)
            ref.update(positive=edit.positive, note=edit.note)
            return revise(
                db, uid, edit.tag_version, "local", examples=[*card["examples"], ref]
            )

    @app.get("/api/library/cards/{uid}/examples/{version}/{index}")
    def picture(uid: str, version: int, index: int):
        with kb.open() as db:
            return Response(
                preview(cat, db, uid, version, index),
                media_type="image/jpeg",
                headers={"Cache-Control": "no-store"},
            )

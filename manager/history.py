"""Import immutable evidence and create independent annotation branches."""

import getpass
import json
from base64 import b64decode, b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field

from Scripts.result_catalog import ResultReader

from .catalog import frame, one, oriented, revision, safe, split
from .gallery import check_image


def snapshots(folder, row):
    if not folder.is_absolute() or not folder.is_dir():
        raise ValueError("Укажите папку .package или ArtifactStore")
    folder = folder.resolve()
    if (folder / "manifest.json").is_file():
        record = json.loads(safe(folder, "manifest.json").read_bytes())
        if record["schema_version"] not in (1, 2):
            raise ValueError("Неизвестная версия пакета")

        def asset(name):
            return b64encode(safe(folder, name).read_bytes()).decode()

        record["image_png"] = asset(record["image"])
        for r in record["regions"]:
            if r.get("mask"):
                r["mask"]["png"] = asset(r["mask"]["path"])
        yield record
    else:
        reader = ResultReader(folder)
        for path in dict.fromkeys(
            [row["path"], str(Path(row["folder"]) / row["path"])]
        ):
            offset = 0
            while page := reader.find(image=path, offset=offset):
                for entry in page:
                    yield reader.load(entry["snapshot_id"]).data()["images"][0]
                offset += len(page)


def labels(record):
    if "caption" in record:
        return split(record["caption"] or "")
    return list(
        record.get("taglist")
        or [*record.get("general", {}), *record.get("character", {})]
    )


def snapshot_state(record, row):
    path = check_image(row)
    src = record["image_source"]
    relative = src.get("dataset_relative_path")
    source = Path(src.get("path") or "")
    if relative:
        matches = Path(relative) == Path(row["path"])
    else:
        matches = source == path or source == Path(row["path"])
    if not matches or record["image_size"] != [row["width"], row["height"]]:
        raise ValueError("Путь или размер кадра не совпадает")
    with Image.open(path) as im:
        pixels = sha256(oriented(im).convert("RGB").tobytes()).hexdigest()
    if record.get("image_digest") != pixels:
        raise ValueError("Не подтверждены пиксели кадра")
    png = record.pop("image_png", None)
    if png:
        with Image.open(BytesIO(b64decode(png)), formats=["PNG"]) as im:
            if (
                list(im.size) != record["image_size"]
                or sha256(im.convert("RGB").tobytes()).hexdigest() != pixels
            ):
                raise ValueError("Оригинал пакета повреждён")
    regions = {}
    for r in record.pop("regions"):
        mask = r.get("mask")
        if mask:
            raw = b64decode(mask["png"], validate=True)
            if sha256(raw).hexdigest() != mask["sha256"]:
                raise ValueError("Маска повреждена")
            with Image.open(BytesIO(raw), formats=["PNG"]) as im:
                if list(im.size) != record["image_size"]:
                    raise ValueError("Размер маски не совпадает")
                im.verify()
        key = r["region_key"]
        if not key or key in regions:
            raise ValueError("Ошибка ID региона")
        regions[key] = dict(r, tags=labels(r["local"]))
    for child, region in regions.items():
        seen = {child}
        key = region.get("parent_key")
        while key:
            if key in seen or key not in regions:
                raise ValueError("Ошибка дерева регионов")
            seen.add(key)
            key = regions[key].get("parent_key")
    return {
        "tags": labels(record.get("merged") or {}),
        "regions": regions,
        "record": record,
    }


def writable(db, image, stamp):
    row = frame(db, image)
    if row["ro"] or not row["present"]:
        raise ValueError("Только чтение")
    if row["stamp"] != stamp:
        raise ValueError("Версия изменилась. Обновите выборку.")
    return row


def state_for(db, image, vid):
    return json.loads(
        one(db, "SELECT state FROM versions WHERE id=? AND image=?", vid, image)[
            "state"
        ]
    )


class Edit(BaseModel):
    parent: int
    stamp: int
    scope: str = ""
    text: str | None = None


class Proposal(Edit):
    run: str | None = None
    used: list[int] = []
    inputs: list[int] = []
    models: list[str] = []
    tools: list[str] = []
    text: str = Field(min_length=1, max_length=32000)
    reason: str = Field(min_length=1, max_length=2000)


def edited_state(db, image, change):
    writable(db, image, change.stamp)
    state = state_for(db, image, change.parent)
    state.pop("agent_reason", None)
    if change.scope and change.scope not in state.get("regions", {}):
        raise ValueError("Чужой регион")
    if change.text is not None:
        target = state["regions"][change.scope] if change.scope else state
        target["tags"] = split(change.text)
        if change.scope:
            target.pop("needs_review", None)
        state["stale"] = bool(change.scope)
    return state


def history(app, cat):
    from .primary import guard

    @app.get("/api/history/{image}")
    def versions(image: int):
        with cat.open() as db:
            db.execute("BEGIN")
            row = frame(db, image)
            return {
                "image": row,
                "versions": [
                    dict(v)
                    for v in db.execute(
                        """SELECT id,kind,parent,scope,author,created,batch FROM versions
                WHERE image=? ORDER BY id DESC""",
                        (image,),
                    )
                ],
            }

    @app.get("/api/version/{image}")
    def version(image: int, id: int):
        with cat.open() as db:
            return state_for(db, image, id)

    @app.post("/api/import/{image}")
    def attach(image: int, path: str):
        with cat.open(True) as db:
            row = frame(db, image)
            ids = []
            try:
                for record in snapshots(Path(path), row):
                    state = snapshot_state(record, row)
                    existing = db.execute(
                        """SELECT id FROM versions WHERE image=? AND kind='WDV3'
                        AND json_extract(state,'$.record.snapshot_id')=?""",
                        (image, record["snapshot_id"]),
                    ).fetchone()
                    ids.append(
                        existing[0]
                        if existing
                        else revision(
                            db, image, state, "WDV3", activate=False, author=path
                        )
                    )
            except (KeyError, TypeError, AttributeError, IndexError) as e:
                raise ValueError("Некорректный пакет") from e
            if not ids:
                raise ValueError("Снимков по пути кадра нет")
            return ids

    @app.post("/api/proposals/{image}")
    def propose(image: int, change: Proposal):
        if not split(change.text) or not change.reason.strip():
            raise ValueError("Нужны теги и обоснование предложения")
        with cat.open(True) as db:
            guard(db, image, change)
            if change.run:
                check_image(frame(db, image))
            state = edited_state(db, image, change)
            state["agent_reason"] = change.reason.strip()
            return revision(
                db,
                image,
                state,
                "Предложение агента",
                change.parent,
                change.scope,
                activate=False,
                author="AI",
                trace=change,
            )

    @app.post("/api/edit/{image}")
    def edit(image: int, change: Edit):
        with cat.open(True) as db:
            state = edited_state(db, image, change)
            return revision(
                db,
                image,
                state,
                "Правка" if change.text is not None else "Восстановление",
                change.parent,
                change.scope,
                author=getpass.getuser(),
            )

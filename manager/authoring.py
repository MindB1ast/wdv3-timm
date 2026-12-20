"""Version-local rectangle edits. The caller owns a freshly decoded state."""

from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

from fastapi import Query, Response
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from Scripts.region_window import region_window

from .catalog import frame, oriented, revision, split
from .gallery import check_image
from .history import state_for, writable
from .primary import guard


class Operation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = ""
    alias: str = ""
    name: str | None = Field(None, max_length=160)
    owner: str | None = None
    bbox: tuple[StrictInt, StrictInt, StrictInt, StrictInt] | None = None
    text: str | None = Field(None, max_length=32000)
    merge: list[str] = Field(default_factory=list, max_length=100)
    exclude: bool = False


def apply(state, operations, size, parent, author):
    regions = state.setdefault("regions", {})
    excluded = state.setdefault("excluded", {})
    aliases, changed = {}, set()

    def resolve(key):
        key = aliases.get(key, key)
        if key not in regions:
            raise ValueError(f"Нет активного региона: {key}")
        return key

    def remove(key):
        excluded[key] = regions.pop(key)
        changed.add(key)

    for op in operations:
        if op.exclude:
            if op.model_fields_set - {"key", "exclude"}:
                raise ValueError("Исключение задаётся отдельно")
            remove(resolve(op.key))
            continue
        if op.key:
            if op.merge or op.alias:
                raise ValueError("Для новой области не указывайте key")
            key = resolve(op.key)
            r = regions[key]
        else:
            key = uuid4().hex
            if op.alias:
                if op.alias in aliases or op.alias in regions or op.alias in excluded:
                    raise ValueError("Повтор имени ссылки")
                aliases[op.alias] = key
            r = regions[key] = {
                "region_key": key,
                "source": author,
                "tags": [],
                "parent_key": None,
            }
            if not op.name or not (op.bbox or op.merge):
                raise ValueError("Нужны имя и рамка либо список слияния")
        if op.merge:
            keys = list(dict.fromkeys(map(resolve, op.merge)))
            if len(keys) < 2 or op.bbox or key in keys:
                raise ValueError("Для слияния нужны разные исходные области")
            owners = {regions[k].get("parent_key") or "" for k in keys} - set(keys)
            if len(owners) != 1 and op.owner is None:
                raise ValueError("Уточните владельца объединения")
            r["parent_key"] = next(iter(owners), "") or None
            r["merged_from"] = keys
            x, y, right, bottom = zip(*(regions[k]["bbox"] for k in keys))
            r["bbox"] = [min(x), min(y), max(right), max(bottom)]
            for old in keys:
                remove(old)
            for child, item in regions.items():
                if item.get("parent_key") in keys:
                    item["parent_key"] = key
                    changed.add(child)
        if op.bbox:
            x, y, right, bottom = op.bbox
            if not (0 <= x < right <= size[0] and 0 <= y < bottom <= size[1]):
                raise ValueError("Рамка вне кадра или пуста")
            if list(op.bbox) != r.get("bbox"):
                if op.key:
                    r["geometry_basis"] = parent
                    for field in ("mask", "geometry", "local", "view"):
                        r.pop(field, None)
                    r["needs_review"] = True
                r["bbox"] = list(op.bbox)
        if op.name is not None:
            if not op.name.strip():
                raise ValueError("Пустое имя")
            r["name"] = op.name.strip()
        if op.owner is not None:
            r["parent_key"] = resolve(op.owner) if op.owner else None
        if op.text is not None:
            r["tags"] = split(op.text)
            r.pop("needs_review", None)
        changed.add(key)
    for key in regions:
        seen = set()
        while key:
            if key in seen or key not in regions:
                raise ValueError(
                    "Цикл или отсутствующий владелец: проверьте дочерние области"
                )
            seen.add(key)
            key = regions[key].get("parent_key")
    state["stale"] = True
    return aliases, sorted(changed)


class Draft(BaseModel):
    parent: int
    stamp: int
    reason: str = Field(min_length=1, max_length=2000)
    operations: list[Operation] = Field(min_length=1, max_length=100)
    run: str | None = None
    used: list[int] = []
    inputs: list[int] = []
    models: list[str] = []
    tools: list[str] = []


def authoring(app, cat):
    @app.get("/api/coverage/{image}")
    def coverage(
        image: int,
        version: int,
        region: str = "",
        padding: float = Query(0, ge=0, le=500),
    ):
        with cat.open() as db:
            row = frame(db, image)
            regions = state_for(db, image, version).get("regions", {})
        with Image.open(check_image(row)) as im:
            rgb = oriented(im).convert("RGB")
        window = [0, 0, *rgb.size]
        if region:
            if region not in regions:
                raise ValueError("Регион отсутствует")
            config = SimpleNamespace(
                padding_unit="percent",
                padding_value=padding,
                edge_policy="redistribute",
            )
            window, crop, size, _ = region_window(
                regions[region]["bbox"], rgb.size, config
            )
            canvas = Image.new("RGB", size, "white")
            canvas.paste(rgb.crop(crop), (crop[0] - window[0], crop[1] - window[1]))
            rgb = canvas
        rgb.thumbnail((1536, 1536))
        sx, sy = (
            rgb.width / (window[2] - window[0]),
            rgb.height / (window[3] - window[1]),
        )
        draw = ImageDraw.Draw(rgb)
        for n, (key, item) in enumerate(regions.items(), 1):
            if region and key != region:
                continue
            x, y, r, b = item["bbox"]
            x, y = (x - window[0]) * sx, (y - window[1]) * sy
            draw.rectangle(
                (x, y, (r - window[0]) * sx, (b - window[1]) * sy),
                outline="cyan",
                width=2,
            )
            draw.text(
                (x + 1, y + 1),
                str(n),
                font=ImageFont.load_default(size=17),
                fill="white",
                stroke_width=2,
                stroke_fill="black",
            )
        out = BytesIO()
        rgb.save(out, "JPEG", quality=92)
        return Response(
            out.getvalue(),
            media_type="image/jpeg",
            headers={
                "X-Window": ",".join(map(str, window)),
                "X-Scale": f"{sx},{sy}",
                "X-Original": f"{row['width']},{row['height']}",
            },
        )

    @app.post("/api/regions/{image}")
    def propose(image: int, change: Draft, manual: bool = False):
        if not change.reason.strip():
            raise ValueError("Укажите основание")
        author = "local" if manual else "AI"
        with cat.open(True) as db:
            guard(db, image, change)
            row = writable(db, image, change.stamp)
            check_image(row)
            state = state_for(db, image, change.parent)
            aliases, keys = apply(
                state,
                change.operations,
                (row["width"], row["height"]),
                change.parent,
                author,
            )
            state["agent_reason"] = change.reason
            state["region_changes"] = keys
            vid = revision(
                db,
                image,
                state,
                "Области",
                change.parent,
                activate=False,
                author=author,
                trace=change,
            )
            return {"draft": vid, "aliases": aliases, "changed": keys}

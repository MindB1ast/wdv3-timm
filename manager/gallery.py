from io import BytesIO
from threading import BoundedSemaphore

from fastapi import Response
from PIL import Image

from .catalog import canonical_tag, digest, frame, oriented, safe


def search(
    db,
    q="",
    root=0,
    page=1,
    sort="name",
    source="",
    caption="",
    folder="",
    missing=False,
    assessment=None,
    status="",
    researched=False,
):
    where = ["present=?"]
    args = [int(not missing)]
    if researched:
        where.append("EXISTS(SELECT 1 FROM investigations WHERE image=i.id)")
    if root:
        where.append("root=?")
        args.append(root)
    if folder:
        where.append("instr(lower(path),lower(?))>0")
        args.append(folder)
    if caption:
        where.append("base IS NULL" if caption == "no" else "base IS NOT NULL")
    if source:
        where.append(
            "EXISTS(SELECT 1 FROM versions v,tags t WHERE v.image=i.id AND t.version=v.id AND t.source=?)"
        )
        args.append(source)
    for token in q.split():
        condition = "NOT EXISTS" if token.startswith("-") else "EXISTS"
        if source:
            where.append(
                condition
                + "(SELECT 1 FROM versions v,tags t WHERE v.image=i.id AND t.version=v.id AND t.source=? AND tag=?)"
            )
            args.append(source)
        else:
            where.append(
                condition
                + "(SELECT 1 FROM tags WHERE version=head AND region='' AND tag=?)"
            )
        args.append(canonical_tag(token.removeprefix("-")).casefold())
    sql = " FROM images i WHERE " + " AND ".join(where)
    order = {"size": "width*height DESC", "new": "id DESC"}.get(
        sort, "path COLLATE NOCASE"
    )
    query = (
        "SELECT id,path,width,height,stamp,head,problem,present,base,repeats"
        + sql
        + f" ORDER BY {order},id"
    )
    if assessment:
        return assessment.filter(db.execute(query, args), status, page)
    count = db.execute("SELECT COUNT(*)" + sql, args).fetchone()[0]
    rows = db.execute(
        query + " LIMIT 48 OFFSET ?",
        [*args, max(0, page - 1) * 48],
    )
    return {"count": count, "items": [dict(r) for r in rows]}


def check_image(row):
    path = safe(row["folder"], row["path"])
    if not row["present"] or digest(path) != row["digest"]:
        raise ValueError("Кадр изменился, обновите индекс")
    return path


def gallery(app, cat):
    from .impact import Assessment

    workers = BoundedSemaphore(2)
    cache = cat.data / "thumbs"
    cache.mkdir(exist_ok=True)

    @app.get("/api/images")
    def images(
        q: str = "",
        root: int = 0,
        page: int = 1,
        sort: str = "name",
        source: str = "",
        caption: str = "",
        folder: str = "",
        missing: bool = False,
        status: str = "",
        researched: bool = False,
    ):
        with cat.open() as db:
            if status:
                db.execute("BEGIN")
                with app.state.kb.open() as kdb:
                    return search(
                        db,
                        q,
                        root,
                        page,
                        sort,
                        source,
                        caption,
                        folder,
                        missing,
                        Assessment(db, kdb),
                        status,
                        researched,
                    )
            return search(
                db,
                q,
                root,
                page,
                sort,
                source,
                caption,
                folder,
                missing,
                researched=researched,
            )

    @app.get("/api/suggest")
    def suggest(prefix: str):
        key = canonical_tag(prefix).casefold()
        with cat.open() as db:
            return [
                r[0]
                for r in db.execute(
                    """SELECT DISTINCT tag FROM tags
                WHERE tag>=? AND tag<? ORDER BY tag LIMIT 12""",
                    (key, key + chr(0x10FFFF)),
                )
            ]

    @app.get("/api/picture/{image}")
    def picture(image: int, thumb: bool = False):
        with cat.open() as db:
            row = frame(db, image)
        with workers:
            target = cache / (row["digest"] + ".jpg")
            if thumb and target.is_file():
                return Response(target.read_bytes(), media_type="image/jpeg")
            path = check_image(row)
            if not thumb:
                with Image.open(path) as im:
                    return Response(
                        path.read_bytes(),
                        media_type=Image.MIME.get(
                            im.format, "application/octet-stream"
                        ),
                    )
            with Image.open(path) as im:
                im.thumbnail((400, 400))
                buf = BytesIO()
                oriented(im).convert("RGB").save(buf, "JPEG", quality=86)
                data = buf.getvalue()
            try:
                with target.open("xb") as f:
                    f.write(data)
            except FileExistsError:
                pass
            return Response(data, media_type="image/jpeg")

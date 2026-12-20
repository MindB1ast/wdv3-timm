"""Batch edits are atomic. TXT publication is journalled per file."""

import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel

from .catalog import FORMATS, canonical_tag, caption, frame, revision, safe, split
from .gallery import check_image
from .history import state_for, writable


class Selection(BaseModel):
    items: dict[int, int]


class Batch(Selection):
    remove: str = ""
    add: str = ""
    apply: bool = False


class Publish(Selection):
    directory: str = ""
    choice: Literal["disk", "local"] | None = None
    expected: str | None = None


def edit_batch(db, batch):
    remove = {canonical_tag(t).casefold() for t in split(batch.remove)}
    group = uuid4().hex
    changes = []
    for image, stamp in batch.items.items():
        row = writable(db, image, stamp)
        state = state_for(db, image, row["head"])
        before = state["tags"]
        after = [t for t in before if canonical_tag(t).casefold() not in remove]
        seen = {canonical_tag(t).casefold() for t in after}
        for tag in split(batch.add):
            key = canonical_tag(tag).casefold()
            if key not in seen:
                after.append(tag)
                seen.add(key)
        changes.append({"path": row["path"], "before": before, "after": after})
        if batch.apply and before != after:
            revision(
                db, image, dict(state, tags=after), "Группа", row["head"], batch=group
            )
    return {"changes": changes, "batch": group if batch.apply else None}


def undo(db, group):
    rows = db.execute(
        "SELECT id,image,parent FROM versions WHERE batch=?", (group,)
    ).fetchall()
    if not rows:
        raise ValueError("Нет изменений для отмены")
    for vid, image, parent in rows:
        row = frame(db, image)
        if row["ro"] or not row["present"] or row["head"] != vid:
            raise ValueError("После групповой правки версия изменилась")
        revision(
            db,
            image,
            state_for(db, image, parent),
            "Отмена группы",
            vid,
            restored=parent,
        )


def sidecar(row):
    path = check_image(row)
    target = safe(row["folder"], Path(row["path"]).with_suffix(".txt"))
    if target.name.lower().endswith(".negative.txt"):
        raise ValueError("Защищённое имя TXT")
    for other in path.parent.iterdir():
        if (
            other.stem.casefold() == path.stem.casefold()
            and other.suffix.lower() in FORMATS | {".txt"}
            and other not in (path, target)
        ):
            raise ValueError("Неоднозначный TXT")
    return target


def destination(cat, db, directory, row):
    if not directory:
        return sidecar(row)
    root = Path(directory)
    if not root.is_absolute() or not root.is_dir() or root != root.resolve():
        raise ValueError("Выберите существующую отдельную папку")
    for other in [
        cat.data,
        *(Path(r[0]) for r in db.execute("SELECT path FROM roots")),
    ]:
        if root.is_relative_to(other) or other.is_relative_to(root):
            raise ValueError("Экспорт должен быть вне датасетов и каталога приложения")
    return safe(root, Path(row["path"]).with_suffix(".txt"))


def recover(cat):
    with cat.open(True) as db:
        for entry in db.execute(
            "SELECT * FROM writes WHERE status='pending'"
        ).fetchall():
            row = frame(db, entry["image"])
            status = "interrupted"
            try:
                path = Path(entry["target"])
                if path.resolve() == path and caption(path)[0] == entry["after_hash"]:
                    if path == Path(row["folder"], row["path"]).with_suffix(".txt"):
                        db.execute(
                            "UPDATE images SET base=?,stamp=stamp+1,problem='' WHERE id=?",
                            (entry["after_hash"], row["id"]),
                        )
                    status = "recovered"
            except (OSError, ValueError):
                pass
            db.execute("UPDATE writes SET status=? WHERE id=?", (status, entry["id"]))


def publish(cat, image, stamp, options):
    with cat.open(True) as db:
        row = writable(db, image, stamp)
        state = state_for(db, image, row["head"])
        path = destination(cat, db, options.directory, row)
        if options.directory and path.exists():
            raise ValueError("Файл уже существует")
        previous, text = caption(path)
        local = ", ".join(state["tags"])
        if not options.directory and previous != row["base"]:
            if not options.choice or options.expected != previous:
                return {
                    "id": image,
                    "status": "Конфликт TXT",
                    "disk": text,
                    "local": local,
                    "expected": previous,
                }
            use_disk = options.choice == "disk"
            revision(
                db,
                image,
                {"tags": split(text), "text": text},
                "Внешний TXT",
                activate=use_disk,
                author="disk",
            )
            if use_disk:
                db.execute(
                    "UPDATE images SET base=?,problem='' WHERE id=?", (previous, image)
                )
                return {"id": image, "status": "Версия с диска импортирована"}
        if state.get("stale"):
            raise ValueError("Сначала сверьте итог в редакторе")
        data = local.encode()
        after = sha256(data).hexdigest()
        wid = db.execute(
            """INSERT INTO writes(image,version,target,before_hash,after_hash,status)
            VALUES(?,?,?,?,?,'pending')""",
            (image, row["head"], str(path), previous, after),
        ).lastrowid
    with cat.open(True) as db:
        writable(db, image, stamp)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            tmp = Path(temp.name)
            temp.write(data)
        try:
            check_image(row)
            if (
                destination(cat, db, options.directory, row) != path
                or caption(path)[0] != previous
            ):
                raise ValueError("Файл изменился во время записи")
            if previous is None:
                os.link(tmp, path)
            else:
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        if not options.directory:
            db.execute(
                "UPDATE images SET base=?,stamp=stamp+1,problem='' WHERE id=?",
                (after, image),
            )
        db.execute("UPDATE writes SET status='done' WHERE id=?", (wid,))
    return {"id": image, "status": str(path)}


def changes(app, cat):
    recover(cat)

    @app.post("/api/batch")
    def batch(options: Batch):
        with cat.open(True) as db:
            return edit_batch(db, options)

    @app.post("/api/undo")
    def revert(group: str):
        with cat.open(True) as db:
            undo(db, group)

    @app.post("/api/publish")
    def write(options: Publish):
        results = []
        with cat.lock:
            for image, stamp in options.items.items():
                try:
                    result = publish(cat, image, stamp, options)
                except (ValueError, OSError) as exc:
                    recover(cat)
                    result = {"id": image, "status": str(exc)}
                results.append(result)
        return results

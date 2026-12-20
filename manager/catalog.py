"""Local index. Every revision belongs to one occurrence of an image."""

import json
import os
import sqlite3
import threading
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageOps

from Scripts.tag_names import canonical_tag

from .migrations import (
    JOURNAL, OPTIMIZER, OPTIMIZER_ACTIVATION, OPTIMIZER_DATA, OPTIMIZER_EVALUATION,
    OPTIMIZER_MEMORY, PROVENANCE,
)

SCHEMA = (
    """
BEGIN IMMEDIATE;
CREATE TABLE roots(id INTEGER PRIMARY KEY,path TEXT UNIQUE,ro INTEGER,issues TEXT DEFAULT '[]');
CREATE TABLE images(id INTEGER PRIMARY KEY,root INTEGER REFERENCES roots,path TEXT,digest TEXT,
 width INTEGER,height INTEGER,orientation INTEGER,repeats INTEGER,problem TEXT,
 present INTEGER,base TEXT,head INTEGER,stamp INTEGER DEFAULT 0, UNIQUE(root,path,digest));
CREATE INDEX paths ON images(root,path);
CREATE TABLE versions(id INTEGER PRIMARY KEY,image INTEGER REFERENCES images,parent INTEGER REFERENCES versions,
 kind TEXT,scope TEXT,author TEXT,created TEXT DEFAULT CURRENT_TIMESTAMP,state TEXT,batch TEXT);
CREATE INDEX history ON versions(image,id);
CREATE TABLE tags(version INTEGER REFERENCES versions,source TEXT,region TEXT,tag TEXT);
CREATE INDEX names ON tags(tag,version);
CREATE INDEX scopes ON tags(version,source,tag);
CREATE TABLE writes(id INTEGER PRIMARY KEY,image INTEGER,version INTEGER,target TEXT,before_hash TEXT,
 after_hash TEXT,status TEXT);
"""
    + PROVENANCE
    + JOURNAL
    + OPTIMIZER
    + "\n".join(statement + ";" for statement in OPTIMIZER_DATA)
    + "\n".join(statement + ";" for statement in OPTIMIZER_EVALUATION)
    + "\n".join(statement + ";" for statement in OPTIMIZER_MEMORY)
    + "\n".join(statement + ";" for statement in OPTIMIZER_ACTIVATION)
    + """
PRAGMA user_version=8;
COMMIT;
"""
)
FORMATS = {".png", ".jpeg", ".jpg", ".webp", ".bmp"}


def oriented(im):
    try:
        return ImageOps.exif_transpose(im)
    except (SyntaxError, ValueError):
        return im


def safe(root, relative):
    root = Path(root)
    path = root / relative
    if path.resolve() != path or not path.is_relative_to(root) or ".." in path.parts:
        raise ValueError("Недопустимый путь или ссылка")
    return path


def one(db, sql, *params):
    row = db.execute(sql, params).fetchone()
    if row is None:
        raise ValueError("Запись не найдена")
    return dict(row)


def frame(db, image):
    return one(
        db,
        """SELECT images.*,roots.ro,roots.path AS folder FROM images
        JOIN roots ON roots.id=images.root WHERE images.id=?""",
        image,
    )


def digest(path):
    with path.open("rb") as stream:
        from hashlib import file_digest

        return file_digest(stream, "sha256").hexdigest()


def caption(path):
    if not path.exists():
        return None, ""
    data = path.read_bytes()
    return sha256(data).hexdigest(), data.decode("utf-8-sig")


def split(text):
    return [t.strip() for t in text.replace("\n", ",").split(",") if t.strip()]


def revision(
    db,
    image,
    state,
    kind,
    parent=None,
    scope="",
    batch=None,
    activate=True,
    author="local",
    trace=None,
    restored=None,
):
    vid = db.execute(
        """INSERT INTO versions(image,parent,kind,scope,author,state,batch)
        VALUES(?,?,?,?,?,?,?)""",
        (
            image,
            parent,
            kind,
            scope,
            author,
            json.dumps(state, ensure_ascii=False),
            batch,
        ),
    ).lastrowid
    for key, region in {"": state, **state.get("regions", {})}.items():
        db.executemany(
            "INSERT INTO tags VALUES(?,?,?,?)",
            (
                (vid, region.get("source", ""), key, canonical_tag(tag).casefold())
                for tag in region["tags"]
            ),
        )
    from .lineage import register

    register(db, vid, parent, kind, scope, state, trace, restored)
    if activate:
        db.execute("UPDATE images SET head=?,stamp=stamp+1 WHERE id=?", (vid, image))
    return vid


class Catalog:
    def __init__(self, data):
        self.data = Path(data).resolve()
        self.data.mkdir(parents=True, exist_ok=True)
        self.file = self.data / "catalog.sqlite3"
        self.lock = threading.Lock()
        self.progress = {}
        with self.open() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if not version and not db.execute("SELECT 1 FROM sqlite_master").fetchone():
                db.executescript(SCHEMA)
            elif version != 8:
                raise ValueError("Неизвестная версия каталога")
            db.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def open(self, write=False):
        with closing(sqlite3.connect(self.file, timeout=30)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db

    def register(self, path, ro=True):
        if not Path(path).is_absolute():
            raise ValueError("Нужен абсолютный путь")
        root = Path(path).resolve(strict=True)
        if (
            not root.is_dir()
            or root.is_relative_to(self.data)
            or self.data.is_relative_to(root)
        ):
            raise ValueError("Выберите отдельный каталог изображений")
        with self.open(True) as db:
            for existing in db.execute("SELECT path FROM roots"):
                other = Path(existing[0])
                if other != root and (
                    other.is_relative_to(root) or root.is_relative_to(other)
                ):
                    raise ValueError("Пересечение с подключённой папкой")
            db.execute(
                """INSERT INTO roots(path,ro) VALUES(?,?)
                ON CONFLICT(path) DO UPDATE SET ro=excluded.ro""",
                (str(root), ro),
            )
            return one(db, "SELECT id FROM roots WHERE path=?", str(root))["id"]

    def scan(self, rid):
        with self.lock:
            self.progress = {"root": rid, "count": 0}
            try:
                with self.open(True) as db:
                    root = Path(
                        one(db, "SELECT path FROM roots WHERE id=?", rid)["path"]
                    )
                    safe(root, ".")
                    issues = []
                    db.execute("UPDATE images SET present=0 WHERE root=?", (rid,))

                    def fail(error):
                        raise error

                    for directory, dirs, names in os.walk(root, onerror=fail):
                        folder = Path(directory)
                        dirs[:] = sorted(
                            d
                            for d in dirs
                            if not d.startswith(".")
                            and not d.endswith(".package")
                            and (folder / d).resolve() == folder / d
                        )
                        groups = {}
                        for name in sorted(names):
                            p = folder / name
                            if p.suffix.lower() in FORMATS | {".txt"}:
                                groups.setdefault(p.stem.casefold(), []).append(p)
                        for group in groups.values():
                            pics = [p for p in group if p.suffix.lower() in FORMATS]
                            texts = [p for p in group if p not in pics]
                            if not pics:
                                issues.append(
                                    f"Без изображения: {texts[0].relative_to(root)}"
                                )
                            for p in pics:
                                rel = p.relative_to(root)
                                try:
                                    safe(root, rel)
                                    self.index(
                                        db,
                                        rid,
                                        p,
                                        rel,
                                        len(pics) > 1 or len(texts) > 1,
                                        texts,
                                    )
                                    self.progress["count"] += 1
                                except (OSError, ValueError) as e:
                                    issues.append(f"{rel}: {e}")
                    issues.extend(
                        f"{p}: {msg}"
                        for p, msg in db.execute(
                            "SELECT path,problem FROM images WHERE root=? AND present AND problem!=''",
                            (rid,),
                        )
                    )
                    db.execute(
                        "UPDATE roots SET issues=? WHERE id=?",
                        (json.dumps(issues), rid),
                    )
            finally:
                self.progress = {}

    @staticmethod
    def index(db, rid, p, rel, ambiguous, texts):
        key = (rid, rel.as_posix(), digest(p))
        problem = "Неоднозначный TXT" if ambiguous else ""
        h = None
        text = ""
        if texts and not ambiguous:
            try:
                txt = safe(p.parent, texts[0].name)
                if txt != p.with_suffix(".txt"):
                    raise ValueError("Проверьте регистр имени TXT")
                h, text = caption(txt)
            except (OSError, ValueError) as e:
                problem = str(e)
        try:
            with Image.open(p) as im:
                try:
                    orientation = im.getexif().get(274, 1)
                except (SyntaxError, ValueError):
                    orientation = 1
                    problem = problem or "Некорректный EXIF"
                w, height = im.size[::-1] if orientation in (5, 6, 7, 8) else im.size
        except (OSError, ValueError, Image.DecompressionBombError):
            w, height, orientation, problem = 0, 0, 1, "Ошибка изображения"
        repeat = p.parent.name.partition("_")[0]
        db.execute(
            """INSERT OR IGNORE INTO images(root,path,digest,width,height,orientation,repeats,base)
            VALUES(?,?,?,?,?,?,?,?)""",
            (
                *key,
                w,
                height,
                orientation,
                int(repeat) if repeat.isdecimal() and len(repeat) < 10 else None,
                h,
            ),
        )
        row = one(db, "SELECT * FROM images WHERE root=? AND path=? AND digest=?", *key)
        if not row["head"]:
            revision(
                db, row["id"], {"tags": split(text), "text": text}, "TXT", author="disk"
            )
        elif row["base"] != h and not problem:
            problem = "TXT изменён извне"
        db.execute(
            "UPDATE images SET present=1,problem=? WHERE id=?", (problem, row["id"])
        )

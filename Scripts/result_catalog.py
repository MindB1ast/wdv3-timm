"""Versioned, per-image results in an existing local ArtifactStore."""
from base64 import b64decode, b64encode
from collections import Counter
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3

from .artifact_store import (ArtifactStore, RESULT_SCHEMA_VERSION, StoreError,
                             _store_metadata, canonical_bytes, check_id, read_blob, sha256)
from .result_package import ResultPackage, SCHEMA_VERSION


_SCHEMA = (
    """CREATE TABLE result_images (
        image_key TEXT PRIMARY KEY NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL)""",
    """CREATE TABLE result_snapshots (
        seq INTEGER PRIMARY KEY AUTOINCREMENT, snapshot_id TEXT NOT NULL UNIQUE,
        image_key TEXT NOT NULL REFERENCES result_images, image_path TEXT,
        policy_digest TEXT NOT NULL, payload TEXT NOT NULL)""",
    "CREATE INDEX result_versions ON result_snapshots(image_key, seq)",
    "CREATE INDEX result_paths ON result_snapshots(image_path, seq)",
    """CREATE TABLE result_regions (
        snapshot_id TEXT NOT NULL REFERENCES result_snapshots(snapshot_id),
        region_key TEXT NOT NULL, parent_key TEXT, source TEXT NOT NULL,
        stage TEXT NOT NULL, bbox TEXT NOT NULL,
        PRIMARY KEY(snapshot_id, region_key),
        FOREIGN KEY(snapshot_id, parent_key) REFERENCES result_regions(snapshot_id, region_key)
            DEFERRABLE INITIALLY DEFERRED)""",
    "CREATE INDEX result_sources ON result_regions(source, snapshot_id, region_key)",
    """CREATE TABLE result_tags (
        snapshot_id TEXT NOT NULL REFERENCES result_snapshots(snapshot_id),
        region_key TEXT, scope TEXT NOT NULL CHECK(scope IN ('full','merged','local','aggregate')),
        kind TEXT NOT NULL CHECK(kind IN ('accepted','raw')),
        category TEXT NOT NULL, tag TEXT NOT NULL, score REAL,
        CHECK((scope IN ('local','aggregate')) = (region_key IS NOT NULL)),
        FOREIGN KEY(snapshot_id, region_key) REFERENCES result_regions(snapshot_id, region_key))""",
    "CREATE INDEX result_tag_lookup ON result_tags(tag, kind, snapshot_id, region_key)",
    "CREATE INDEX result_region_tags ON result_tags(snapshot_id, region_key)",
    """CREATE TABLE result_assets (
        snapshot_id TEXT NOT NULL REFERENCES result_snapshots(snapshot_id),
        region_key TEXT, kind TEXT NOT NULL CHECK(kind IN ('image','mask')), digest TEXT NOT NULL,
        CHECK((kind='mask') = (region_key IS NOT NULL)),
        FOREIGN KEY(snapshot_id, region_key) REFERENCES result_regions(snapshot_id, region_key))""",
    "CREATE UNIQUE INDEX result_asset_owner ON result_assets(snapshot_id, coalesce(region_key,''))",
)


def _tags(image):
    def rows(record, scope, region_key=None):
        if not record:
            return
        for kind, values in (("accepted", record), ("raw", record.get("raw_scores") or {})):
            for category in ("general", "character", "ratings"):
                for tag, score in values.get(category, {}).items():
                    yield (image["snapshot_id"], region_key, scope, kind, category, tag, score)

    yield from rows(image["full_image"], "full")
    yield from rows(image["merged"], "merged")
    for region in image["regions"]:
        for scope in ("local", "aggregate"):
            yield from rows(region[scope], scope, region["region_key"])


def _regions(image):
    for region in image["regions"]:
        yield (image["snapshot_id"], region["region_key"], region["parent_key"],
               region["source"], region["stage"], json.dumps(region["bbox"]))


def _assets(image):
    if image["image_png"] is not None:
        yield (image["snapshot_id"], None, "image", image["image_png"])
    for region in image["regions"]:
        if region["mask"] is not None:
            yield (image["snapshot_id"], region["region_key"], "mask", region["mask"]["sha256"])


def _index_image(db, image):
    snapshot = image["snapshot_id"]
    if db.execute("SELECT 1 FROM result_snapshots WHERE snapshot_id=?", (snapshot,)).fetchone():
        return
    db.execute("INSERT INTO result_images VALUES (?,?,?) ON CONFLICT(image_key) DO NOTHING",
               (image["image_key"], *image["image_size"]))
    source = image["image_source"]
    db.execute("""INSERT INTO result_snapshots(snapshot_id,image_key,image_path,policy_digest,payload)
                  VALUES (?,?,?,?,?)""",
               (snapshot, image["image_key"], source["dataset_relative_path"] or source["path"],
                image["policy_digest"], canonical_bytes(image).decode()))
    db.executemany("INSERT INTO result_regions VALUES (?,?,?,?,?,?)", _regions(image))
    db.executemany("INSERT INTO result_tags VALUES (?,?,?,?,?,?,?)", _tags(image))
    db.executemany("INSERT INTO result_assets VALUES (?,?,?,?)", _assets(image))


class ResultReader:
    """Open the store directory without creating or migrating any files."""

    def __init__(self, store_path):
        self.root = Path(store_path).expanduser().resolve()

    @contextmanager
    def _reader(self):
        uri = (self.root / "index.sqlite3").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=30)) as db:
            db.execute("BEGIN")
            metadata = _store_metadata(db)
            if not metadata or not db.execute("SELECT 1 FROM metadata WHERE name='result_schema'").fetchone():
                raise StoreError("No saved result catalog in this store")
            if json.loads((self.root / "store.json").read_bytes()) != metadata:
                raise StoreError("Store marker/index mismatch")
            yield db

    def find(self, *, image=None, source=None, tag=None, kind="accepted",
             latest=False, limit=20, offset=0):
        """Newest first. latest selects the current version before tag/source filtering."""
        if type(limit) is not int or not 1 <= limit <= 500 or type(offset) is not int or offset < 0:
            raise StoreError("Expected limit 1..500 and nonnegative offset")
        if kind not in ("raw", "accepted"):
            raise StoreError("Expected raw or accepted")
        predicates, params = [], []
        if image is not None:
            predicates.append("(s.image_key=? OR s.image_path=?)")
            params.extend((image, image))
        if latest:
            predicates.append("s.seq=(SELECT max(seq) FROM result_snapshots WHERE image_key=s.image_key)")
        if tag is not None:
            match = "SELECT 1 FROM result_tags t WHERE t.snapshot_id=s.snapshot_id AND t.tag=? AND t.kind=?"
            params.extend((tag, kind))
            if source is not None:
                match += """ AND EXISTS (SELECT 1 FROM result_regions r WHERE r.snapshot_id=t.snapshot_id
                            AND r.region_key=t.region_key AND r.source=?)"""
                params.append(source)
            predicates.append(f"EXISTS ({match})")
        elif source is not None:
            predicates.append("EXISTS (SELECT 1 FROM result_regions WHERE snapshot_id=s.snapshot_id AND source=?)")
            params.append(source)
        where = " WHERE " + " AND ".join(predicates) if predicates else ""
        query = """SELECT s.seq,s.snapshot_id,s.image_key,s.image_path,s.policy_digest,
                   (SELECT count(*) FROM result_regions WHERE snapshot_id=s.snapshot_id) AS regions,
                   (SELECT count(*) FROM result_assets WHERE snapshot_id=s.snapshot_id AND kind='mask') AS masks
                   FROM result_snapshots s""" + where + " ORDER BY s.seq DESC LIMIT ? OFFSET ?"
        with self._reader() as db:
            db.row_factory = sqlite3.Row
            page = [dict(row) for row in db.execute(query, (*params, limit, offset))]
            verified = set()
            for row in page:
                image = self._checked_image(db, row["snapshot_id"])
                for _, _, _, digest in _assets(image):
                    if digest not in verified:
                        read_blob(self.root, digest)
                        verified.add(digest)
            return page

    @staticmethod
    def _checked_image(db, snapshot_id):
        row = db.execute("""SELECT s.payload,s.image_key,s.policy_digest,s.image_path,i.width,i.height
                            FROM result_snapshots s JOIN result_images i USING(image_key)
                            WHERE s.snapshot_id=?""", (check_id(snapshot_id),)).fetchone()
        if row is None:
            raise StoreError("Unknown snapshot: " + snapshot_id)
        image = json.loads(row[0])
        origin = image["image_source"]
        if (image["snapshot_id"] != snapshot_id or tuple(row[1:]) != (
                image["image_key"], image["policy_digest"], origin["dataset_relative_path"] or origin["path"],
                *image["image_size"])):
            raise StoreError("Snapshot reference mismatch")
        for table, expected in (("result_regions", _regions(image)), ("result_assets", _assets(image)),
                                ("result_tags", _tags(image))):
            records = db.execute(f"SELECT * FROM {table} WHERE snapshot_id=?", (snapshot_id,))
            if Counter(map(tuple, records)) != Counter(expected):
                raise StoreError(f"Broken {table} references")

        return image

    def load(self, snapshot_id: str) -> ResultPackage:
        with self._reader() as db:
            image = self._checked_image(db, snapshot_id)

        def asset(digest):
            return b64encode(read_blob(self.root, digest)).decode("ascii")

        if image["image_png"] is not None:
            image["image_png"] = asset(image["image_png"])
        for region in image["regions"]:
            mask = region["mask"]
            if mask is not None:
                mask["png"] = asset(mask["sha256"])
        return ResultPackage.from_json(canonical_bytes(
            {"schema_version": SCHEMA_VERSION, "images": [image]}).decode())


class ResultCatalog(ResultReader):
    def __init__(self, store: ArtifactStore):
        super().__init__(store.root)
        self.store = store
        with store.transaction() as db:
            _store_metadata(db)
            if not db.execute("SELECT 1 FROM metadata WHERE name='result_schema'").fetchone():
                for statement in _SCHEMA:
                    db.execute(statement)
                db.execute("INSERT INTO metadata VALUES ('result_schema', ?)", (str(RESULT_SCHEMA_VERSION),))

    def save(self, package: ResultPackage, operation_id: str, *, report=None) -> list[str]:
        try:
            refs = self._publish(package, operation_id)
        except Exception as exc:
            if report is not None:
                report.append(dict(kind="catalog", operation_id=operation_id, status="failed", error=str(exc)))
            raise
        if report is not None:
            report.append(dict(kind="catalog", operation_id=operation_id, status="complete", snapshots=refs))
        return refs

    def _publish(self, package: ResultPackage, operation_id: str) -> list[str]:
        """Publish all frames together. Return snapshot IDs in input order."""
        if not isinstance(operation_id, str) or not operation_id.strip():
            raise StoreError("operation_id is required")
        if not isinstance(package, ResultPackage):
            raise StoreError("Expected a ResultPackage")
        images = package.data()["images"]
        if not images:
            raise StoreError("Cannot publish an empty package")
        refs = [image["snapshot_id"] for image in images]
        request = sha256(canonical_bytes({"result_package_v1": refs}))
        # Replace base64 only in the private copy, before taking the SQLite writer lock.
        for image in images:
            if image["image_png"] is not None:
                image["image_png"] = self.store.put_blob(b64decode(image["image_png"], validate=True))
            for region in image["regions"]:
                mask = region["mask"]
                if mask is not None:
                    digest = self.store.put_blob(b64decode(mask.pop("png"), validate=True))
                    if digest != mask["sha256"]:
                        raise StoreError("Mask checksum mismatch")
        with self.store.transaction() as db:
            _store_metadata(db)
            prior = db.execute("SELECT request_hash,state,result FROM operations WHERE operation_id=?",
                               (operation_id,)).fetchone()
            if prior:
                if prior != (request, "complete", canonical_bytes(refs).decode()):
                    raise StoreError("operation_id conflict: different result package")
                return refs
            for image in images:
                _index_image(db, image)
            db.execute("INSERT INTO operations VALUES (?,?,'complete',?)",
                       (operation_id, request, canonical_bytes(refs).decode()))
        return refs


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Просмотр сохранённых результатов без запуска моделей")
    parser.add_argument("dataset", type=Path, help="Папка датасета или каталог с index.sqlite3")
    parser.add_argument("--snapshot", help="Открыть конкретный snapshot_id вместо списка")
    parser.add_argument("--image", help="Точный путь из image_path или image_key")
    parser.add_argument("--source")
    parser.add_argument("--tag")
    parser.add_argument("--kind", choices=("accepted", "raw"), default="accepted")
    parser.add_argument("--latest", action="store_true")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    root = args.dataset.expanduser()
    reader = ResultReader(root if (root / "index.sqlite3").is_file() else root / ".wdv3")
    try:
        if args.snapshot:
            result = reader.load(args.snapshot).data()["images"][0]
            result.pop("image_png")
            for region in result["regions"]:
                if region["mask"]:
                    region["mask"].pop("png")
        else:
            result = reader.find(image=args.image, source=args.source, tag=args.tag, kind=args.kind,
                                 latest=args.latest, limit=args.limit, offset=args.offset)
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

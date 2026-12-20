"""Operator-only, offline correction of the sealed 4+4 preflight."""

import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from manager import optimizer_data as data
from manager.catalog import Catalog
from manager.optimizer_contract import canonical, digest, snapshot_digest, validate_profile, validate_snapshot
from manager.optimizer_evaluation import _vocabulary

from .dot_research_selection import label_sha256


class CorrectionError(ValueError):
    pass


def _require(ok):
    if not ok:
        raise CorrectionError("Нарушена фиксация пилота")


def vocabulary_sha256(profile, raw):
    tagger = validate_profile(profile)["tagger"]
    _vocabulary(raw)
    value = sha256(raw).hexdigest()
    _require(tagger["model"] == "animetimm/caformer_b36.dbv4-full" and tagger["labels_sha256"] == value)
    return value


def _check_catalog(db, copies):
    # This isolated preflight has no run, grant, evaluation or other state.
    # Reject unexpected history rather than filtering or resetting it.
    expected = {
        "optimizer_splits": copies, "optimizer_snapshots": copies,
        "optimizer_split_frames": 8 * copies, "optimizer_verified_pixels": 4,
    }
    _require(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok")
    _require(db.execute("PRAGMA foreign_key_check").fetchone() is None)
    for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        quoted = table.replace('"', '""')
        _require(db.execute(f'SELECT count(*) FROM "{quoted}"').fetchone()[0] == expected.pop(table, 0))
    _require(not expected)


def _verify(db, split, manifest, frames_dir, vocabulary, parent=None):
    data.assert_search_open(db, split)
    record = data._split(db, split)
    rows = {r["frame_id"]: r for r in db.execute(
        "SELECT * FROM optimizer_split_frames WHERE split=?", (split,)
    )}
    entries = manifest["accepted"]
    _require(len(rows) == len(entries) == 8 and set(rows) == {e["file_name"] for e in entries})
    frames = []
    for entry in entries:  # The source digest binds original manifest order.
        name = entry["file_name"]
        row = rows[name]
        frame = json.loads(row["frame_body"])
        _require(name == frame["id"] and Path(name).name == name and ":" not in name)
        _require(frame["image_sha256"] == row["image_sha256"] == entry["file_sha256"])
        _require(frame["pixel_sha256"] == entry["pixel_sha256"])
        _require(frame["label_status"] == manifest["reference"]["status"] == "unverified")
        _require(frame["label_sha256"] == row["label_sha256"] == entry["label_sha256"]
                 == label_sha256(entry["general_tags"]))
        frames.append(frame)
    source = {"schema_version": 1, "vocabulary_sha256": vocabulary, "frames": frames}
    verified = data.verify_pixels(source, lambda name: (frames_dir / name).read_bytes())
    _require(verified["frames"] == frames and len(data._unique_pixels(frames)) == 8)
    assignments = []
    for key, members, history in data._groups(db, frames):
        _require(len(members) == 1)
        row = rows[members[0]["id"]]
        _require(row["group_key"] == key and history == {row["part"]})
        assignments.append((key, row["part"], members))
    assignments.sort()
    search = data.search_snapshot(db, split)
    closed = [group[0] for _, part, group in assignments if part == "closed"]
    _require(len(search["frames"]) == len(closed) == 4 and search["vocabulary_sha256"] == vocabulary)
    subset = validate_snapshot(data._subset(source, closed))
    closed_digest = snapshot_digest(subset)
    stored = db.execute("SELECT body FROM optimizer_snapshots WHERE digest=?", (closed_digest,)).fetchone()
    _require(stored and stored[0] == canonical(subset))
    expected = {
        "schema_version": 1, "vocabulary_sha256": vocabulary,
        "source_digest": snapshot_digest(verified), "closed_snapshot": closed_digest,
        "groups": [(key, part) for key, part, _ in assignments],
    }
    if parent is not None:
        expected["parent"] = parent
    else:
        _require(record["manifest_digest"] == manifest["split_digest"] and split == manifest["split_id"])
    _require(record["source_digest"] == expected["source_digest"] and record["closed_snapshot"] == closed_digest)
    _require(record["body"] == canonical(expected) and record["manifest_digest"] == digest(expected))
    return verified, assignments, search


def _pinned(path, pin):
    raw = path.read_bytes()
    _require(sha256(raw).hexdigest() == pin)
    return raw


def _publish(root, destination, split, profile, csv, db_pin, manifest_pin):
    source = root / "manager" / "catalog.sqlite3"
    manifest_path = root / "manifest.json"
    manifest = json.loads(_pinned(manifest_path, manifest_pin))
    parent = {"split": split, "manifest_digest": manifest["split_digest"]}
    old = manifest["reference"]["vocabulary_sha256"]
    new = vocabulary_sha256(json.loads(profile.read_bytes()), csv.read_bytes())
    _require(old != new and destination.parent == source.parent.parent and not destination.exists())

    def check_inputs():
        # immutable=1 is safe only for the pinned, quiescent single-file catalog.
        _require(list(source.parent.iterdir()) == [source])
        _pinned(source, db_pin)
        _pinned(manifest_path, manifest_pin)
        _require(vocabulary_sha256(json.loads(profile.read_bytes()), csv.read_bytes()) == new)

    def original(db):
        return _verify(db, split, manifest, root / "frames", old)

    check_inputs()
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "manager"
        stage.mkdir()
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro&immutable=1", uri=True)) as src:
            src.row_factory = sqlite3.Row
            _check_catalog(src, 1)
            before = original(src)
            with closing(sqlite3.connect(stage / source.name)) as target:
                src.backup(target)
        verified, assignments, search = before
        corrected = verified | {"vocabulary_sha256": new}
        with Catalog(stage).open(True) as db:
            _check_catalog(db, 1)
            child = data._persist_split(db, corrected, assignments, "dot-vocabulary-4.1.2a", parent=parent)
        with Catalog(stage).open() as db:
            _check_catalog(db, 2)
            _require(original(db) == before)
            result = _verify(db, child, manifest, root / "frames", new, parent)
            _require(result == (corrected, assignments, search | {"vocabulary_sha256": new}))
            receipt = {"split_id": child, "search_digest": snapshot_digest(result[2])}
        check_inputs()
        _require(not destination.exists())
        stage.rename(destination)
        return receipt


def publish(root, destination, split, profile, csv, *, db_pin, manifest_pin):
    """Return only the new split and search digest. Never log private loader errors."""
    try:
        return _publish(Path(root).resolve(), Path(destination).absolute(), split,
                        Path(profile), Path(csv), db_pin, manifest_pin)
    except Exception:
        raise CorrectionError("Проверка производного снимка не пройдена") from None

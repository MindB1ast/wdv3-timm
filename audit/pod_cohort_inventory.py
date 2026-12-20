"""Private, offline preflight of the 959816 v3 cache. No pixel or registry proof."""
import argparse
import hashlib
import json
import os
import sqlite3
import stat
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from audit import danbooru_cohort as cohort
from manager.optimizer_contract import digest
from manager.optimizer_data import REVEALED_PILOT_IMAGE_SHA256
from manager.pod_metrics import label_sha256
from manager.pod_preparation_groups import Candidate, Inventory, Post, Prior, inventory_receipt
from wdv3_server.contract import is_hex, require
from wdv3_server.manifest import FORMATS, MIB, Original, schedule


def _stat(path, directory=False):
    info = path.lstat()
    require(not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    if directory:
        require(stat.S_ISDIR(info.st_mode))
    else:
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
    return info


def _read(path, *, original=None, expected_md5=None):
    info = _stat(path)
    require(0 < info.st_size <= 32 * MIB)
    if original:
        require(info.st_size == original.size)
    with path.open("rb") as stream:
        require(os.path.samestat(info, os.fstat(stream.fileno())))
        if original:
            md5, sha = hashlib.md5(), hashlib.sha256()
            remaining = original.size
            while remaining:
                block = stream.read(min(remaining, 256 << 10))
                require(block)
                md5.update(block)
                sha.update(block)
                remaining -= len(block)
            require(md5.hexdigest() == expected_md5 and sha.hexdigest() == original.image_sha256)
            raw = None
        else:
            raw = stream.read(info.st_size)
            require(len(raw) == info.st_size)
        require(not stream.read(1))
        after = _stat(path)
        require(os.path.samestat(info, after) and info.st_mtime_ns == after.st_mtime_ns)
        return raw


def _unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs))
    return obj


def _parse(raw):
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique)


def _load(path):
    return _parse(_read(path))


def _positive(value):
    require(type(value) is int and value > 0)
    return value


def _index(rows, field="id"):
    require(type(rows) is list)
    result = {}
    for row in rows:
        key = row[field]
        if field == "key":
            require(type(key) is str and str(_positive(int(key))) == key)
        else:
            _positive(key)
        require(key not in result)
        result[key] = row
    return result


def _mapping(obj, field="id"):
    require(type(obj) is dict)
    rows = _index(list(obj.values()), field)
    require({str(i): r for i, r in rows.items()} == obj)
    return rows


def _snapshot(root):
    local = _load(root / "inventory.json")
    api = _load(root / "inventory-api-v3.json")
    first = _mapping(local["first"], "post_id")
    old = _mapping(local["local"])
    current = _mapping(api["current"])
    require(len(first) == 492 and len(old) == 911 and old.keys() == current.keys())
    require(first.keys() <= old.keys() and local["edits_only"] == sorted(old.keys() - first.keys()))
    require(all(r["version"] == 1 and r["updater_id"] == cohort.USER for r in first.values()))
    verified = cohort.reconcile(dict(first=first, local=old, edits_only=local["edits_only"]),
                                list(current.values()))
    require(api["complete"] is True and verified["complete"])
    require(api["reasons"] == {str(i): v for i, v in verified["reasons"].items()})
    require(api["counts"] == verified["counts"] and api["changes"] == verified["changes"])
    eligible = {i: current[i] for i, reason in verified["reasons"].items() if reason == "candidate"}
    require(len(eligible) == 301)
    return current, api["previous"], eligible


def _history(root, current, previous, *, verify_history):
    raw = _read(root / "ancestors-v3.json")
    ancestors = _parse(raw)["rows"]
    require(type(ancestors) is list and len(ancestors) == 48)
    directory = root / "parent-checks"
    _stat(directory, directory=True)
    receipts = {}
    for path in directory.iterdir():
        if path.suffix.casefold() == ".json":
            name = path.name.casefold()
            require(name not in receipts)
            receipts[name] = path
    require(receipts)
    cohort.verify_parent_receipt(_load(receipts[max(receipts)]), raw)
    extra = _load(root / "prior-local-v3.json")
    rows = _load(root / "prior-identities-v3.json")["rows"]
    require(type(rows) is list and len(rows) == 14 and type(previous) is list)
    require(all(_positive(i) for i in previous))
    prior = []
    for row in rows:
        p = Prior(row["md5"], row["file_sha256"], row["pixel_sha256"],
                  row.get("post_id"), row.get("staged_sha256"))
        require(is_hex(p.md5) and is_hex(p.image_sha256, 64) and is_hex(p.pixel_sha256, 64))
        if p.post_id is None:
            require(row["source"] == "local-shinobu" and p.staged_sha256 is None)
        else:
            require(row["source"] == "danbooru" and _positive(p.post_id))
        prior.append(p)
    history = {p.post_id: p.md5 for p in prior if p.post_id is not None}
    require(len(history) == 12 and len({p.image_sha256 for p in prior}) == 14)
    require({p.md5 for p in prior if p.post_id is None} == set(extra["files"]))
    staged = [p.staged_sha256 for p in prior if p.staged_sha256 is not None]
    require(len(staged) == 4 and set(staged) == REVEALED_PILOT_IMAGE_SHA256)
    cohort.validate_links(list(current.values()), previous, history, ancestors, extra)
    if verify_history:
        require(history == cohort.historical_posts())
        require(extra == cohort.local_links())
    posts = {r["id"]: Post(r["id"], r["parent_id"], r.get("md5"))
             for r in [*current.values(), *ancestors, *extra["rows"]]}
    return tuple(posts[i] for i in sorted(posts)), tuple(sorted(prior, key=lambda p: p.image_sha256))


def _cache(root, eligible):
    stage = _load(root / "stage-v3.json")
    require(stage["complete"] is False and type(stage["files"]) is dict)
    sizes = _index(_load(root / "sizes-v3.json")["rows"])
    geometry = _index(_load(root / "geometry-api-v3.json")["rows"])
    headers = _index(_load(root / "geometry-headers-checked.json")["rows"], "key")
    require(sizes.keys() == eligible.keys() and len(geometry) == 298 and len(headers) == 297)
    excluded = {}
    expected = {}
    static = set()
    for i, post in eligible.items():
        md5, ext = post["md5"], post["file_ext"]
        require(is_hex(md5) and sizes[i]["md5"] == md5)
        size = _positive(sizes[i]["file_size"])
        require(post["file_url"] == f"https://cdn.donmai.us/original/{md5[:2]}/{md5[2:4]}/{md5}.{ext}")
        if ext in ("mp4", "webm"):
            excluded[str(i)] = dict(reason="not_static", md5=md5)
            continue
        static.add(i)
        geo = geometry[i]
        require(ext in FORMATS and geo["file_ext"] == ext and geo["md5"] == md5)
        width, height = _positive(geo["image_width"]), _positive(geo["image_height"])
        if size > 32 * MIB:
            excluded[str(i)] = dict(reason="too_large", md5=md5)
            continue
        expected[str(i)] = (size, width, height)
    require(static == geometry.keys() and excluded == stage["excluded"])
    require(expected.keys() == stage["files"].keys() == headers.keys())

    folder = root / "frames"
    _stat(folder, directory=True)
    names = set()
    for path in folder.iterdir():
        _stat(path)
        if path.suffix.casefold() != ".part":
            names.add(path.name)
    require(names == {f"{key}.{eligible[int(key)]['file_ext']}" for key in expected})
    candidates = []
    for key in sorted(expected, key=int):
        i = int(key)
        post = eligible[i]
        sha = stage["files"][key]
        ref = digest(["cohort-v3-prepare", i, sha])[:32]
        size, width, height = expected[key]
        # Already cached: plan upload, never delegate retrieval to the CDN.
        original = Original(ref, sha, size, post["file_ext"], width, height)
        header = headers[key]
        require(_positive(header["pixels"]) == original.pixels and header["fmt"] == FORMATS[original.ext])
        _read(folder / f"{i}.{original.ext}", original=original, expected_md5=post["md5"])
        tags = post["tag_string_general"].split()
        require(tags)
        candidates.append(Candidate(i, original, label_sha256(tags)))
    return tuple(candidates)


@dataclass(frozen=True, repr=False)
class Preflight:
    inventory: Inventory
    receipt: dict
    report: dict


def _directory(path):
    path = Path(path)
    require(".." not in path.parts and not path.drive.startswith("\\\\"))
    path = path.absolute()
    for directory in (*reversed(path.parents), path):
        _stat(directory, directory=True)
    return path


def _catalog_snapshot(path):
    # immutable prevents SQLite from creating sidecars. Never ignore pending writes.
    for suffix in ("-wal", "-journal"):
        try:
            require(_stat(path.with_name(path.name + suffix)).st_size == 0)
        except FileNotFoundError:
            pass
    info = _stat(path)
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _validate_catalog(inventory, catalog):
    path = Path(catalog)
    path = _directory(path.parent) / path.name
    before = _catalog_snapshot(path)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        require(db.execute("PRAGMA query_only").fetchone() == (1,))
        inventory.validate(db)
    require(before == _catalog_snapshot(path))


def _direct_prior(candidate, md5, prior):
    """Only original bytes prove identity; partial or conflicting links fail closed."""
    sha = candidate.original.image_sha256
    matches = [p for p in prior if candidate.post_id == p.post_id or md5 == p.md5
               or sha in (p.image_sha256, p.staged_sha256)]
    if not matches:
        return False
    require(len(matches) == 1)
    row = matches[0]
    require(sha == row.image_sha256 and md5 == row.md5 and row.post_id in (None, candidate.post_id))
    return True


def check_inventory(root, vocabulary_sha256, *, trusted_catalog=None, verify_history=False):
    """Return private planning inputs; only report is suitable for display."""
    phase = "root"
    try:
        require(is_hex(vocabulary_sha256, 64))
        root = _directory(root)
        phase = "snapshot"
        current, previous, eligible = _snapshot(root)
        phase = "history"
        require(type(verify_history) is bool)
        posts, prior = _history(root, current, previous, verify_history=verify_history)
        phase = "cache"
        cached = _cache(root, eligible)
        phase = "planning"
        # A relative's pixels can link otherwise unrelated re-encodings to history.
        candidates = tuple(c for c in cached if not _direct_prior(c, current[c.post_id]["md5"], prior))
        require(candidates and len({c.original.ref for c in candidates}) == len(candidates))
        receipt = inventory_receipt(posts, prior, candidates, vocabulary_sha256)
        inventory = Inventory(posts, prior, candidates, vocabulary_sha256, digest(receipt))
        groups = inventory.components({})
        incomplete = {groups[p.id] for p in posts if p.md5 is None}
        require(all(groups[i] not in incomplete for i in eligible))
        known_prior = sum(groups[c.post_id] == 0 for c in candidates)
        originals = tuple(c.original for c in candidates)
        ranges = [schedule(originals[i:i + 128]) for i in range(0, len(originals), 128)]
        if trusted_catalog is not None:
            phase = "registry"
            _validate_catalog(inventory, trusted_catalog)
        report = dict(status="preliminary", authorized=False, eligible=len(eligible),
                      registry="checked" if trusted_catalog is not None else "unchecked",
                      history="checked" if verify_history else "unchecked",
                      cached=len(cached), excluded=len(eligible) - len(cached),
                      direct_prior_excluded=len(cached) - len(candidates), plannable=len(candidates),
                      prior_group=known_prior, usable_upper_bound=len(candidates) - known_prior,
                      sessions=len(ranges), ranges=sum(map(len, ranges)),
                      bytes=sum(e.size for e in originals), pixels=sum(e.pixels for e in originals),
                      inventory_sha256=inventory.commitment,
                      inventory_receipt_sha256=inventory.inventory_receipt_sha256)
        return Preflight(inventory, receipt, report)
    except Exception:
        raise ValueError(phase) from None


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("arguments")


def main(argv=None):
    parser = _Parser(prog="pod_cohort_inventory", allow_abbrev=False)
    parser.add_argument("--root", required=True)
    parser.add_argument("--vocabulary-sha256", required=True)
    parser.add_argument("--trusted-catalog")
    parser.add_argument("--verify-history", action="store_true")
    parser.add_argument("--check-only", action="store_true", required=True)
    try:
        args = parser.parse_args(argv)
        report = check_inventory(args.root, args.vocabulary_sha256, trusted_catalog=args.trusted_catalog,
                                 verify_history=args.verify_history).report
    except ValueError as exc:
        print(json.dumps(dict(status="rejected", authorized=False, phase=str(exc))))
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

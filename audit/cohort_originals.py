"""Sequential, restartable collection; all artifacts stay on the operator host."""
import hashlib
import io
import re
import time
import urllib.error
import urllib.request
from collections import Counter

import psutil
from PIL import Image

from audit import danbooru_cohort as c
from audit import dot_research_selection as selection
from manager.optimizer_data import image_identity


def memory(required=0):
    for attempt in range(13):
        free = psutil.virtual_memory().available
        if free >= (768 << 20) + required:
            return free
        if attempt < 12:
            time.sleep(5)
    raise selection.SelectionError("low_memory", "reserve")


def fetch(url, timeout):
    time.sleep(1.1)
    return selection._default_opener(url, timeout)


def video(post):
    ext = post["file_ext"]
    if ext not in selection.STATIC_EXTS and ext not in ("mp4", "webm"):
        raise selection.SelectionError("unknown_format", "unsupported extension")
    md5 = post["md5"]
    if not re.fullmatch("[a-f0-9]{32}", md5) or post["file_url"] != (
            f"https://cdn.donmai.us/original/{md5[:2]}/{md5[2:4]}/{md5}.{ext}"):
        raise selection.SelectionError("bad_url", "original")
    return ext in ("mp4", "webm")


def original_path(post, folder):
    if video(post):
        raise selection.SelectionError("not_static", "video")
    ext = post["file_ext"]
    return folder / f"{int(post['id'])}.{ext}"


def acquire(post, folder, opener=fetch):
    path = original_path(post, folder)
    md5, ext = post["md5"], post["file_ext"]

    def checked(url, timeout):
        memory(64 << 20)
        cached = False
        if path.exists() and path.stat().st_size <= selection.MAX_FILE_BYTES:
            data = path.read_bytes()
            cached = hashlib.md5(data).hexdigest() == md5
        if not cached:
            data = opener(url, timeout)
        if len(data) > selection.MAX_FILE_BYTES:
            raise selection.SelectionError("too_large", "limit")
        if data.lstrip()[:1] == b"<":
            raise selection.SelectionError("html", "challenge")
        if hashlib.md5(data).hexdigest() != md5:
            raise selection.SelectionError("md5_mismatch", "file")
        # A low-memory interruption after transport must not require another GET.
        if not cached:
            folder.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(data)
            tmp.replace(path)
        with Image.open(io.BytesIO(data)) as img:
            if img.format != {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "webp": "WEBP"}[ext]:
                raise selection.SelectionError("bad_format", "format")
            memory(img.width * img.height * 24)
            animated = getattr(img, "n_frames", 1) > 1
            if animated:
                for index in range(img.n_frames):
                    img.seek(index)
                    img.load()
        if ext == "png":
            with Image.open(io.BytesIO(data)) as check:
                check.verify()
        if animated:
            raise selection.SelectionError("not_static", "animation")
        return data

    tmp = path.with_suffix(".part")
    entry = selection.download_one(post, tmp, opener=checked, available_bytes=memory)
    tmp.replace(path)
    entry["file_name"] = path.name
    return entry


def prior_identity(path):
    with Image.open(path) as img:
        memory(img.width * img.height * 24 + path.stat().st_size)
    raw = path.read_bytes()
    info = image_identity(raw)
    return dict(md5=hashlib.md5(raw).hexdigest(), file_sha256=info["image_sha256"],
                pixel_sha256=info["pixel_sha256"])


def prior():
    extra = c.read(c.ROOT / "prior-local-v3.json")
    if extra != c.local_links():
        raise ValueError
    history = c.historical_posts()
    rows = []
    for path, frame in c.local_sources():
        identity = prior_identity(path)
        if (identity["file_sha256"] != frame["image_sha256"]
                or identity["pixel_sha256"] != frame["pixel_sha256"]):
            raise ValueError
        rows.append(dict(identity, source="local-shinobu"))
    originals = {}
    for path in c.SOURCE.glob("*/*.jpg"):
        with path.open("rb") as stream:
            originals[hashlib.file_digest(stream, "md5").hexdigest()] = path
    for r in c.read(c.SOURCE / "reference.json"):
        original = originals[history[r["post"]]]
        identity = prior_identity(original)
        blind = prior_identity(c.SOURCE / "Blind" / r["filename"])
        if identity["pixel_sha256"] != blind["pixel_sha256"]:
            raise ValueError
        rows.append(dict(identity, source="danbooru", post_id=r["post"],
                         staged_sha256=blind["file_sha256"]))
    dot = c.TEMP / c.DOT
    for old in c.read(dot / "manifest.json")["accepted"]:
        actual = prior_identity(dot / "frames" / old["file_name"])
        if any(old[key] != value for key, value in actual.items()):
            raise ValueError
        rows.append(dict(actual, source="danbooru", post_id=old["post_id"]))
    return rows


def groups(posts, previous, old, entries):
    """Connected components including excluded parents and virtual prior nodes."""
    roots = {}

    def root(key):
        while roots.setdefault(key, key) != key:
            key = roots[key]
        return key

    def join(a, b):
        a, b = root(a), root(b)
        roots[max(a, b)] = min(a, b)

    for i in previous:
        join(0, i)
    seen = {}
    for i, row in ([(r["id"], r) for r in posts] + [(0, r) for r in old] +
                   [(r["post_id"], r) for r in entries]):
        if row.get("parent_id"):
            join(i, row["parent_id"])
        for field in ("md5", "file_sha256", "pixel_sha256"):
            if row.get(field):
                join(i, seen.setdefault((field, row[field]), i))
    return {r["id"]: root(r["id"]) for r in posts}


def checked_components(posts, previous, old, entries, candidates):
    known = {r["id"] for r in posts}
    if not set(candidates).union(previous) <= known or any(r["post_id"] not in known for r in entries):
        raise ValueError
    components = groups(posts, previous, old, entries)
    missing = {r["id"] for r in posts if not r.get("md5")}
    incomplete = {components[i] for i in missing}
    if 0 in incomplete or any(components[i] in incomplete for i in candidates):
        raise ValueError("unresolved component intersects protected inputs")
    exclusions = [{"post_id": i, "group": group,
                   "reason": "missing_md5" if i in missing else "linked_missing_md5"}
                  for i, group in sorted(components.items()) if group in incomplete]
    return components, exclusions


def linked(snapshot, old, entries):
    evidence = c.read(c.ROOT / "prior-local-v3.json")
    ancestors = c.read(c.ROOT / "ancestors-v3.json")["rows"]
    current = list(snapshot["current"].values())
    c.validate_links(current, snapshot["previous"], c.historical_posts(), ancestors, evidence)
    extra = evidence["rows"]
    posts = current + extra + ancestors
    eligible = {int(i) for i, reason in snapshot["reasons"].items() if reason == "candidate"}
    return checked_components(posts, snapshot["previous"] + [r["id"] for r in extra], old, entries, eligible)


def oversized(snapshot):
    videos = {key for key, reason in snapshot["reasons"].items() if reason == "candidate"
              and video(snapshot["current"][key])}
    path = c.ROOT / "sizes-v3.json"
    if not path.exists():
        return set()
    rows = c.read(path)["rows"]
    expected = {key for key, value in snapshot["reasons"].items() if value == "candidate"}
    if len(rows) != len(expected) or {str(r["id"]) for r in rows} != expected:
        raise ValueError
    result = set()
    for row in rows:
        key = str(row["id"])
        post = snapshot["current"][key]
        if row["md5"] != post["md5"] or type(row["file_size"]) != int or row["file_size"] <= 0:
            raise ValueError
        if post["file_ext"] in selection.STATIC_EXTS and row["file_size"] > selection.MAX_FILE_BYTES:
            result.add(key)
    evidence = c.ROOT / "exclusions-api-v3.json"
    if evidence.exists():
        confirmed = c.read(evidence)["rows"]
        sizes = {str(r["id"]): r["file_size"] for r in rows}
        if len(confirmed) != len(videos | result) or {str(r["id"]) for r in confirmed} != videos | result:
            raise ValueError
        for r in confirmed:
            key = str(r["id"])
            if (r["file_size"] != sizes[key] or any(r[k] != snapshot["current"][key][k]
                    for k in ("id", "file_ext", "md5", "rating", "is_deleted", "uploader_id"))):
                raise ValueError
    return result


def local_only(url, timeout):
    raise selection.SelectionError("missing_original", "offline")


def stage_file(post, path, source):
    memory(4 << 20)
    if source:
        stream = source.open("rb")
    else:
        time.sleep(1.1)
        request = urllib.request.Request(post["file_url"], headers={"User-Agent": "WDV3-cohort/1.0"})
        stream = urllib.request.build_opener(selection._NoRedirect).open(request, timeout=30)
    temp = path.with_suffix(".part")
    checksum = hashlib.md5()
    with stream, temp.open("wb") as target:
        while chunk := stream.read(128 << 10):
            if target.tell() + len(chunk) > selection.MAX_FILE_BYTES:
                raise selection.SelectionError("too_large", "limit")
            checksum.update(chunk)
            target.write(chunk)
    if checksum.hexdigest() != post["md5"]:
        raise ValueError
    temp.replace(path)


def stage():
    """Cache eligible original bytes only. No completeness or split claim."""
    root = c.ROOT
    snapshot = c.read(root / "inventory-api-v3.json")
    rows = list(snapshot["current"].values())
    verified = c.reconcile(c.local_inventory(), rows)
    if not snapshot["complete"] or not verified["complete"] or (root / "manager-v2").exists():
        raise ValueError
    extra = c.local_links()
    if extra != c.read(root / "prior-local-v3.json"):
        raise ValueError
    if {str(i): v for i, v in verified["reasons"].items()} != snapshot["reasons"]:
        raise ValueError
    eligible = {i for i, status in verified["reasons"].items() if status == "candidate"}
    _, exclusions = linked(snapshot, [dict(md5=m) for m in extra["files"]], [])
    c.save(root / "excluded-ancestors-v3.json", exclusions)
    local = {}
    for path in c.SOURCE.glob("*/*.jpg"):
        with path.open("rb") as stream:
            local[hashlib.file_digest(stream, "md5").hexdigest()] = path
    folder = root / "frames"
    folder.mkdir(exist_ok=True)
    status = root / "stage-v3.json"
    result = c.read(status) if status.exists() else dict(complete=False, files={})
    excluded = result.setdefault("excluded", {})
    large = oversized(snapshot)
    for i in sorted(eligible):
        post = verified["current"][i]
        if video(post):
            excluded[str(i)] = dict(reason="not_static", md5=post["md5"])
            continue
        path = original_path(post, folder)
        if str(i) in large:
            excluded[str(i)] = dict(reason="too_large", md5=post["md5"])
            c.save(status, result)
            continue
        src = local.get(post["md5"])
        if path.is_file():
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "md5").hexdigest() == post["md5"]:
                    src = path
        if src != path:
            try:
                stage_file(post, path, src)
            except selection.SelectionError as exc:
                if exc.reason != "too_large":
                    raise
                excluded[str(i)] = dict(reason=exc.reason, md5=post["md5"])
                c.save(status, result)
                continue
        excluded.pop(str(i), None)
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if result["files"].get(str(i)) != sha:
            result["files"][str(i)] = sha
            c.save(status, result)
    c.save(status, result)
    print("cached originals", len(result["files"]), "excluded", len(excluded))


def validated(post, folder, opener):
    for attempt in range(2):
        try:
            return acquire(post, folder, opener)
        except selection.SelectionError as exc:
            if exc.reason != "low_memory" or attempt:
                raise


def decisions(snapshot, entries, components):
    reasons = snapshot["reasons"].copy()
    labels = {}
    for row in entries:
        labels.setdefault(row["pixel_sha256"], set()).add(row["label_sha256"])
    seen = set()
    for row in sorted(entries, key=lambda x: x["post_id"]):
        key = str(row["post_id"])
        if reasons[key] != "candidate":
            raise ValueError
        pixel = row["pixel_sha256"]
        if not components[row["post_id"]]:
            reasons[key] = "prior_group"
        elif len(labels[pixel]) != 1:
            reasons[key] = "label_conflict"
        elif pixel in seen:
            reasons[key] = "duplicate"
        else:
            reasons[key] = "verified"
        seen.add(pixel)
    return reasons


def recheck_saved():
    """Offline diagnostic, never promotes an incomplete collection."""
    root = c.ROOT
    snapshot = c.read(root / "inventory-api-v3.json")
    path = root / "offline-check-v2.json"
    result = dict(entries=[], complete=False)
    for key, post in snapshot["current"].items():
        if snapshot["reasons"].get(key) != "candidate":
            continue
        if not (root / "frames" / f"{int(key)}.{post['file_ext']}").is_file():
            continue
        try:
            result["entries"].append(validated(post, root / "frames", local_only))
        except selection.SelectionError as exc:
            result["paused"] = exc.reason
            c.save(path, result)
            raise
        c.save(path, result)
    print("offline verified", len(result["entries"]))


def check_receipts():
    """Verify legacy receipts against files and the new uploader facts without decoding."""
    root = c.ROOT
    snapshot = c.read(root / "inventory-api-v3.json")
    verified = c.reconcile(c.local_inventory(), list(snapshot["current"].values()))
    if not verified["complete"]:
        raise ValueError
    old = c.read(root / "collection.json")
    records = old["entries"]
    expected = {key for key, reason in old["reasons"].items() if reason == "verified"}
    if len(records) != len(expected) or {str(r["post_id"]) for r in records} != expected:
        raise ValueError
    for row in records:
        key = str(row["post_id"])
        post = snapshot["current"][key]
        path = root / "frames" / f"{int(key)}.{post['file_ext']}"
        if (verified["reasons"][int(key)] != "candidate" or row["file_name"] != path.name
                or path.stat().st_size != row["bytes"] or post["md5"] != row["md5"]
                or selection.label_sha256(post["tag_string_general"].split()) != row["label_sha256"]):
            raise ValueError
        for alg, field in (("md5", "md5"), ("sha256", "file_sha256")):
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, alg).hexdigest() != row[field]:
                    raise ValueError
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError
            image.verify()
    print("verified receipts", len(records))


def collect(*, offline=False):
    root = c.ROOT
    if (root / "manager-v2").exists():
        raise ValueError
    snapshot = c.read(root / "inventory-api-v3.json")
    if not snapshot["complete"]:
        raise ValueError
    old = prior()
    linked(snapshot, old, [])
    large = oversized(snapshot)
    staged = {}
    for path in c.SOURCE.glob("*/*.jpg"):
        with path.open("rb") as stream:
            staged[hashlib.file_digest(stream, "md5").hexdigest()] = path
    journal = root / "collection-v2.json"
    existing = c.read(journal) if journal.exists() else {}
    if existing.get("complete"):
        raise ValueError
    cached = {str(r["post_id"]): r for r in existing.get("entries", [])}
    reasons = snapshot["reasons"].copy()
    report = dict(complete=False, reasons=reasons, prior=old)

    def checkpoint():
        report["entries"] = list(cached.values())
        c.save(journal, report)

    for key in sorted(reasons, key=int):
        if reasons[key] != "candidate":
            continue
        if key in large:
            reasons[key] = "too_large"
            continue
        try:
            post = snapshot["current"][key]
            source = staged.get(post["md5"])
            opener = (lambda url, timeout: source.read_bytes()) if source else (local_only if offline else fetch)
            cached[key] = validated(post, root / "frames", opener)
            reasons[key] = "verified"
        except selection.SelectionError as exc:
            reasons[key] = exc.reason
            if exc.reason != "not_static":
                checkpoint()
                raise
            cached.pop(key, None)
        except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
            reasons[key] = f"http_{exc.code}" if isinstance(exc, urllib.error.HTTPError) else "transport_or_decode"
            checkpoint()
            raise
        checkpoint()
        if len(cached) % 25 == 0:
            print(len(cached), flush=True)
    entries = list(cached.values())
    components, report["excluded_ancestors"] = linked(snapshot, old, entries)
    final = decisions(snapshot, entries, components)
    for entry in entries:
        entry["group"] = str(components[entry["post_id"]])
    for key, value in final.items():
        if value == "candidate":
            if reasons[key] not in ("not_static", "too_large"):
                raise ValueError
            final[key] = reasons[key]
    report.update(complete=True, finished=c.now(), reasons=final)
    checkpoint()
    print(dict(Counter(final.values())))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    try:
        stage() if args.stage else collect(offline=args.offline)
    except Exception:
        raise SystemExit("Collection paused; check aggregate reasons.") from None

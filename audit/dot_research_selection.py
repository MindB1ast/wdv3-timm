"""Reproducible pre-measurement selection of new Danbooru originals (4.1.1).

Fixes (before any measurement) the collection snapshot, eligibility
criteria, deterministic ordering and split parameters for the new pilot:
rating ``g`` only, static originals only, eight independent groups
(distinct md5, then pixel-unique), excluding previously revealed frames
and their copies. Downloads are allowed only from the official Danbooru
CDN over HTTPS without credentials or redirects, with md5/format/size
checks, one file at a time. The private manifest (post ids, hashes,
labels) is written only into the isolated work directory outside git.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path

SEED = "dot-research-af-20261218-v1"
STATIC_EXTS = {"jpg", "jpeg", "png", "webp"}
CDN_HOST = "cdn.donmai.us"
MAX_FILE_BYTES = 32 * 1024 * 1024
SELECTION_COUNT = 8


class SelectionError(ValueError):
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def _order_key(post_id) -> str:
    return hashlib.sha256(f"{SEED}:{post_id}".encode("utf-8")).hexdigest()


def select_candidates(posts, *, revealed_md5: set[str]) -> dict:
    """Deterministic eligibility + ranking. No results are consulted."""
    excluded: dict[str, int] = {}

    def skip(reason):
        excluded[reason] = excluded.get(reason, 0) + 1

    eligible = []
    for post in posts:
        if not isinstance(post, dict):
            skip("malformed")
            continue
        if post.get("is_deleted"):
            skip("deleted")
            continue
        if post.get("rating") != "g":
            skip("rating_not_g")
            continue
        ext = str(post.get("file_ext") or "").lower()
        if ext not in STATIC_EXTS:
            skip("not_static")
            continue
        md5 = str(post.get("md5") or "").lower()
        if len(md5) != 32 or any(c not in "0123456789abcdef" for c in md5):
            skip("bad_md5")
            continue
        if md5 in revealed_md5:
            skip("revealed_copy")
            continue
        url = str(post.get("file_url") or "")
        if not url.startswith(f"https://{CDN_HOST}/original/"):
            skip("bad_url")
            continue
        general = str(post.get("tag_string_general") or "").split()
        if not general:
            skip("no_general_tags")
            continue
        eligible.append(post)

    # Exact file copies share md5: keep the smallest post id per md5 group.
    by_md5: dict[str, dict] = {}
    for post in eligible:
        md5 = str(post["md5"]).lower()
        current = by_md5.get(md5)
        if current is None or int(post["id"]) < int(current["id"]):
            by_md5[md5] = post
    dup_groups = len(eligible) - len(by_md5)
    ranked = sorted(by_md5.values(), key=lambda p: (_order_key(p["id"]), int(p["id"])))
    return {
        "seed": SEED,
        "criteria": {
            "rating": "g",
            "static_exts": sorted(STATIC_EXTS),
            "deleted_excluded": True,
            "ordering": "sha256(seed:id) ascending, then id",
            "grouping": "distinct md5 (smallest id), then pixel-unique on download",
            "count": SELECTION_COUNT,
            "split": {"closed_fraction": 0.5, "seed": SEED, "search": 4, "closed": 4},
        },
        "excluded_counts": excluded,
        "duplicate_md5_groups": dup_groups,
        "ranked_ids": [int(p["id"]) for p in ranked],
        "ranked_posts": ranked,
    }


def label_sha256(general_tags) -> str:
    text = " ".join(sorted(set(general_tags)))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise SelectionError("redirect", "redirects are not allowed for originals")


def _default_opener(url: str, timeout: float) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "wdv3-local-selection/1"})
    opener = urllib.request.build_opener(_NoRedirect)
    with opener.open(request, timeout=timeout) as response:
        length = response.headers.get("Content-Length")
        if length is not None and int(length) > MAX_FILE_BYTES:
            raise SelectionError("too_large", "declared size exceeds limit")
        return response.read(MAX_FILE_BYTES + 1)


def download_one(post, dest: Path, *, opener=_default_opener, timeout: float = 30.0,
                 available_bytes=None) -> dict:
    """Download one original with md5/format/size checks; no redirects."""
    url = str(post.get("file_url") or "")
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname != CDN_HOST or not parts.path.startswith("/original/"):
        raise SelectionError("bad_url", "only official Danbooru CDN originals are allowed")
    if parts.username or parts.password or parts.query:
        raise SelectionError("bad_url", "credentials/query in URL are not allowed")
    if available_bytes is not None and available_bytes() < 768 * 1024 * 1024:
        raise SelectionError("low_memory", "available RAM below 768 MiB reserve; stopped before download")
    data = opener(url, timeout)
    if len(data) > MAX_FILE_BYTES:
        raise SelectionError("too_large", "file exceeds size limit")
    if hashlib.md5(data).hexdigest() != str(post["md5"]).lower():
        raise SelectionError("md5_mismatch", "downloaded bytes do not match collection md5")
    from manager.optimizer_data import image_identity

    try:
        identity = image_identity(data)
    except Exception:
        raise SelectionError("bad_format", "downloaded bytes are not a decodable image") from None
    ext = str(post.get("file_ext") or "").lower()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return {
        "post_id": int(post["id"]),
        "file_name": dest.name,
        "file_sha256": hashlib.sha256(data).hexdigest(),
        "md5": str(post["md5"]).lower(),
        "pixel_sha256": identity["pixel_sha256"],
        "width": identity["width"],
        "height": identity["height"],
        "bytes": len(data),
        "label_sha256": label_sha256(str(post.get("tag_string_general") or "").split()),
        "general_tags": sorted(set(str(post.get("tag_string_general") or "").split())),
        "file_ext": ext,
    }


def accept_downloaded(ranked_posts, dest_dir: Path, *, revealed_pixels: set[str],
                      available_bytes=None, opener=_default_opener) -> dict:
    """Download sequentially until 8 pixel-unique, non-revealed originals."""
    accepted = []
    seen_pixels: set[str] = set()
    skipped_pixel_dupes = 0
    skipped_revealed_pixels = 0
    for post in ranked_posts:
        if len(accepted) >= SELECTION_COUNT:
            break
        entry = download_one(
            post, Path(dest_dir) / f"{post['id']}.{post['file_ext']}",
            opener=opener, available_bytes=available_bytes,
        )
        if entry["pixel_sha256"] in revealed_pixels:
            skipped_revealed_pixels += 1
            Path(dest_dir, entry["file_name"]).unlink(missing_ok=True)
            continue
        if entry["pixel_sha256"] in seen_pixels:
            skipped_pixel_dupes += 1
            Path(dest_dir, entry["file_name"]).unlink(missing_ok=True)
            continue
        seen_pixels.add(entry["pixel_sha256"])
        accepted.append(entry)
    if len(accepted) < SELECTION_COUNT:
        raise SelectionError(
            "insufficient",
            f"only {len(accepted)} pixel-unique originals available, need {SELECTION_COUNT}",
        )
    return {
        "accepted": accepted,
        "skipped_pixel_duplicates": skipped_pixel_dupes,
        "skipped_revealed_pixels": skipped_revealed_pixels,
    }

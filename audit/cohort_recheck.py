"""Read-only operator checks. Print counts only; no publication or CDN traffic."""
import hashlib
from collections import Counter

from audit import danbooru_cohort as c
from audit.cohort_originals import decisions, linked, original_path, oversized, video


def require(value):
    if not value:
        raise ValueError


def restoration(live=False):
    root = c.ROOT
    snapshot = c.read(root / "inventory-api-v3.json")
    current = list(snapshot["current"].values())
    verified = c.reconcile(c.local_inventory(), current)
    require(verified["complete"] and snapshot["complete"])
    require({str(k): v for k, v in verified["reasons"].items()} == snapshot["reasons"])
    local = c.read(root / "prior-local-v3.json")
    require(local == c.local_links())
    old = c.read(root / "prior-identities-v3.json")["rows"]
    for path, frame in c.local_sources():
        with path.open("rb") as stream:
            md5 = hashlib.file_digest(stream, "md5").hexdigest()
        require(any(row["source"] == "local-shinobu" and row["md5"] == md5 and
                    row["pixel_sha256"] == frame["pixel_sha256"] and
                    row["file_sha256"] == frame["image_sha256"] for row in old))
    ancestors = c.read(root / "ancestors-v3.json")["rows"]
    c.validate_links(current, snapshot["previous"], c.historical_posts(), ancestors, local)
    if live:
        auth = c.login()
        ids = sorted(r["id"] for r in ancestors)
        fresh = []
        for start in range(0, len(ids), 50):
            batch = ids[start:start+50]
            query = c.urlencode(dict(tags="status:any id:" + ",".join(map(str, batch)),
                                     only="id,parent_id,md5", limit=50))
            fresh.extend(c.api("/posts.json?" + query, auth))

        def facts(rows):
            return sorted((r["id"], r["parent_id"], r.get("md5")) for r in rows)

        require(facts(fresh) == facts(ancestors))
    print("local", len(local["files"]), "ancestors", len(ancestors), "live", live)
    return snapshot, old


def recheck(live=False):
    snapshot, old = restoration(live)
    root = c.ROOT
    staged = c.read(root / "stage-v3.json")
    candidates = {k for k, v in snapshot["reasons"].items() if v == "candidate"}
    large = oversized(snapshot)
    videos = {k for k in candidates if video(snapshot["current"][k])}
    expected = candidates - large - videos
    require(set(staged["files"]) <= expected)
    for k, reason in staged["excluded"].items():
        require(k in large | videos)
        require(reason == dict(md5=snapshot["current"][k]["md5"],
                               reason="too_large" if k in large else "not_static"))
    for key, sha in staged["files"].items():
        post = snapshot["current"][key]
        path = original_path(post, root / "frames")
        for algo, check in (("md5", post["md5"]), ("sha256", sha)):
            with path.open("rb") as stream:
                require(hashlib.file_digest(stream, algo).hexdigest() == check)
    print("stage", len(staged["files"]), "expected", len(expected),
          "video", len(videos), "oversize", len(large))
    journal = root / "collection-v2.json"
    report = c.read(journal) if journal.exists() else c.read(root / "collection.json")
    entries = report["entries"]
    require(all(staged["files"].get(str(r["post_id"])) == r["file_sha256"] for r in entries))
    groups, excluded = linked(snapshot, old, entries)
    require(excluded == c.read(root / "excluded-ancestors-v3.json"))
    complete = journal.exists() and report["complete"]
    if complete:
        require(report["excluded_ancestors"] == excluded and report["prior"] == old)
        reasons = decisions(snapshot, entries, groups)
        for key in candidates:
            if reasons[key] == "candidate":
                reasons[key] = "too_large" if key in large else "not_static"
        require(report["reasons"] == reasons and set(staged["files"]) == expected)
    print("pixel receipts", len(entries), "complete", complete,
          dict(Counter(r["reason"] for r in excluded)))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-parents", action="store_true")
    args = parser.parse_args()
    try:
        recheck(args.live_parents)
    except Exception:
        raise SystemExit("Recheck incomplete.") from None

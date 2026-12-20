"""Operator-only seal and verification. No grant or agent export is created."""
import hashlib
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from audit import danbooru_cohort as c
from audit.cohort_originals import decisions, linked, local_only, memory, oversized, prior, validated
from audit.dot_research_selection import SelectionError, label_sha256
from audit.dot_research_vocabulary import vocabulary_sha256
from manager import optimizer_data as data
from manager.catalog import Catalog


def require(condition):
    if not condition:
        raise ValueError("cohort verification failed")


def build(state, report, vocabulary):
    require(state["complete"] is True and report["complete"] is True)
    entries = report["entries"]
    require(set(report["reasons"]) == set(state["reasons"]))
    for row in entries:
        require(report["reasons"].get(str(row["post_id"])) in
                {"prior_group", "duplicate", "label_conflict", "verified"})
    require(report["prior"] == prior())
    linked(state, report["prior"], [])
    groups, excluded = linked(state, report["prior"], entries)
    require(report["excluded_ancestors"] == excluded)
    large = oversized(state)
    reasons = decisions(state, entries, groups)
    frames, labels = [], {}
    for row in sorted(entries, key=lambda x: x["post_id"]):
        i = row["post_id"]
        key = str(i)
        require(key not in large)
        post = state["current"][key]
        require(c.classify(post) == "candidate" and post["id"] == i)
        actual = validated(post, c.ROOT / "frames", local_only)
        require(row == dict(actual, group=str(groups[i])))
        require(post["md5"] == row["md5"] and row["file_name"] == f"{i}.{post['file_ext']}")
        tags = sorted(set(post["tag_string_general"].split()))
        require(label_sha256(tags) == row["label_sha256"])
        if reasons[key] == "verified":
            name = row["file_name"]
            frames.append(dict(id=name, image_sha256=row["file_sha256"],
                               pixel_sha256=row["pixel_sha256"], group=str(groups[i]),
                               width=row["width"], height=row["height"],
                               label_status="unverified", label_sha256=row["label_sha256"]))
            labels[name] = dict(general_tags=tags, at=post["at"], updated_at=post["updated_at"])
    for key in reasons:
        if reasons[key] == "candidate":
            if key in large:
                reasons[key] = "too_large"
                continue
            require(report["reasons"][key] == "not_static")
            try:
                validated(state["current"][key], c.ROOT / "frames", local_only)
            except SelectionError as exc:
                require(exc.reason == "not_static")
            else:
                raise ValueError
            reasons[key] = "not_static"
    require(report["reasons"] == reasons)
    return dict(schema_version=1, vocabulary_sha256=vocabulary, frames=frames), labels, reasons


def check_view(db, split, plan):
    actual = {(r["frame_id"], r["part"], r["group_key"])
              for r in db.execute("SELECT * FROM optimizer_split_frames WHERE split=?", (split,))}
    require(actual == {(f["id"], part, group) for group, part, frames in plan for f in frames})
    counts = Counter(part for _, part, _ in actual)
    closed = sum(part == "closed" for _, part, _ in plan)
    require(not counts["analysis"] and closed == round(len(plan)*0.2))
    access = data.AccessContext("api", split)
    view = data.safe_split_view(db, access)
    search = {ref for _, ref in data._frames(db, split, "search")}
    require(set(view) == {"frames"} and all(set(f) == {"ref"} for f in view["frames"]))
    require({f["ref"] for f in view["frames"]} == search)
    require(len(search) == counts["search"])
    for _, ref in data._frames(db, split, "closed"):
        try:
            data.resolve_frame(db, access, ref)
        except data.AccessDenied:
            continue
        raise ValueError
    return dict(search=counts["search"], closed_groups=closed, groups=len(plan),
                preliminary=counts["search"] < 100 or closed < 20)


def seal(catalog, originals, snapshot, loader):
    options = dict(load_image=loader, closed_fraction=0.2, seed=str(c.USER))
    with catalog.open(True) as db:
        data.register_pilot_pixels(db, originals)
        _, plan = data.plan_split(db, snapshot, **options)
        split = data.seal_split(db, snapshot, **options)
    with catalog.open() as db:
        counts = check_view(db, split, plan)
    return split, counts


def run():
    root = c.ROOT
    receipt = c.require_parent_receipt()
    destination = root / "manager-v2"
    require(not destination.exists())
    profile = c.read(c.TEMP / "pilot41-6bd1bf5ec3/profiles/full_only_t035.json")
    csv = Path("models/taggers/animetimm/caformer_b36.dbv4-full/selected_tags.csv")
    state = c.read(root / "inventory-api-v3.json")
    inventory = c.read(root / "inventory.json")
    for field in ("first", "local"):
        inventory[field] = {int(k): v for k, v in inventory[field].items()}
    require(inventory == c.local_inventory())
    verified = c.reconcile(inventory, list(state["current"].values()))
    require(verified["complete"] and {str(i): v for i, v in verified["reasons"].items()} == state["reasons"])
    report = c.read(root / "collection-v2.json")
    snapshot, labels, reasons = build(state, report, vocabulary_sha256(profile, csv.read_bytes()))
    lookup = {f["id"]: f for f in snapshot["frames"]}

    def load(name):
        row = lookup[name]
        memory(row["width"] * row["height"] * 24 + (32 << 20))
        raw = (root / "frames" / name).read_bytes()
        require(hashlib.md5(raw).hexdigest() == state["current"][name.split(".")[0]]["md5"])
        return raw

    temp = Path(tempfile.mkdtemp(dir=root))
    try:
        originals = (p.read_bytes() for p in (c.SOURCE / "Blind").glob("*.png"))
        split, counts = seal(Catalog(temp), originals, snapshot, load)
        pins = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                for name in ("inventory.json", "inventory-api-v3.json", "collection-v2.json",
                             "ancestors-v3.json", "prior-local-v3.json")}
        for name in ("sizes-v3.json", "exclusions-api-v3.json"):
            if (root / name).exists():
                pins[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
        require(receipt == c.require_parent_receipt())
        pins[receipt.relative_to(root).as_posix()] = hashlib.sha256(receipt.read_bytes()).hexdigest()
        c.save(temp / "cohort.json", dict(split_id=split, counts=counts, labels=labels,
                                         reasons=reasons, snapshot=snapshot, inputs=pins,
                                         seed=str(c.USER), closed_fraction=0.2, at=c.now()))
        temp.rename(destination)
        print(counts, dict(Counter(reasons.values())))
    finally:
        if temp.exists():
            shutil.rmtree(temp)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviewed", required=True, action="store_true")
    parser.parse_args()
    try:
        run()
    except Exception:
        raise SystemExit("Seal interrupted; no new publication.") from None

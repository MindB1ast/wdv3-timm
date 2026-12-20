"""Offline preparation only. No provider, SSH or inference entry points."""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile


ROOT = Path(__file__).absolute().parents[1]
# Include the files hashed by observed_versions, even for inactive execution paths.
SCRIPTS = """
__init__ artifact_store caption_files cascade cascade_geometry configs custom_rules
detection evidence inference_plan io_utils low_ram_loaders low_ram_mode low_ram_monitor
low_ram_runner mask_ops metric_math model optimizer_evaluation_worker optimizer_executor
optimizer_parity optimizer_queue_worker optimizer_versions persistent_evidence preprocess
region_export region_rule_defaults region_tagging region_window regions sam_config
sam_transformers stage_worker tag_names tag_postprocessing tag_recipes tag_rules tag_utils
tagger_catalog tagger_preprocessing tagger_profile tagger_resources types wdv3_timm workflow_api
"""
COMFY = "cascade cascade_tags config custom_rules evidence nested persistent_runtime processing"
CODE = tuple(sorted([
    *(f"Scripts/{name}.py" for name in SCRIPTS.split()),
    *(f"comfy_{name}.py" for name in COMFY.split()),
    "manager/optimizer_contract.py", "manager/optimizer_planner.py",
    "manager/optimizer_evaluation.py",
    "audit/remote_package_linux.lock", "audit/remote_package_import.py",
    "audit/remote_package.py", "audit/remote_cuda.py", "audit/remote_cuda_groups.py",
    "audit/remote_cuda_models.py",
]))
LIMITS = dict(max_wall_seconds=1800, max_compute_seconds=1200, max_model_calls=200,
              max_model_loads=12, max_crops=512, ram_mib=14336, vram_mib=11264)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _checked_path(path):
    """Reject symlinks, junctions and alternate streams, including ancestors."""
    path = Path(path)
    if ".." in path.parts:
        raise ValueError("parent traversal")
    path = path.absolute()
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        if (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT or ":" in part.name):
            raise ValueError("linked or unsafe path")
    return path, info


def regular(path):
    path, info = _checked_path(path)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("not a private regular file")
    return path


def copy_entry(source, target, expected=None):
    checksum = hashlib.sha256()
    size = 0
    with regular(source).open("rb") as stream:
        if not os.path.samestat(os.fstat(stream.fileno()), regular(source).stat()):
            raise ValueError("source changed")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            while block := stream.read(1024 * 1024):
                checksum.update(block)
                size += out.write(block)
    if not size or (expected is not None and checksum.hexdigest() != expected):
        raise ValueError("empty file or hash mismatch")
    return {"sha256": checksum.hexdigest(), "bytes": size}


WD = "animetimm/caformer_b36.dbv4-full"
REVISION_PATH = ".cache/huggingface/download/config.json.metadata"
YOLO = {"person": "person_yolov8s-seg.pt", "face": "face_yolov9c.pt"}
# Byte pins for the reviewed CAFormer metadata. Never normalize or re-serialize:
# those same bytes participate in the engine's model identity.
CONFIG_PINS = {
    "config.json": "7d37124c2cee13d743a8843a42f623d6e626b625e4eea5876cec7fea06f9270f",
    "preprocess.json": "60c3baca177a4be5513c7bd167c60411393d8af0e0463d6bf2ba3cb43db1a74a",
    "tagger-source.json": "55ac3d56b88dc0bde7e5d0de0ddc0f85c8dc1c9f954a8f0f55405b44a665b9ae",
}


def revision_bytes(profiles):
    """Only the commit already approved in the profiles, never the Hub cache record."""
    revision = profiles["A"]["tagger"]["preprocess"].get("revision")
    if any(p["tagger"]["preprocess"].get("revision") != revision for p in profiles.values()):
        raise ValueError("inconsistent WD revision")
    if revision is None:
        return None
    if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("invalid WD revision")
    return (revision + "\n").encode("ascii")


def _metadata(wd):
    configs = {}
    for name, pin in CONFIG_PINS.items():
        path = regular(wd / name)
        if path.stat().st_size > 512 * 1024:
            raise ValueError("oversized WD metadata")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != pin:
            raise ValueError("unapproved WD metadata")
        configs[name] = json.loads(raw)
    config = configs["config.json"]
    prep = configs["preprocess.json"]
    if (configs["tagger-source.json"] != {"repo_id": WD}
            or config["architecture"] != "caformer_b36"
            or config["num_classes"] != len(set(config["tags"]))
            or len(config["tags"]) != config["num_classes"]
            or config["pretrained_cfg"]["input_size"] != [3, 384, 384]
            or prep["test"] != prep["val"]
            or [item["type"] for item in prep["test"]] != [
                "pad_to_size", "resize", "center_crop", "maybe_to_tensor", "normalize"]):
        raise ValueError("invalid WD settings")


COHORT_SCHEMA = "wdv3-search-batch-v2"
COHORT_OPERATION = "remote-search-cuda-repeat-v1"
MAX_BATCH = 16
MAX_SEARCH = 10000
MAX_INPUT_BYTES = 128 << 20


def batch_range(batch):
    """A partition, never an operator-provided list of filenames."""
    if (type(batch) is not dict or set(batch) != {"total", "width", "index", "attempt"}
            or any(type(v) is not int for v in batch.values())
            or not 1 <= batch["total"] <= MAX_SEARCH or not 1 <= batch["width"] <= MAX_BATCH
            or not 0 <= batch["index"] * batch["width"] < batch["total"]
            or not 1 <= batch["attempt"] <= 10000):
        raise ValueError("invalid search batch")
    start = batch["index"] * batch["width"]
    return range(start, min(start + batch["width"], batch["total"]))


def campaign(plan):
    batch = plan["batch"]
    return hashlib.sha256(canonical([COHORT_SCHEMA, plan["split_sha256"], plan["snapshot_sha256"], batch["total"],
                                     batch["width"], plan["profiles"], plan["limits"]])).hexdigest()


def operation(plan):
    """Shared by the controller, delivered CUDA worker and importer."""
    frames = plan["frames"]
    if type(frames) is not list:
        raise ValueError("invalid frames")
    if plan["kind"] == "pilot" and plan["schema"] == "wdv3-remote-v1":
        if len(frames) != 4 or "batch" in plan:
            raise ValueError("expected four pilot frames")
        return "remote-cuda-v1"
    if (plan["kind"] != "cohort" or plan["schema"] != COHORT_SCHEMA
            or not re.fullmatch("[a-f0-9]{64}", plan["split_sha256"])
            or len(batch_range(plan["batch"])) != len(frames)
            or not re.fullmatch("[a-f0-9]{64}", plan["snapshot_sha256"])
            or plan["device"] != "cuda" or set(plan["profiles"]) != set("ABCDEF")):
        raise ValueError("wrong cohort plan")
    limits = plan["limits"]
    if (set(limits) != set(LIMITS) or any(type(n) is not int or not 0 < n <= LIMITS[k]
                                          for k, n in limits.items())
            or limits["max_model_calls"] < 3*len(frames) + 5 or limits["max_model_loads"] < 3):
        raise ValueError("invalid batch budget")
    for key in ("id", "image_sha256", "pixel_sha256"):
        if len({f[key] for f in frames}) != len(frames):
            raise ValueError("duplicate batch input")
    size = pixels = 0
    for f in frames:
        info = plan["files"]["inputs/" + f["id"]]
        if (not re.fullmatch(r"[a-f0-9]{64}\.[a-z0-9]+", f["id"])
                or info["sha256"] != f["image_sha256"]
                or any(type(v) is not int or v <= 0 for v in (info["bytes"], f["width"], f["height"]))
                or f["width"] * f["height"] > 16_000_000):
            raise ValueError("invalid batch input")
        pixels += f["width"] * f["height"]
        size += info["bytes"]
    if size > MAX_INPUT_BYTES or pixels > 80_000_000:
        raise ValueError("batch too large")
    return COHORT_OPERATION


def split_pin(db, split):
    """Commit to the sealed manifest and the exact search membership, not just pixels."""
    from manager.optimizer_contract import digest
    row = db.execute("SELECT manifest_digest,source_digest,body FROM optimizer_splits WHERE id=?",
                     (split,)).fetchone()
    body = json.loads(row["body"])
    if digest(body) != row["manifest_digest"] or body["source_digest"] != row["source_digest"]:
        raise ValueError("invalid sealed manifest")
    members = [tuple(r) for r in db.execute(
        "SELECT ref,frame_id,group_key,image_sha256,label_sha256,frame_body FROM optimizer_split_frames "
        "WHERE split=? AND part='search' ORDER BY frame_id", (split,))]
    if not members or {r[2] for r in members} != {g for g, part in body["groups"] if part == "search"}:
        raise ValueError("invalid search membership")
    return digest([split, row["manifest_digest"], members])


def _snapshot(catalog, split, snapshot_sha256, *, batch=None):
    from manager import optimizer_data
    from manager.optimizer_contract import snapshot_digest

    uri = regular(Path(catalog) / "catalog.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        optimizer_data.assert_search_open(db, split)
        snapshot = optimizer_data.search_snapshot(db, split)
        if batch is not None:
            seal = split_pin(db, split)
    frames = snapshot["frames"]
    if snapshot_digest(snapshot) != snapshot_sha256:
        raise ValueError("unexpected search snapshot")
    if batch is None:
        if len(frames) != 4:
            raise ValueError("unexpected search snapshot")
    else:
        indices = batch_range(batch)
        if (len(frames) != batch["total"] or
                any(len({f[k] for f in frames}) != len(frames)
                    for k in ("id", "image_sha256", "pixel_sha256"))):
            raise ValueError("wrong cohort size or duplicate input")
        snapshot = dict(snapshot, frames=[frames[i] for i in indices], split_sha256=seal)
    return snapshot


def delivery_profiles(baseline_profile, bounds):
    from manager.dot_research_pilot import build_pilot_profiles
    from manager.optimizer_contract import validate_profile

    baseline = validate_profile(baseline_profile)
    original = build_pilot_profiles(baseline, bounds)
    extras = [d for d in baseline["detectors"] if d["name"] not in YOLO]
    if not extras:
        return original
    if (len(extras) != 1 or extras[0]["name"] != "accessory_sam"
            or extras[0]["kind"] != "sam" or extras[0]["enabled"] is not False):
        raise ValueError("unexpected detector")

    def projected(profile):
        return dict(profile, detectors=[d for d in profile["detectors"] if d["name"] in YOLO])

    delivery = build_pilot_profiles(projected(baseline), bounds)
    for letter in "ABCDEF":
        profile = original[letter]
        if ([d for d in profile["detectors"] if d["name"] not in YOLO] != extras
                or canonical(projected(profile)) != canonical(delivery[letter])):
            raise ValueError("pilot projection changed")
    return delivery


def _search(stage, files, entry, *, catalog, split, snapshot_sha256, baseline_profile, bounds, settings, batch):
    from manager.optimizer_data import image_identity

    snapshot = _snapshot(catalog, split, snapshot_sha256, batch=batch)
    profiles = delivery_profiles(baseline_profile, bounds)
    tagger = profiles["A"]["tagger"]
    if tagger["model"] != WD or tagger["labels_sha256"] != snapshot["vocabulary_sha256"]:
        raise ValueError("wrong tagger or vocabulary")
    for profile in profiles.values():
        profile.update(name="pilot", description="", metadata={})
        if {d["name"] for d in profile["detectors"]} != set(YOLO):
            raise ValueError("unexpected detector")
        for detector in profile["detectors"]:
            if detector["kind"] != "yolo":
                raise ValueError("unexpected backend")
            model = YOLO[detector["name"]]
            local = Path(settings["yolo_models"][detector["model_path"]])
            if local.name != model or not detector["model_sha256"]:
                raise ValueError("unexpected model")
            detector["model_path"] = model
            name = "models/" + model
            if name not in files:
                files[name] = entry(local, stage / name, detector["model_sha256"])
    wd = Path(settings["wd_models"][WD])
    if not tagger["weights_sha256"] or not tagger["labels_sha256"]:
        raise ValueError("missing model pins")
    _metadata(wd)
    revision = revision_bytes(profiles)
    if revision is None and os.path.lexists(wd / REVISION_PATH):
        raise ValueError("local WD revision missing from profile")
    pins = {"model.safetensors": tagger["weights_sha256"], "selected_tags.csv": tagger["labels_sha256"],
            **CONFIG_PINS}
    for filename, pin in pins.items():
        name = "models/wd/" + filename
        files[name] = entry(wd / filename, stage / name, pin)
    if revision is not None:
        # load_tagger_metadata reads this first line when tagger-source lacks revision.
        with regular(wd / REVISION_PATH).open("rb") as stream:
            if stream.readline(43) not in (revision[:-1], revision, revision[:-1] + b"\r\n"):
                raise ValueError("local WD revision mismatch")
        name = "models/wd/" + REVISION_PATH
        target = stage / name
        if entry is copy_entry:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(revision)
        if regular(target).stat().st_size != len(revision) or target.read_bytes() != revision:
            raise ValueError("delivery WD revision mismatch")
        files[name] = dict(bytes=len(revision), sha256=hashlib.sha256(revision).hexdigest())
    frames = []
    size = pixels = 0
    for row in snapshot["frames"]:
        if ":" in row["id"]:
            raise ValueError("invalid frame path")
        source = Path(settings["dataset_root"]) / row["id"]
        if batch is not None:
            size += regular(source).stat().st_size
            pixels += row["width"] * row["height"]
            if (size > MAX_INPUT_BYTES or pixels > 80_000_000
                    or row["width"] * row["height"] > 16_000_000):
                raise ValueError("batch too large")
        suffix = source.suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".avif"}:
            raise ValueError("not an image")
        opaque = hashlib.sha256(canonical([snapshot_sha256, row["id"]])).hexdigest() + suffix
        name = "inputs/" + opaque
        files[name] = entry(source, stage / name, row["image_sha256"])
        identity = image_identity((stage / name).read_bytes())
        if any(row[key] != value for key, value in identity.items()):
            raise ValueError("changed pixels")
        frames.append(dict(id=opaque, **identity))
    if _snapshot(catalog, split, snapshot_sha256, batch=batch) != snapshot:
        raise ValueError("changed split")
    extra = {} if batch is None else dict(split_sha256=snapshot["split_sha256"])
    return dict(kind="pilot", snapshot_sha256=snapshot_sha256, frames=frames, profiles=profiles, **extra)


def _manifest(root, stage, pilot, entry, *, cohort=None):
    files = {f"code/{name}": entry(root / name, stage / "code" / name) for name in CODE}
    plan = dict(schema="wdv3-remote-v1", kind="code", device="cuda",
                runtime=dict(platform="linux", python="3.11", cuda="12.6"),
                limits=LIMITS.copy(), files=files)
    if cohort is not None:
        from audit.remote_package_yolo import independent_yolo

        if pilot is not None or not isinstance(cohort, dict):
            raise ValueError("mixed package modes")
        job = cohort.copy()
        batch = job.pop("batch")
        batch_range(batch)
        limits = job.pop("limits")
        with independent_yolo(job, parent=stage.absolute().parent) as prepared:
            plan.update(_search(stage, files, entry, batch=batch, **prepared))
        plan.update(schema=COHORT_SCHEMA, kind="cohort", batch=batch, limits=limits)
        operation(plan)
    elif pilot is not None:
        if "batch" in pilot:
            raise ValueError("use cohort mode")
        plan.update(_search(stage, files, entry, batch=None, **pilot))
    return plan


def _verify_entry(source, target, expected=None):
    for path in (source, target):
        with regular(path).open("rb") as stream:
            if not os.path.samestat(os.fstat(stream.fileno()), regular(path).stat()):
                raise ValueError("source changed")
            value = hashlib.file_digest(stream, "sha256").hexdigest()
            size = os.fstat(stream.fileno()).st_size
        if not size or expected is not None and value != expected:
            raise ValueError("delivery hash mismatch")
        expected = value
    return dict(sha256=value, bytes=size)


def verify_before_delivery(directory, plan_sha256, job):
    """Reconstruct the authorized manifest locally. No JOB data leaves this function."""
    directory = Path(directory)
    raw = regular(directory / "plan.json").read_bytes()
    if not isinstance(job, dict) or hashlib.sha256(raw).hexdigest() != plan_sha256:
        raise ValueError("approval mismatch")
    cohort = "batch" in job
    plan = _manifest(ROOT, directory, None if cohort else job, _verify_entry,
                     cohort=job if cohort else None)
    if canonical(plan) != raw:
        raise ValueError("delivery manifest mismatch")
    expected = {"plan.json", *plan["files"]}
    folders = {str(parent.as_posix()) for name in expected for parent in Path(name).parents}
    for folder in folders:
        for path in (directory / folder).iterdir():
            relative = path.relative_to(directory).as_posix()
            if relative not in folders and relative not in expected:
                raise ValueError("unlisted package entry")
    return True


def build_package(destination, *, root=ROOT, pilot=None, cohort=None):
    """Publish a new directory only after all inputs have passed validation."""
    destination = Path(destination).absolute()
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "bundle"
        plan = _manifest(root, stage, pilot, copy_entry, cohort=cohort)
        manifest = canonical(plan)
        (stage / "plan.json").write_bytes(manifest)
        stage.rename(destination)
    return dict(plan_sha256=hashlib.sha256(manifest).hexdigest(),
                transfer_bytes=len(manifest) + sum(f["bytes"] for f in plan["files"].values()),
                kind=plan["kind"], limits=plan["limits"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pilot", type=Path, help="Local job JSON; omit for code only")
    modes.add_argument("--cohort", type=Path, help="Local bounded search batch job JSON")
    args = parser.parse_args(argv)
    try:
        jobs = {}
        if args.pilot or args.cohort:
            job = json.loads(regular(args.pilot or args.cohort).read_bytes())
            if not isinstance(job, dict):
                raise ValueError("invalid job")
            jobs["pilot" if args.pilot else "cohort"] = job
        print(json.dumps(build_package(args.destination, **jobs), sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.error(f"package blocked: {type(error).__name__}")


if __name__ == "__main__":
    main()

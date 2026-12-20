"""Content comparison for Python results and ComfyUI's JSON report."""

from base64 import b64decode
from hashlib import sha256
from pathlib import Path

from .artifact_store import canonical_bytes, StoreError
from .inference_plan import file_digest


def _digest(value):
    return sha256(canonical_bytes(value)).hexdigest()


def search_inventory(dataset_root, *, expected_names=None):
    """Include every regular file, even files ignored by a normal dataset scan."""
    root = Path(dataset_root).resolve(strict=True)
    files = {}
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            name = path.relative_to(root).as_posix()
            if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                raise StoreError("Linked entry in search directory: " + name)
            if path.is_dir():
                pending.append(path)
            elif not path.is_file() or (expected_names is not None and name not in expected_names):
                raise StoreError("Unexpected search file: " + name)
            else:
                files[name] = file_digest(path)
    return files


def search_digest(files):
    return _digest(files)


def _tag_set(record):
    return {key: record[key] for key in ("general", "character", "ratings", "provenance")
            if key in record}


def _mask_digest(row, assets):
    if "mask_png" in row:
        return sha256(b64decode(row["mask_png"], validate=True)).hexdigest()
    if "mask_asset" in row:
        if assets is None:
            raise StoreError("Report mask assets were not supplied")
        path = (assets / row["mask_asset"]).resolve()
        if not path.is_relative_to(assets / "assets"):
            raise StoreError("Expected a mask inside the report's assets directory")
        return sha256(path.read_bytes()).hexdigest()
    return None


def frame_signature(frame, *, assets=None):
    """Compare content, not caption rendering, absolute paths or list order."""
    tags = dict(full=_tag_set(frame["full_image"]), merged=_tag_set(frame["merged_tags"]), regions={})
    regions = {}
    sam_sources = {source["name"] for source in frame["geometry"]["sam"]}
    for source, rows in frame["detectors"].items():
        tags["regions"][source] = {}
        regions[source] = {}
        for row in rows:
            key = str(row["region_id"])
            if key in regions[source]:
                raise StoreError("Duplicate region in report")
            mask = _mask_digest(row, assets)
            if source in sam_sources and mask is None:
                raise StoreError("Missing SAM mask in report")
            geometry = {field: row[field] for field in ("bbox", "view", "confidence",
                                                         "class_id", "segmentation_score")
                        if field in row}
            regions[source][key] = dict(geometry, mask=mask)
            tags["regions"][source][key] = _tag_set(row)
    if set(regions) != {source["name"] for source in frame["settings"]["sources"]}:
        raise StoreError("Report source settings do not match regions")
    geometry = frame["geometry"]
    sources = {
        kind: [{k: v for k, v in source.items() if k not in ("model_path", "checkpoint")}
               for source in geometry[kind]]
        for kind in ("sam", "yolo")
    }
    rules = [{key: value for key, value in source.items() if key != "model_path"}
             for source in frame["settings"]["sources"]]
    fields = ("general_threshold", "character_threshold", "remove_tags", "remove_tags_regex",
              "prefix_tags", "suffix_tags")
    options = frame["settings"]["options"]
    policy = dict(options={field: options[field] for field in fields if field in options},
                  rules=rules, decisions=sorted(frame["decisions"], key=canonical_bytes))
    return dict(pixels=frame["pixel_identity"], model=_digest(frame["model"]["identity"]),
                tags=_digest(tags), regions=_digest(dict(regions=regions, sources=sources)),
                rules=_digest(policy))

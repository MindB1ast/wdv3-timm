"""Versioned, model-independent result snapshots (OpenSpec storage stage 1)."""
from base64 import b64decode, b64encode
from binascii import Error as Base64Error
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import PurePosixPath, PureWindowsPath

from PIL import Image, UnidentifiedImageError

SCHEMA_VERSION = 1
RESULT_PACKAGE_TYPE = "WDV3_RESULT_PACKAGE"


def _canonical(value):
    options = dict(sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    try:
        return json.dumps(value, **options)
    except TypeError:
        # Only live inference records may contain Path or numpy scalar values.
        from .region_export import json_text
        return json.dumps(json.loads(json_text(value, indent=None)), **options)


def _digest(value):
    return sha256(_canonical(value).encode("utf-8")).hexdigest()


def _size(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(n) is not int or n <= 0 for n in value)):
        raise ValueError("Invalid original image size")
    return tuple(value)


def _box(value, size):
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(type(n) is not int for n in value)):
        raise ValueError("Invalid region bbox")
    x1, y1, x2, y2 = value
    if not (0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]):
        raise ValueError("Region bbox outside original image")
    return list(value)


def _relative(value):
    if not isinstance(value, str) or not value:
        raise ValueError("Invalid dataset-relative path")
    path = PurePosixPath(value.replace(chr(92), "/"))
    if path.is_absolute() or PureWindowsPath(value).anchor or ".." in path.parts or not path.parts:
        raise ValueError("Invalid dataset-relative path")
    return str(path)


def _decode(value):
    if isinstance(value, bytes):
        return value
    if not isinstance(value, str):
        raise ValueError("Expected PNG bytes or base64")
    try:
        return b64decode(value, validate=True)
    except (ValueError, Base64Error) as exc:
        raise ValueError("Invalid base64 PNG") from exc


def _png(image):
    with BytesIO() as data:
        image.save(data, format="PNG")
        return data.getvalue()


def _mask_asset(encoded, size, bbox, cropped=False):
    data = _decode(encoded)
    try:
        with Image.open(BytesIO(data), formats=["PNG"]) as source:
            x1, y1, x2, y2 = bbox
            expected = (x2 - x1, y2 - y1) if cropped else size
            if source.size != expected:
                raise ValueError("SAM mask size does not match its coordinate system")
            if source.mode not in ("1", "L"):
                raise ValueError("SAM mask must be single-channel binary PNG")
            with source.convert("L") as gray:
                colors = gray.getcolors(2)
                if colors is None or any(value not in (0, 255) for _, value in colors):
                    raise ValueError("SAM mask must be binary (0/255)")
                if cropped:
                    with Image.new("L", size) as canvas:
                        canvas.paste(gray, (x1, y1))
                        data = _png(canvas)
                elif source.mode == "1":
                    data = _png(gray)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError("Invalid SAM mask PNG") from exc
    return {"size": list(size), "coordinates": "original-image",
            "sha256": sha256(data).hexdigest(), "png": b64encode(data).decode("ascii")}


def _image_digest(encoded, size):
    data = _decode(encoded)
    try:
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            if image.size != size:
                raise ValueError("Image PNG size does not match original image")
            with image.convert("RGB") as rgb:
                return sha256(rgb.tobytes()).hexdigest()
    except OSError as exc:
        raise ValueError("Invalid original image PNG") from exc


def _scores(value):
    if isinstance(value, list):
        if not all(isinstance(tag, str) and tag for tag in value):
            raise ValueError("Invalid unscored tags")
        return dict.fromkeys(value)
    if not isinstance(value, dict):
        raise ValueError("Tag category must be a mapping or a list")
    return deepcopy(value)


def _tag_record(row):
    fields = ("caption", "taglist", "provenance", "decisions", "postprocessing_history",
              "route_history", "origin_candidates", "member_scores")
    record = {key: deepcopy(row[key]) for key in fields if key in row}
    for category in ("general", "character", "ratings"):
        if category in row:
            record[category] = _scores(row[category])
    if "raw_scores" in row:
        record["raw_scores"] = deepcopy(row["raw_scores"])
    return record


def _rows(frame):
    if "detectors" in frame:
        return [(source, row) for source, rows in frame["detectors"].items() for row in rows]
    return [(row["source"], row) for row in frame.get("regions", [])]


def _snapshot(frame, size, legacy, chain=None):
    rows = _rows(frame)
    source_path = frame.get("image_path")
    dataset_relative = frame.get("dataset_relative_path")
    if dataset_relative is not None:
        dataset_relative = _relative(dataset_relative)
    encoded = None if legacy else frame.get("image_png")
    pixels = _image_digest(encoded, size) if encoded else (
        None if legacy else frame.get("image_digest"))
    settings = deepcopy(frame.get("settings", {}))
    if chain is not None:
        if "postprocessing" in settings and _canonical(settings["postprocessing"]) != _canonical(chain):
            raise ValueError("Conflicting postprocessing chains")
        settings["postprocessing"] = chain
    if "source_settings" in frame:
        settings["source_settings"] = deepcopy(frame["source_settings"])
    model = deepcopy(frame.get("model"))
    items = []
    for source, row in rows:
        stage = row.get("stage_id") or source
        uid = row.get("region_uid")
        region_id = row.get("region_id")
        box = row["bbox"]
        # Flat YOLO retains subpixel detections. Snap only the package's pixel rectangle.
        if (not row.get('mask_png') and isinstance(box, (list, tuple))
                and len(box) == 4 and all(type(n) in (float, int) for n in box)
                and any(type(n) is float for n in box)
                and 0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]):
            from .regions import pixel_box
            box = pixel_box(box)
        bbox = _box(box, size)
        encoded_mask = None if legacy else row.get("mask_png")
        mode = row.get("mask_coordinates", "original-image")
        if mode not in ("original-image", "bbox"):
            raise ValueError("Unknown mask coordinate system")
        mask = None if encoded_mask is None else _mask_asset(
            encoded_mask, size, bbox, cropped=mode == "bbox")
        item = {"source": source, "stage": stage, "region_id": region_id, "region_uid": uid,
                "bbox": bbox, "local": _tag_record(row), "mask": mask,
                "aggregate": _tag_record(row["aggregate"]) if isinstance(row.get("aggregate"), dict) else None}
        if list(row["bbox"]) != bbox:
            item["detection_bbox"] = list(row["bbox"])
        for field in ("depth", "view", "crop_bbox", "tag_route", "prompt", "segmentation_score", "class_id",
                      "confidence", "geometry", "tag_enabled"):
            if field in row:
                item[field] = deepcopy(row[field])
        items.append((row.get("parent_region_uid"), item))
    payload = {"image_size": list(size), "image_digest": pixels,
               "image_source": {"path": source_path, "dataset_relative_path": dataset_relative,
                                "original_id": frame.get("image_id"), "export_label": frame.get("export_label")},
               "image_png": b64encode(_decode(encoded)).decode("ascii") if encoded else None,
               "settings": settings, "model": model,
               "full_image": _tag_record(frame.get("full_image", frame.get("full", {}))),
               "merged": _tag_record(frame["merged_tags"]) if isinstance(frame.get("merged_tags"), dict) else (
                   {"caption": frame["caption"]} if "caption" in frame else None),
               "history": {key: deepcopy(frame[key]) for key in ("decisions", "postprocessing", "cascade", "geometry")
                           if key in frame},
               "capabilities": {"tags_only_import": legacy,
                                "image_pixels": bool(encoded),
                                 "masks": any(item["mask"] is not None for _, item in items),
                                "raw_scores": not legacy and ("raw_scores" in frame.get("full_image", {})
                                     or any("raw_scores" in item["local"] for _, item in items)),
                                 "refilter": False}}
    return _seal(payload, items)


def _seal(payload, items):
    """Derive v1 identities from frame data and parent UIDs, never from supplied keys."""
    origin = payload["image_source"]
    path, relative = origin.get("path"), origin.get("dataset_relative_path")
    identity = payload["image_digest"] or origin.get("original_id") or path or relative
    if not identity:
        raise ValueError("A result needs image content or an existing image identity")
    image_key = _digest([payload["image_size"], identity, relative or path])
    payload = dict(payload, image_key=image_key,
                   policy_digest=_digest([payload["settings"], payload["model"]]))
    snapshots = []
    uid_keys = {}
    local_keys = set()
    for parent_uid, item in items:
        source, stage = item["source"], item["stage"]
        uid, region_id = item["region_uid"], item["region_id"]
        if not isinstance(source, str) or not source or not isinstance(stage, str) or not stage:
            raise ValueError("Region source and stage must be text")
        if uid is not None and (not isinstance(uid, str) or not uid):
            raise ValueError("Invalid region UID")
        if uid is None and (type(region_id) is not int or region_id < 0):
            raise ValueError("A flat region needs a nonnegative region_id")
        local_key = _digest([source, stage, ["uid", uid] if uid else ["id", region_id]])
        if local_key in local_keys or (uid is not None and uid in uid_keys):
            raise ValueError("Duplicate region identity")
        local_keys.add(local_key)
        if uid is not None:
            uid_keys[uid] = local_key
        snapshots.append((local_key, parent_uid, item))
    snapshot_id = _digest([payload, snapshots])
    by_local = {key: _digest([snapshot_id, image_key, key]) for key, _, _ in snapshots}
    regions = []
    for local_key, parent_uid, item in snapshots:
        if parent_uid is not None and parent_uid not in uid_keys:
            raise ValueError("Missing or invalid parent region reference")
        parent_key = by_local[uid_keys[parent_uid]] if parent_uid is not None else None
        regions.append(dict(item, region_key=by_local[local_key], parent_key=parent_key))
    return dict(payload, snapshot_id=snapshot_id, regions=regions)


def _validate(payload):
    if not isinstance(payload, dict) or type(payload.get("schema_version")) is not int or payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported result package schema version")
    images = payload.get("images")
    if not isinstance(images, list) or not all(isinstance(image, dict) for image in images):
        raise ValueError("Expected result package images")
    for image in images:
        size = _size(image["image_size"])
        if not all(isinstance(image.get(k), str) and image[k]
                   for k in ("image_key", "snapshot_id", "policy_digest")):
            raise ValueError("Missing image, snapshot or policy identity")
        if image.get("image_png") is not None and _image_digest(image["image_png"], size) != image.get("image_digest"):
            raise ValueError("Original image checksum mismatch")
        if image["image_source"].get("dataset_relative_path") is not None:
            _relative(image["image_source"]["dataset_relative_path"])
        regions = image["regions"]
        if any(not isinstance(r.get("region_key"), str) or not r["region_key"]
               or "parent_key" not in r or (r["parent_key"] is not None and not isinstance(r["parent_key"], str))
               for r in regions):
            raise ValueError("Invalid package region key")
        parents = {region["region_key"]: region.get("parent_key") for region in regions}
        if len(parents) != len(regions):
            raise ValueError("Duplicate package region key")
        uids = {r["region_key"]: r["region_uid"] for r in regions}
        items = []
        for region in regions:
            bbox = _box(region["bbox"], size)
            cursor = region["region_key"]
            seen = set()
            while cursor is not None:
                if cursor not in parents or cursor in seen:
                    raise ValueError("Missing or cyclic parent region reference")
                seen.add(cursor)
                cursor = parents[cursor]
            mask = region["mask"]
            if mask is not None and mask != _mask_asset(mask["png"], size, bbox):
                raise ValueError("SAM mask checksum or coordinate metadata mismatch")
            parent = region["parent_key"]
            if parent is not None and uids[parent] is None:
                raise ValueError("Parent region needs a UID")
            items.append((uids.get(parent), {k: v for k, v in region.items()
                                             if k not in ("region_key", "parent_key")}))
        payload = {k: v for k, v in image.items()
                   if k not in ("image_key", "policy_digest", "snapshot_id", "regions")}
        if _seal(payload, items) != image:
            raise ValueError("Result package identity mismatch")


@dataclass(frozen=True)
class ResultPackage:
    """Immutable JSON-portable package; no model, database or on-disk side effects."""

    payload: str

    def __post_init__(self):
        _validate(json.loads(self.payload))

    @classmethod
    def from_json(cls, value):
        return cls(value)

    @classmethod
    def from_results(cls, value):
        """Adapt internal results or pre-merge tag_sets without dropping mask PNGs."""
        if hasattr(value, "data"):
            if value.kind not in ("results", "tag_sets"):
                raise ValueError("Expected results or tag_sets")
            value = value.data()
        return cls._from_input(value, legacy=False)

    @classmethod
    def from_results_json(cls, value):
        """Adapt public JSON output; never dereference or fabricate missing assets."""
        if isinstance(value, str):
            value = json.loads(value)
        elif isinstance(value, (list, tuple)):
            value = [json.loads(row) if isinstance(row, str) else row for row in value]
        return cls._from_input(value, legacy=True)

    @classmethod
    def _from_input(cls, value, *, legacy):
        model = value.get("model") if isinstance(value, dict) else None
        frames = value.get("frames", value.get("images", [value])) if isinstance(value, dict) else value
        if not isinstance(frames, (list, tuple)):
            raise ValueError("Expected result frames")
        chain = None
        if isinstance(value, dict) and ("frames" in value or "images" in value):
            chain = value.get("postprocessing")
        images = [_snapshot({"model": model, **frame}, _size(frame["image_size"]), legacy, chain)
                  for frame in frames]
        return cls(_canonical({"schema_version": SCHEMA_VERSION, "images": images}))

    @classmethod
    def from_sam_regions(cls, records):
        """Adapt standalone segment_frames records; retained geometry is not tag evidence."""
        frames = []
        for record in records:
            size = _size(record["size"])
            detectors = {}
            for source, regions in record["regions"].items():
                result = []
                for i, row in enumerate(regions):
                    data = {**row, "region_id": row.get("region_id", i)}
                    mask = data.pop("mask", None)
                    if mask is not None:
                        if tuple(mask.shape) != (size[1], size[0]) or not ((mask == 0) | (mask == 1)).all():
                            raise ValueError("SAM mask must be binary and match original image")
                        with Image.fromarray(mask.astype("uint8") * 255) as image:
                            data["mask_png"] = _png(image)
                    result.append(data)
                detectors[source] = result
            frames.append({"image_size": list(size), "image_digest": record["digest"],
                           "image_path": record.get("image_path"), "detectors": detectors,
                           "settings": {"sam": record.get("model_settings"), "sources": record.get("sources")}})
        return cls.from_results(frames)

    def data(self):
        return json.loads(self.payload)

    def to_json(self):
        return self.payload

    def mask_png(self, image_index, region_key):
        for region in self.data()["images"][image_index]["regions"]:
            if region["region_key"] == region_key:
                if region["mask"] is None:
                    raise ValueError("No mask for this region in the selected result")
                return _decode(region["mask"]["png"])
        raise ValueError("Unknown region key for this image")

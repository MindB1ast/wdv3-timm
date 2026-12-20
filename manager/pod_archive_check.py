"""Metadata-only archive acceptance. No image library, model or rule execution."""
import csv
from dataclasses import asdict
import hashlib
import io
import json
import math
from types import SimpleNamespace

from Scripts.artifact_store import computation_key
from Scripts.optimizer_parity import frame_signature
from Scripts.region_window import pixel_box, region_window
from wdv3_server.archive_semantics import caption as _shared_caption
from wdv3_server.archive_semantics import weights_identity as _shared_weights_identity
from wdv3_server.archive_stream import Reader, LIMIT, V2, counters_report, exact
from wdv3_server.contract import digest
from wdv3_server.inference import SCHEMA
from wdv3_server.manifest import FORMATS, MIB
from .optimizer_contract import digest as content_hash, validate_profile
from .optimizer_planner import policy_options
from .pod_client import hex_id, require
from .pod_transport import unique
from .pod_archive_parity import ManualChecks, checked_decisions, local_decisions, parity_store


def dictionary(path, expected):
    with path.open("rb") as stream:
        raw = stream.read(8 * MIB + 1)
    require(len(raw) <= 8 * MIB and hashlib.sha256(raw).hexdigest() == expected)
    categories = {"0": "general", "4": "character", "9": "ratings"}
    labels = {name: set() for name in categories.values()}
    seen = set()
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")):
        name = row["name"]
        require(name and name not in seen and row["category"] in categories)
        seen.add(name)
        labels[categories[row["category"]]].add(name)
    require(seen)
    return labels


def probability(value):
    require(type(value) in (float, int) and 0 <= value <= 1)


def weights_identity(identity):
    """Producer contract (Scripts.inference_plan.model_identity): a resolved
    identity always carries a file digest map and the derived weights hash
    sha256(canonical({name: digest for name, digest in files if "weight" in name})).

    Thin delegate over wdv3_server.archive_semantics (the clean shared
    rule also used by pod replay); the shared ValueError refusal maps
    back to this module's Denied semantics via require(False).
    """
    try:
        _shared_weights_identity(identity)
    except ValueError:
        require(False)


def scores(raw, result, labels):
    values = {k: raw[k] for k in labels}
    require(content_hash(result["raw_scores"]) == content_hash(values))
    for category, names in labels.items():
        require(type(values[category]) is dict and values[category].keys() == names)
        for score in values[category].values():
            probability(score)
        if category != "ratings":
            require(names <= result["decisions"][category].keys())
            for tag, item in result["decisions"][category].items():
                require(tag and item["status"] in ("accepted", "rejected") and item["reason"])
                probability(item["score"])
    return values


def _caption(merged):
    return _shared_caption(merged)


def _evidence_hash(value):
    # comfy_evidence.digest uses the default JSON separators.
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def view_for(box, size, settings, rgb):
    require(type(box) is list and len(box) == 4 and all(type(n) in (int, float) for n in box))
    x, y, r, b = box
    require(0 <= x < r <= size[0] and 0 <= y < b <= size[1])
    window, bounds, target, pad = region_window(box, size, SimpleNamespace(**settings))
    left, top, right, bottom = window
    a, b, c, d = bounds
    view = dict(settings, mode="bbox", padding_px=list(pad), crop_bbox=bounds,
                offset=[-left, -top], transform_version=2, fingerprint="", window=window,
                target_size=list(target), destination_offset=[a-left, b-top],
                fill_px=[a-left, b-top, right-c, bottom-d])
    view["fingerprint"] = digest([rgb, dict(image_size=size, bbox=pixel_box(box)), None, view])
    return view


def check_stage(stage, kind, model, inputs, payload, seen):
    base = {"stage", "computation_key", "status", "artifact_id", "inputs", "publication"}
    require(base <= set(stage) <= base | {"source", "parents"}
            and ("parents" in stage) == (kind == "wd_crop"))
    if kind in ("wd_full", "wd_crop"):
        require(stage.get("source") is None)
    key = computation_key(kind, dict(inputs=inputs, dependencies=[], model=model))
    require(stage["stage"] == kind and stage["computation_key"] == key and stage["inputs"] == inputs)
    pub = stage["publication"]
    require(set(pub) == {"run_id", "publication_id", "generation"} and hex_id(pub["run_id"])
            and hex_id(pub["publication_id"]) and type(pub["generation"]) is int and pub["generation"] > 0)
    artifact = content_hash(dict(schema_version=1, computation_key=key, stage=kind, **pub,
                                 dependencies=[], blobs={}, payload=payload))
    require(stage["status"] == ("reused" if key in seen else "computed"))
    require(stage["artifact_id"] == artifact and seen.setdefault(key, artifact) == artifact)
    return key


def check_record(row, entry, profile, labels, vocabulary, seen, streaming=None, tally=None):
    require(set(row) == {"identity", "rgb_sha256", "index", "profile", "stages", "caption",
                         "raw", "result", "parity"})
    facts, rgb = row["identity"], row["rgb_sha256"]
    size = [facts["width"], facts["height"]]
    require(all(type(n) is int for n in size) and sorted(size) == sorted((entry.width, entry.height)))
    require(hex_id(rgb, 64) and hex_id(facts["pixel_sha256"], 64))
    require(facts == dict(ref=entry.ref, image_sha256=entry.image_sha256, size=entry.size,
                          width=size[0], height=size[1], pixel_sha256=facts["pixel_sha256"],
                          format=FORMATS[entry.ext], status="verified"))
    pixels = computation_key("pixels", dict(size=size, mode="RGB", pixels=rgb, decode="exif-rgb-white-alpha-v1"))
    raw, result = row["raw"], row["result"]
    require(set(raw) == {"model", "frames"})
    frame, = raw["frames"]
    model = raw["model"]
    wd = model["identity"]
    weights_identity(wd)
    require(wd["files"]["selected_tags.csv"] == vocabulary)
    require(profile["tagger"]["weights_sha256"] in (None, wd["files"]["weights"])
            and profile["tagger"]["labels_sha256"] in (None, vocabulary))
    require(model["labels_sha256"] == _evidence_hash(model["categories"])
            and model["labels_count"] == sum(map(len, labels.values())))
    exact(model["categories"], {k: sorted(v) for k, v in labels.items()})
    exact(result["model"], model)
    exact(frame["image_size"], size)
    require(frame["pixel_identity"] == pixels
            and frame["image_id"] == _evidence_hash([rgb, size]))
    require(not any(k in value for value in (frame, result) for k in ("image_png", "image_path", "relative_path")))
    for key in ("image_size", "image_id", "pixel_identity", "geometry", "source_settings"):
        exact(result[key], frame[key])
    require(result["settings"]["options"] == policy_options(profile) and result["stage"] == "results")
    require(row["caption"] == _caption(result["merged_tags"]) and not frame["geometry"]["sam"])
    exact(result["settings"]["sources"], frame["source_settings"])
    stages = row["stages"]
    require(type(stages) is list and len({s["computation_key"] for s in stages}) == len(stages))
    full, = [s for s in stages if s["stage"] == "wd_full"]
    # scores() pins each raw category to this dictionary, including Full.
    manual = ManualChecks(result, labels["character"])

    def payload(name, i, raw, detail):
        if streaming:
            raw, detail = streaming.record(name, i, raw, detail)
        values = scores(raw, detail, labels)
        manual.record(name, values, detail)
        return values

    fresh = full["computation_key"] not in seen
    check_stage(full, "wd_full", wd, dict(pixels=pixels),
                payload("full", None, frame["full_image"], result["full_image"]), seen)
    if tally is not None and fresh:
        tally["wd"] += 1
    detectors = [d for d in profile["detectors"] if d["enabled"]]
    names = [d["name"] for d in detectors]
    require(set(names) == frame["detectors"].keys() == result["detectors"].keys())
    geometries = [s for s in stages if s["stage"] == "yolo_geometry"]
    crops = [s for s in stages if s["stage"] == "wd_crop"]
    require(len(stages) == 1 + len(geometries) + len(crops))
    parents = {}
    checked = {}
    for crop in crops:
        require(type(crop["parents"]) is list and crop["parents"] and hex_id(crop["inputs"]["pixels"], 64))
        for parent in crop["parents"]:
            require(set(parent) == {"geometry", "region"} and type(parent["region"]) is int)
            address = parent["geometry"], parent["region"]
            require(address not in parents)
            parents[address] = crop
    area = 0
    for d, source, geometry, stage in zip(detectors, frame["source_settings"],
                                         frame["geometry"]["yolo"], geometries, strict=True):
        name = d["name"]
        require(d["kind"] == "yolo" and name.lower() in ("person", "face"))
        require(name == source["name"] == geometry["name"] == stage["source"])
        exact(source["wd_view"], dict(schema_version=1, **d["wd_view"]))
        require(all(source[k] == v for k, v in d["rules"].items()))
        exact(source["classes"], geometry["classes"])
        exact(source["confidence"], geometry["confidence"])
        require(all(source[k] == d[k] for k in ("confidence", "classes")))
        detector = geometry["model_identity"]
        weights_identity(detector)
        require(d["model_sha256"] in (None, detector["files"]["weights"]))
        params = {k: d[k] for k in ("confidence", "classes", "kind")}
        rows = frame["detectors"][name]
        regions = []
        for i, (region, filtered) in enumerate(zip(rows, result["detectors"][name], strict=True)):
            require(not any(k in value for value in (region, filtered) for k in ("mask_png", "mask_asset")))
            require(type(region["region_id"]) is int and region["region_id"] == i)
            require(type(region["class_id"]) is int and region["class_id"] in d["classes"])
            probability(region["confidence"])
            view = view_for(region["bbox"], size, d["wd_view"], rgb)
            require(digest(region["view"]) == digest(view))
            area += math.prod(view["target_size"])
            require(area <= 80_000_000)
            box = {k: region[k] for k in ("region_id", "class_id", "confidence", "bbox")}
            require(all(k in filtered and exact(filtered[k], value)
                        for k, value in dict(box, view=view).items()))
            regions.append(box)
            crop = parents.pop((stage["computation_key"], i))
            key = crop["computation_key"]
            fresh = key not in seen
            values = payload(name, i, region, filtered)
            fingerprint = view["fingerprint"]
            if key not in checked:
                check_stage(crop, "wd_crop", wd, dict(pixels=crop["inputs"]["pixels"], crop_policy=fingerprint),
                            values, seen)
                checked[key] = fingerprint, content_hash(values)
                if tally is not None and fresh:
                    tally["wd"] += 1
            else:
                require(checked[key] == (fingerprint, content_hash(values)))
            del values
        fresh = stage["computation_key"] not in seen
        check_stage(stage, "yolo_geometry", detector, dict(pixels=pixels, geometry=params),
                    dict(regions=regions), seen)
        if tally is not None and fresh:
            tally["yolo"] += 1
    require(not parents)
    if streaming:
        require(streaming.signature(result, manual) == row["parity"])
        return facts, rgb

    def local_records():
        yield from local_decisions("full", None, result["full_image"])
        for name, records in result["detectors"].items():
            for i, record in enumerate(records):
                yield from local_decisions(name, i, record)

    for _ in checked_decisions(result, manual, local_records(), result["decisions"]):
        pass
    # Internal consistency only; independent replay is a separate admission.
    require(frame_signature(result) == row["parity"])
    return facts, rgb


def _number(text):
    value = float(text)
    require(math.isfinite(value))
    return value


def _line(stream, memory):
    data = bytearray()
    while True:
        chunk = stream.readline(65536)
        require(chunk and len(data) + len(chunk) <= 64 * MIB)
        data.extend(chunk)
        if chunk.endswith(b"\n"):
            break
        if len(data) % MIB == 0:
            memory(len(data) + MIB)
    memory(len(data) * 24)
    return json.loads(data.decode("utf-8"), object_pairs_hook=unique, parse_float=_number, parse_constant=_number)


def validate(stream, spec, labels, memory, prepared=None, early=None, *,
             schema=SCHEMA, limit=LIMIT, scratch=None):
    """Yield byte boundaries for fully checked plan ranges, in order."""
    require(schema in (SCHEMA, V2))
    reader = Reader(stream, memory, limit=limit) if schema == V2 else None
    header = reader.section("header") if reader else _line(stream, memory)
    require(digest(header) == digest(dict(schema=schema, **asdict(spec))))
    del header
    profiles = [validate_profile(p) for p in spec.profiles]
    start = 0
    model_pin = None
    tallies = [dict(wd=0, yolo=0) for _ in profiles]
    for end in spec.plan.ends:
        offset = stream.tell()
        for i in range(start, end):
            entry = spec.entries[i]
            seen = {}
            for j, profile in enumerate(profiles):
                row = reader.frame(i, j) if reader else _line(stream, memory)
                require(type(row["index"]) is int and type(row["profile"]) is int
                        and (row["index"], row["profile"]) == (i, j))
                args = row, entry, profile, labels, spec.plan.vocabulary_sha256, seen
                if reader:
                    with parity_store(reader, scratch) as streaming:
                        identity = check_record(*args, streaming, tally=tallies[j])
                else:
                    identity = check_record(*args, tally=tallies[j])
                del args
                if model_pin is None:
                    model_pin = content_hash(row["raw"]["model"])
                    if early is not None:
                        require(early["ref"] == entry.ref and early["caption"] == row["caption"])
                require(content_hash(row["raw"]["model"]) == model_pin)
                if j == 0:
                    first = identity
                    if prepared is not None:
                        require(first[0] == prepared[entry.ref])
                require(identity == first)
                del row
        yield dict(start=start, end=end, offset=offset, stop=stream.tell())
        start = end
    tail = reader.section("end") if reader else _line(stream, memory)
    require(set(tail) == {"end", "counters"} and tail["end"] == spec.plan.sha256)
    counters_report(tail["counters"], tallies)
    require(not stream.read(1))

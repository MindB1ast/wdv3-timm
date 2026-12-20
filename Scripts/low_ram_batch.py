"""Explicit staged_cpu batch path for the legacy Python BatchTagging API.

The heavy stages go through comfy_persistent_runtime.SeriesRunner (one isolated
group process per model when no test hooks are supplied). The legacy frame path
in Scripts.main remains unchanged.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from .inference_plan import file_digest
from .low_ram_mode import normalize_schedule, normalize_limits


class StagedBatchError(RuntimeError):
    """Staged batch stopped incomplete; completed store artifacts remain usable."""

    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report


def _local_yolo_path(model_path, yolo_dir):
    path = Path(model_path)
    if path.is_file():
        return path.resolve()
    directory = Path(yolo_dir)
    candidate = directory / model_path
    if candidate.is_file():
        return candidate.resolve()
    for extension in (".pt", ".pth", ".weights"):
        candidate = directory / (model_path + extension)
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"{model_path}: staged_cpu требует локальные веса YOLO в {directory} (загрузок нет)"
    )


def _detector_rules(config):
    data = config.to_dict()
    rules = {
        key: value for key, value in data.items()
        if key not in ("name", "model_path", "confidence", "classes", "device",
                       "download_missing", "children", "wd_view")
    }
    if config.wd_view is not None:
        rules["wd_view"] = {"schema_version": 1, **config.wd_view}
    return rules


def _sam_provenance(sam_config, folder):
    """Match TransformersSam3Backend provenance without loading model weights."""
    import platform
    import torch
    import transformers
    from .sam_transformers import METADATA_FILES, file_hash

    folder = Path(folder)
    weight_files = sorted(folder.glob("model*.safetensors"))
    return {
        "backend": "transformers",
        "device": "cpu",
        "precision": "float32",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda": torch.version.cuda,
        "model_id": sam_config.model_id,
        "revision": sam_config.revision,
        "checkpoint_format": "transformers_safetensors",
        "checkpoint_sha256": {p.name: file_hash(p) for p in weight_files},
        "metadata_sha256": {name: file_hash(folder / name)
                            for name in METADATA_FILES if (folder / name).is_file()},
        "validation": "requires_full_model_smoke",
    }


def _sam_specs(sam_config, yolo_detectors):
    if sam_config.backend not in ("auto", "transformers"):
        raise ValueError("staged_cpu SAM supports only the Transformers CPU backend")
    from .sam_transformers import METADATA_FILES, resolve_transformers_folder

    folder = resolve_transformers_folder({
        "checkpoint": sam_config.checkpoint,
        "model_id": sam_config.model_id,
        "revision": sam_config.revision,
        "allow_download": sam_config.allow_download,
    })
    files = {name: str(folder / name) for name in METADATA_FILES if (folder / name).is_file()}
    files["weights"] = str(folder / "model.safetensors")
    if not (folder / "model.safetensors").is_file():
        raise FileNotFoundError(f"{folder}: staged_cpu требует локальный model.safetensors SAM")
    settings = {
        "checkpoint": str(folder),
        "device": "cpu",
        "model_id": sam_config.model_id,
        "revision": sam_config.revision,
        "backend": "transformers",
        "allow_download": False,
    }
    sources = []
    for source in sam_config.sources:
        view = asdict(source.view)
        rules = _detector_rules(source.rules)
        padding = view["padding_value"]
        if view["edge_policy"] == "redistribute":
            rules["wd_view"] = {
                "schema_version": 1,
                **{key: value for key, value in view.items() if key != "mode"},
            }
            padding = 0
        spec = {
            "kind": "sam",
            "name": source.name,
            "source_id": source.source_id,
            "prompt": source.prompt,
            "confidence": source.confidence,
            "mask_threshold": source.mask_threshold,
            "min_mask_area_px": source.min_mask_area_px,
            "max_regions": source.max_regions,
            "view_mode": view["mode"],
            "padding_unit": view["padding_unit"] if view["edge_policy"] == "clip" else "px",
            "padding_px": int(padding) if float(padding).is_integer() else padding,
            "background_rgb": list(view["background_rgb"]),
            "rules": rules,
            "model": {
                "files": files,
                "settings": settings,
                "adapter": "legacy-sam-v1",
                "compute": {"device": "cpu"},
            },
        }
        sources.append(spec)
    export = {
        "config": sam_config,
        "folder": str(folder),
        "provenance": _sam_provenance(sam_config, folder),
        "sources": list(sam_config.sources),
    }
    return sources, [source.rules for source in sam_config.sources], export


def build_staged_inference(options, *, image_files=None):
    """Build a lazy persistent inference config from legacy ScriptOptions."""
    from .configs import ScriptOptions
    from .detection import load_detectors_config
    from .sam_config import validate_batch_options
    from .tagger_catalog import resolve_model_id
    from .tagger_preprocessing import transform_metadata
    from .tagger_resources import ensure_resources, load_tagger_metadata

    if not isinstance(options, ScriptOptions):
        raise TypeError("options must be ScriptOptions")
    validate_batch_options(options)
    repo_id = resolve_model_id(options.model)
    model_folder = Path(options.model_folder)
    try:
        target = ensure_resources(repo_id, model_folder, allow_download=False)
        labels, transform, target = load_tagger_metadata(
            repo_id, model_folder, allow_download=False, local_path=target
        )
    except (FileNotFoundError, ValueError) as exc:
        raise FileNotFoundError(
            f"{repo_id}: staged_cpu требует полный локальный комплект модели в {model_folder}: {exc}"
        ) from exc
    weights = next((target / name for name in ("model.safetensors", "pytorch_model.bin")
                    if (target / name).is_file()), None)
    if weights is None:
        raise FileNotFoundError(f"{repo_id}: staged_cpu требует локальный файл весов")
    files = {"weights": str(weights)}
    for name in ("config.json", "selected_tags.csv", "preprocess.json", "tagger-source.json"):
        if (target / name).is_file():
            files[name] = str(target / name)
    wd_spec = {
        "model_id": repo_id,
        "local_path": str(target),
        "compute": {"device": "cpu"},
        "profile": transform_metadata(transform),
        "files": files,
    }
    detectors = load_detectors_config(options.detectors_config)
    names = set()
    sources = []
    yolo_names = []
    for detector in detectors:
        if detector.name in names or detector.name == "full":
            raise ValueError(f"Duplicate/reserved detector name: {detector.name}")
        names.add(detector.name)
        yolo_names.append(detector.name)
        path = _local_yolo_path(detector.model_path, options.yolo_model_dir)
        sources.append({
            "kind": "yolo",
            "name": detector.name,
            "confidence": detector.confidence,
            "classes": detector.classes,
            "rules": _detector_rules(detector),
            "model": {
                "local_path": str(path),
                "files": {"weights": str(path)},
                "adapter": "legacy-yolo-v1",
                "compute": {"device": "cpu"},
            },
        })
    sam_rules, sam_export, sam_names = [], None, []
    if options.sam_config is not None:
        from .sam_config import load_sam_config
        sam_config = load_sam_config(options.sam_config, [d.name for d in detectors])
        sam_sources, sam_rules, sam_export = _sam_specs(sam_config, detectors)
        for source in sam_sources:
            if source["name"] in names or source["name"] == "full":
                raise ValueError(f"Duplicate/reserved source name: {source['name']}")
            names.add(source["name"])
            sam_names.append(source["name"])
        sources.extend(sam_sources)
    inference = {"schema_version": 1, "wd": wd_spec, "sources": sources}
    pipeline_options = {
        "general_threshold": options.gen_threshold,
        "character_threshold": options.char_threshold,
        "image_batch_size": 1,
        "region_batch_size": options.region_batch_size,
        "sam_batch_size": options.sam_batch_size,
        "replace_underscores": True,
        "escape_parentheses": True,
        "remove_tags": "",
        "prefix_tags": "",
        "suffix_tags": "",
        "remove_tags_regex": [],
        "tag_separator": ", ",
        "low_memory_mode": True,
        "schedule": "staged_cpu",
    }
    return {
        "inference": inference,
        "options": pipeline_options,
        "labels": labels,
        "transform": transform,
        "detectors": detectors + sam_rules,
        "yolo_names": yolo_names,
        "sam_names": sam_names,
        "sam_config": sam_export["config"] if sam_export else None,
        "sam_provenance": sam_export["provenance"] if sam_export else None,
    }


def validate_staged_options(options):
    schedule = normalize_schedule(options.schedule, options.low_memory_mode)
    if schedule != "staged_cpu":
        return None
    limits = normalize_limits(options.reserve_mib, options.tree_limit_mib, options.poll_seconds)
    if not options.cache_dataset_root or not str(options.cache_dataset_root).strip():
        raise ValueError("schedule=staged_cpu требует постоянное хранилище: задайте cache_dataset_root")
    if options.cache_mode not in ("reuse", "reuse_only", "refresh"):
        raise ValueError("staged_cpu requires cache_mode reuse, reuse_only or refresh (persistent storage)")
    root = Path(options.cache_dataset_root).expanduser().resolve()
    while root.name.lower() == ".wdv3":
        root = root.parent
    if not root.is_dir():
        raise FileNotFoundError(f"cache_dataset_root must be an existing dataset directory: {root}")
    return {"schedule": schedule, "low_memory_mode": True, "limits": limits,
            "store_root": root, "mode": options.cache_mode,
            "refresh": [item.strip() for item in str(options.cache_refresh).split(",") if item.strip()]}


def _legacy_record(row, *, region=False, index=0, include_provenance=True):
    result = {
        "caption": row.get("caption", ""),
        "taglist": row.get("taglist", ""),
        "ratings": dict(row.get("ratings") or {}),
        "character": dict(row.get("character") or {}),
        "general": dict(row.get("general") or {}),
    }
    if include_provenance:
        result["provenance"] = deepcopy(row.get("provenance") or {})
    if region:
        result["region_id"] = row.get("region_id", index)
        result["bbox"] = list(map(float, row.get("bbox"))) if row.get("bbox") is not None else None
    return result


def _mask_digest_from_png(raw):
    from io import BytesIO
    import numpy as np
    from PIL import Image
    from .mask_ops import mask_digest
    with Image.open(BytesIO(raw)) as mask_image:
        return mask_digest(np.asarray(mask_image) != 0)


def _decode_mask(raw):
    from io import BytesIO
    import numpy as np
    from PIL import Image
    with Image.open(BytesIO(raw)) as mask_image:
        return np.asarray(mask_image) != 0


def _convert_detectors(store, filtered, built, frame_data, image_id, masks_dir, *,
                       frame_image=None, export=False):
    """Convert filtered persistent rows to legacy DetailedResult detectors.

    For a SAM export, rows reconstruct the legacy geometry/view and lossless
    mask PNGs expected by RegionRunExport, including a view fingerprint that
    matches prepare_saved_region/retag_saved_region recomputation.
    """
    from .regions import prepare_region_view
    from .sam_config import RegionViewConfig

    config = built.get("sam_config")
    sam_sources = {source.name: source for source in (config.sources if config else ())}
    sam_names = set(built.get("sam_names") or ())
    yolo_names = list(built.get("yolo_names") or ())
    present = filtered.get("detectors", {})
    if config is not None:
        order = [name for name in sam_sources if name in present] + [
            name for name in yolo_names if name in present]
    else:
        order = list(present)
    detectors = {}
    mask_count = 0
    for name in order:
        rows = present.get(name, [])
        converted = []
        if name in sam_names:
            source = sam_sources[name]
            for index, row in enumerate(rows):
                record = _legacy_record(row, region=True, index=index)
                raw_bbox = row.get("bbox")
                bbox = [int(value) for value in raw_bbox] if raw_bbox is not None else None
                mask_blob = row.get("mask_blob")
                if export and not mask_blob:
                    raise ValueError(f"{name}: staged SAM region {index} lacks a source mask")
                mask_bytes = store.get_blob(mask_blob) if mask_blob else None
                mask_sha = row.get("mask_sha256")
                if not mask_sha and mask_bytes is not None:
                    mask_sha = _mask_digest_from_png(mask_bytes)
                if export and not mask_sha:
                    raise ValueError(f"{name}: staged SAM region {index} lacks a mask digest")
                mask_name = f"mask-{mask_count}.png"
                mask_count += 1
                if masks_dir is not None and mask_bytes is not None:
                    (masks_dir / mask_name).write_bytes(mask_bytes)
                size = (list(frame_image.size) if frame_image is not None
                        else list(row.get("image_size") or frame_data.get("image_size") or []))
                geometry = {
                    "image_id": image_id,
                    "source_id": source.source_id,
                    "region_id": index,
                    "image_size": size,
                    "bbox": bbox,
                    "mask_path": mask_name,
                    "mask_sha256": mask_sha,
                    "prompt": row.get("prompt") or source.prompt,
                    "segmentation_score": row.get("segmentation_score"),
                }
                if row.get("model_bbox") is not None:
                    geometry["model_bbox"] = list(row["model_bbox"])
                record["geometry"] = geometry
                if export and frame_image is not None:
                    mask = _decode_mask(mask_bytes) if mask_bytes is not None else None
                    crop, view = prepare_region_view(frame_image, geometry, source.view, mask)
                    crop.close()
                    record["view"] = view
                elif row.get("view") is not None:
                    record["view"] = row["view"]
                converted.append(record)
        else:
            for index, row in enumerate(rows):
                record = _legacy_record(row, region=True, index=index)
                if export and frame_image is not None:
                    geometry = {
                        "image_id": image_id,
                        "source_id": name,
                        "region_id": index,
                        "image_size": list(frame_image.size),
                        "bbox": [int(value) for value in row["bbox"]],
                    }
                    crop, view = prepare_region_view(frame_image, geometry, RegionViewConfig())
                    crop.close()
                    record["geometry"] = geometry
                    record["view"] = view
                converted.append(record)
        detectors[name] = converted
    return detectors, mask_count


def run_staged_batch(options, image_files, *, cancel=None, hooks=None, runner_factory=None):
    """Execute one folder through SeriesRunner and return legacy two-list results."""
    from .artifact_store import ArtifactStore
    from .workflow_api import runtime_module

    resolved = validate_staged_options(options)
    if resolved is None:
        raise ValueError("run_staged_batch requires schedule=staged_cpu")
    root = resolved["store_root"]
    image_folder = Path(options.ImageFolder).resolve()
    paths = [Path(path).resolve() for path in image_files]
    frames = []
    for path in paths:
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError as exc:
            raise ValueError(
                f"staged_cpu requires ImageFolder inside cache_dataset_root {root}: {path}"
            ) from exc
        if any(part == ".wdv3" for part in relative.split("/")):
            raise ValueError(f"staged_cpu input cannot live inside .wdv3 store: {path}")
        frames.append({"id": relative, "relative_path": relative,
                       "image_sha256": file_digest(path)})
    if not frames:
        return [], []
    built = build_staged_inference(options, image_files=paths)
    store = ArtifactStore(root)
    runtime = runtime_module()
    runner = (runner_factory or runtime.SeriesRunner)(
        store,
        {"default": {"inference": built["inference"], "options": built["options"]}},
        hooks=hooks,
        limits=resolved["limits"],
        cancel=cancel,
    )
    series = runner.run(frames, mode=resolved["mode"], refresh=resolved["refresh"],
                        assemble=True)
    if not series.get("complete"):
        raise StagedBatchError(
            "staged_cpu batch incomplete: " + json.dumps(series.get("issues", []), ensure_ascii=False),
            report=series,
        )
    from .persistent_evidence import load_evidence
    from .main import _postprocess_result, _report_image, _save_batch_results
    from .region_export import RegionRunExport, image_identifier, json_text
    from .regions import canonical_image
    from .tagger_preprocessing import transform_metadata

    filters = __import__(runtime.__package__ + ".comfy_evidence", fromlist=["filter_tag_sets"])
    resources = SimpleNamespace(labels=built["labels"], detectors=built["detectors"])
    export = None
    if built.get("sam_config") is not None:
        first_ref = (series.get("evidence") or {}).get(frames[0]["id"], {}).get("default")
        first_evidence = load_evidence(store, first_ref).data() if first_ref else {}
        export = RegionRunExport(options.regions_output_dir, built["sam_config"],
                                 built["sam_provenance"],
                                 {"wd": first_evidence.get("model", {}),
                                  "options": asdict(options)})
        print(f"SAM export: {export.root}")
    detailed_results, merged_results = [], []
    try:
        for path, frame in zip(paths, frames):
            ref = (series.get("evidence") or {}).get(frame["id"], {}).get("default")
            if not ref:
                raise StagedBatchError(
                    f"staged_cpu batch missing evidence for {frame['relative_path']}", report=series)
            evidence = load_evidence(store, ref)
            evidence_data = evidence.data()
            frame_data = evidence_data["frames"][0]
            filtered = filters.filter_tag_sets(
                evidence, built["options"]).data()["frames"][0]
            relative = path.relative_to(image_folder).as_posix()
            digest = frame["image_sha256"]
            image_id = image_identifier(relative, digest)
            masks_dir = None
            temporary = None
            canonical_path = None
            orientation = None
            frame_image = None
            try:
                if export is not None:
                    import tempfile
                    temporary = tempfile.TemporaryDirectory(
                        prefix="portion-", dir=export.root / ".staging")
                    masks_dir = Path(temporary.name)
                    frame_image, orientation = canonical_image(path)
                    canonical_path = masks_dir / "canonical.png"
                    frame_image.save(canonical_path)
                    export.status(image_id, "read", source=relative, source_sha256=digest)
                    export.status(image_id, "segmented", source=str(path))
                detectors, _ = _convert_detectors(
                    store, filtered, built, frame_data, image_id, masks_dir,
                    frame_image=frame_image, export=export is not None)
            finally:
                if frame_image is not None:
                    frame_image.close()
            detailed = {"image_path": str(path)}
            if export is not None:
                detailed["image_id"] = image_id
            detailed["full_image"] = _legacy_record(
                filtered["full_image"], include_provenance=export is not None)
            detailed["detectors"] = detectors
            if "transform" in built:
                detailed["model_profile"] = transform_metadata(built["transform"])
            if export is not None:
                detailed["tagging_fingerprint"] = hashlib.sha256(json_text([
                    digest, evidence_data.get("model"),
                    [asdict(rule) for rule in built["detectors"]],
                    [record.get("view") for rows in detectors.values() for record in rows],
                ]).encode()).hexdigest()
                export.status(image_id, "tagged", source=str(path))
            try:
                detailed, merged = _postprocess_result(detailed, resources, options)
                if export is not None:
                    export.commit(image_id, canonical_path, detailed, merged, masks_dir,
                                  {"sam_batch_metrics": {}},
                                  {**orientation, "source_sha256": digest})
            finally:
                if temporary is not None:
                    temporary.cleanup()
            detailed_results.append(detailed)
            merged_results.append(merged)
            _report_image(detailed, merged, options)
            if export is not None:
                print(f"SAM saved {len(detailed_results)}/{len(frames)}")
        if export is not None:
            export.finish("complete")
        _save_batch_results(detailed_results, merged_results, options.output_file)
        return detailed_results, merged_results
    except BaseException as error:
        if export is not None:
            export.finish("cancelled" if isinstance(error, KeyboardInterrupt) else "error",
                          f"{type(error).__name__}: {error}")
        raise

"""Sequential Low RAM weight measurements for Huge and SAM 3.1 FP32.

Every heavy worker is launched once under Scripts.low_ram_monitor with the
pilot limits (>=768 MiB reserve, <=4608 MiB tree private), one frame, offline
flags, and no automatic retry. If the monitor stops a run, the report keeps
the concrete outcome and the command is not repeated automatically.

The orchestrator never edits working databases, datasets, graphs or model
files. It copies the historical pilot evidence frame/store into a new work
folder and writes small JSON summaries there / to the requested report path.

Internal worker mode (used by the orchestrator):
    python -B audit/low_ram_weights.py --worker JOB.json
Public modes:
    python -B -m audit.low_ram_weights huge-pread --work DIR --out REPORT.json
    python -B -m audit.low_ram_weights huge-mmap  --work DIR --out REPORT.json
    python -B -m audit.low_ram_weights sam-import --work DIR --out REPORT.json
    python -B -m audit.low_ram_weights sam-full  --work DIR --out REPORT.json
    python -B -m audit.low_ram_weights fixture-mmap --work DIR --out REPORT.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_PILOT = Path(os.environ.get("LOCALAPPDATA", "")) / "Temp/opencode/wdv3-optimizer-pilot-20261218-bounded"
HUGE = "animetimm/convnextv2_huge.dbv4-full"
HUGE_FOLDER = ROOT / "models/taggers" / HUGE
SAM_FOLDER = ROOT / "models/sam3"
GENERAL_THRESHOLD = 0.35
CHARACTER_THRESHOLD = 0.75
SAM_PROMPT = "ribbon bow"
SAM_CONFIDENCE = 0.45
SAM_MAX_REGIONS = 2
TOLERANCE = 1e-5


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Worker helpers
# ---------------------------------------------------------------------------

def _worker_progress(progress_path, progress):
    _atomic_json(progress_path, progress)


class _Phases:
    def __init__(self, marker_path, progress_path, progress):
        self.marker_path = Path(marker_path)
        self.progress_path = Path(progress_path)
        self.progress = progress
        self.started_at = time.perf_counter()
        self.last = self.started_at
        self.current = None
        self.events = []

    def _store_elapsed(self, now):
        if self.current is not None:
            elapsed = now - self.last
            key = "phase_elapsed_seconds"
            self.progress.setdefault(key, {})[self.current] = round(
                self.progress.get(key, {}).get(self.current, 0.0) + elapsed, 6
            )

    def mark(self, name):
        now = time.perf_counter()
        self._store_elapsed(now)
        self.last = now
        self.current = name
        self.events.append({"phase": name, "at_seconds": round(now - self.started_at, 3)})
        self.progress["events"] = self.events
        with self.marker_path.open("a", encoding="utf-8") as stream:
            stream.write(name + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        _worker_progress(self.progress_path, self.progress)

    def finish(self):
        now = time.perf_counter()
        self._store_elapsed(now)
        self.last = now
        self.current = None
        _worker_progress(self.progress_path, self.progress)


def _serve_worker(job_path):
    import faulthandler

    faulthandler.enable()
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    action = job["action"]
    result_path = Path(job["result"])
    progress_path = Path(job["progress"])
    marker_path = Path(job["marker"])
    progress = {"action": action, "status": "running", "pid": os.getpid()}
    _worker_progress(progress_path, progress)
    phases = _Phases(marker_path, progress_path, progress)
    try:
        if action == "huge":
            _worker_huge(job, progress, phases, result_path)
        elif action == "sam":
            _worker_sam(job, progress, phases, result_path)
        elif action == "fixture":
            _worker_fixture(job, progress, phases, result_path)
        elif action == "huge_fixture":
            _worker_huge_fixture(job, progress, phases, result_path)
        else:
            raise ValueError(f"unknown worker action: {action}")
        phases.finish()
        progress["status"] = "ok"
        _worker_progress(progress_path, progress)
    except BaseException as exc:
        progress["status"] = "error"
        progress["error"] = f"{type(exc).__name__}: {exc}"
        progress["traceback"] = traceback.format_exc()[-6000:]
        _worker_progress(progress_path, progress)
        print(progress["traceback"], file=sys.stderr, flush=True)
        raise


def _worker_huge(job, progress, phases, result_path):
    phases.mark("import")
    import torch
    import psutil
    import safetensors
    import timm

    torch.set_num_threads(3)
    from Scripts import tagger_resources
    from Scripts.tagger_preprocessing import prepare_tensor
    from Scripts.wdv3_timm import get_tags

    progress["environment"] = {
        "python": sys.version,
        "torch": torch.__version__,
        "timm": timm.__version__,
        "safetensors": safetensors.__version__,
        "platform": sys.platform,
        "threads": torch.get_num_threads(),
    }
    _worker_progress(phases.progress_path, progress)

    phases.mark("load")
    network = tagger_resources.load_network_low_ram(Path(job["model_folder"]), backend=job["backend"])
    parameters = list(network.parameters())
    buffers = list(network.buffers())
    meta = [name for name, tensor in [*network.named_parameters(), *network.named_buffers()]
            if tensor.is_meta]
    wrong_dtype = [name for name, p in network.named_parameters() if p.dtype != torch.float32]
    wrong_device = [name for name, p in network.named_parameters() if p.device.type != "cpu"]
    finite = all(bool(torch.isfinite(p.flatten()[0]).item()) for p in parameters if p.numel())
    load_details = {
        "backend": job["backend"],
        "parameters": len(parameters),
        "buffers": len(buffers),
        "parameter_numel": sum(p.numel() for p in parameters),
        "parameter_bytes_fp32": sum(p.numel() * p.element_size() for p in parameters),
        "buffer_numel": sum(b.numel() for b in buffers),
        "meta_tensors": meta[:8],
        "meta_count": len(meta),
        "wrong_dtype": wrong_dtype[:8],
        "wrong_device": wrong_device[:8],
        "finite_first_samples": finite,
    }
    if meta or wrong_dtype or wrong_device or not finite or not parameters:
        raise RuntimeError(f"Huge load validation failed: {load_details}")
    progress["load_validation"] = load_details
    _worker_progress(phases.progress_path, progress)
    if job.get("mode") == "load_only":
        phases.finish()
        result = {"status": "loaded", "load_validation": load_details,
                  "phase_elapsed_seconds": progress.get("phase_elapsed_seconds", {})}
        _atomic_json(result_path, result)
        return

    phases.mark("prepare")
    labels, transform, _ = tagger_resources.load_tagger_metadata(
        HUGE, ROOT / "models/taggers", allow_download=False
    )
    from PIL import Image, ImageOps

    frame_path = Path(job["frame"])
    with Image.open(frame_path) as original:
        with ImageOps.exif_transpose(original) as transposed:
            image = transposed.convert("RGB")
    try:
        tensor = prepare_tensor(image, transform).unsqueeze(0)
        size = list(image.size)
    finally:
        image.close()
    progress["frame"] = {"path": str(frame_path), "sha256": _sha256(frame_path), "size": size,
                         "tensor_shape": list(tensor.shape), "tensor_dtype": str(tensor.dtype)}
    _worker_progress(phases.progress_path, progress)

    phases.mark("inference")
    with torch.inference_mode():
        logits = network(tensor)
        probs = logits.sigmoid().cpu()[0]
    caption, taglist, ratings, character, general = get_tags(
        probs, labels, -1, -1
    )
    raw = {
        "general": {name: float(score) for name, score in general.items()},
        "character": {name: float(score) for name, score in character.items()},
        "ratings": {name: float(score) for name, score in ratings.items()},
    }
    predicted_general = {name: score for name, score in raw["general"].items()
                         if score > GENERAL_THRESHOLD}
    predicted_character = {name: score for name, score in raw["character"].items()
                           if score > CHARACTER_THRESHOLD}
    comparison = None
    reference_path = job.get("reference")
    if reference_path:
        reference = json.loads(Path(reference_path).read_text(encoding="utf-8"))
        reference_raw = reference["raw"]
        category_diffs = {}
        category_keys_match = True
        for category in ("general", "character", "ratings"):
            left, right = raw[category], reference_raw[category]
            if set(left) != set(right):
                category_keys_match = False
                category_diffs[category] = {"keys_equal": False,
                                            "only_new": sorted(set(left) - set(right))[:8],
                                            "only_reference": sorted(set(right) - set(left))[:8]}
                continue
            max_diff = max((abs(left[key] - right[key]) for key in left), default=0.0)
            category_diffs[category] = {"keys": len(left), "max_abs_diff": max_diff}
        ref_tags = reference["merged_tags"]
        tag_diffs = {}
        tags_equal = True
        for category, predicted, threshold in (
            ("general", predicted_general, GENERAL_THRESHOLD),
            ("character", predicted_character, CHARACTER_THRESHOLD),
        ):
            expected = {name: float(score) for name, score in ref_tags[category].items()}
            # Compare the reference merged tag set with predictions from the
            # fresh raw scores at the same thresholds.
            if set(predicted) != set(expected):
                tags_equal = False
                tag_diffs[category] = {
                    "equal": False,
                    "only_new": sorted(set(predicted) - set(expected))[:8],
                    "only_reference": sorted(set(expected) - set(predicted))[:8],
                }
            else:
                max_diff = max((abs(predicted[name] - expected[name]) for name in predicted), default=0.0)
                tag_diffs[category] = {"equal": True, "count": len(predicted), "max_abs_diff": max_diff}
        max_raw_diff = max((entry.get("max_abs_diff", float("inf"))
                            for entry in category_diffs.values()), default=float("inf"))
        comparison = {
            "reference": str(reference_path),
            "artifact_id": reference.get("artifact_id"),
            "categories": category_diffs,
            "keys_equal": category_keys_match,
            "tags_equal": tags_equal,
            "tag_categories": tag_diffs,
            "max_abs_diff": max_raw_diff,
            "tolerance": TOLERANCE,
            "within_tolerance": bool(category_keys_match and tags_equal and max_raw_diff <= TOLERANCE),
        }
        if not comparison["within_tolerance"]:
            progress["comparison"] = comparison
            _worker_progress(phases.progress_path, progress)
            raise RuntimeError(f"Huge reference comparison failed: {comparison}")
    phases.finish()
    result = {
        "status": "ok",
        "load_validation": load_details,
        "comparison": comparison,
        "predicted_tags": {
            "general": predicted_general,
            "character": predicted_character,
        },
        "caption_count": len(caption),
        "phase_elapsed_seconds": progress.get("phase_elapsed_seconds", {}),
    }
    progress["comparison"] = comparison
    _atomic_json(result_path, result)


def _sam_probe_lazy(folder, header):
    """Meta-only check that the installed Transformers supports lazy FP32 models."""
    import torch
    from transformers import Sam3Config, Sam3Model

    with torch.device("meta"):
        config = Sam3Config.from_pretrained(str(folder), local_files_only=True)
        model = Sam3Model(config)
    state = model.state_dict()
    expected = set(state)
    actual = set(header["tensors"])
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    shapes = [
        name for name in sorted(expected & actual)
        if tuple(state[name].shape) != header["tensors"][name]["shape"]
    ]
    return {
        "config_dtype": str(getattr(config, "dtype", None)),
        "meta_initialization": True,
        "state_entries": len(state),
        "checkpoint_entries": len(actual),
        "missing": missing[:8],
        "unexpected": unexpected[:8],
        "shape_mismatches": shapes[:8],
        "keys_match": not missing and not unexpected and not shapes,
        "target_fp32_parameter_bytes": sum(p.numel() * 4 for p in state.values() if p.is_floating_point()),
        "parameter_numel": sum(p.numel() for p in state.values()),
        "get_vision_features": callable(getattr(model, "get_vision_features", None)),
        "get_text_features": callable(getattr(model, "get_text_features", None)),
        "submodules": [name for name, _ in model.named_children()],
    }


def _worker_sam(job, progress, phases, result_path):
    phases.mark("import")
    import torch
    import transformers
    from transformers import Sam3Model, Sam3Processor
    import safetensors

    torch.set_num_threads(3)
    from Scripts.low_ram_loaders import safetensors_header

    folder = Path(job["model_folder"])
    header = safetensors_header(folder / "model.safetensors")
    config_data = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    progress["environment"] = {
        "python": sys.version,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "safetensors": safetensors.__version__,
        "platform": sys.platform,
        "threads": torch.get_num_threads(),
        "HF_DEACTIVATE_ASYNC_LOAD": os.environ.get("HF_DEACTIVATE_ASYNC_LOAD"),
    }
    progress["weights"] = {
        "path": str(folder / "model.safetensors"),
        "bytes": header["file_bytes"],
        "data_bytes": header["data_bytes"],
        "actual_dtypes": header["dtypes"],
        "config_declared_dtype": config_data.get("dtype"),
        "dtype_matches_config": set(header["dtypes"]) <= {str(config_data.get("dtype", "")).upper().replace("BFLOAT16", "BF16").replace("FLOAT32", "F32").replace("FLOAT16", "F16")},
    }
    _worker_progress(phases.progress_path, progress)
    stage = job.get("stage", "full")

    phases.mark("probe")
    progress["lazy_probe"] = _sam_probe_lazy(folder, header)
    _worker_progress(phases.progress_path, progress)
    if stage == "import":
        phases.finish()
        _atomic_json(result_path, {"status": "ok", "environment": progress["environment"],
                                   "weights": progress["weights"], "lazy_probe": progress["lazy_probe"],
                                   "phase_elapsed_seconds": progress.get("phase_elapsed_seconds", {})})
        return

    phases.mark("prepare")
    processor = Sam3Processor.from_pretrained(
        str(folder), local_files_only=True, trust_remote_code=False
    )
    frame_path = Path(job["frame"])
    from PIL import Image, ImageOps

    with Image.open(frame_path) as original:
        with ImageOps.exif_transpose(original) as transposed:
            image = transposed.convert("RGB")
    try:
        image_inputs = processor(images=image, return_tensors="pt")
        text_inputs = processor(text=[SAM_PROMPT], padding=True, return_tensors="pt")
        frame_info = {
            "path": str(frame_path), "sha256": _sha256(frame_path), "size": list(image.size),
            "pixel_values_shape": list(image_inputs["pixel_values"].shape),
            "pixel_values_dtype": str(image_inputs["pixel_values"].dtype),
            "input_ids_shape": list(text_inputs["input_ids"].shape),
            "text_prompt": SAM_PROMPT,
        }
    finally:
        image.close()
    progress["frame"] = frame_info
    _worker_progress(phases.progress_path, progress)
    if stage == "prepare":
        phases.finish()
        _atomic_json(result_path, {"status": "ok", "environment": progress["environment"],
                                   "weights": progress["weights"], "lazy_probe": progress["lazy_probe"],
                                   "frame": frame_info,
                                   "phase_elapsed_seconds": progress.get("phase_elapsed_seconds", {})})
        return

    phases.mark("load")
    model, loading_info = Sam3Model.from_pretrained(
        str(folder),
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.float32,
        use_safetensors=True,
        output_loading_info=True,
    )
    failures = {}
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        value = loading_info.get(key) if hasattr(loading_info, "get") else getattr(loading_info, key, None)
        if value:
            failures[key] = list(value)[:12] if not isinstance(value, str) else value[:2000]
    if failures:
        raise RuntimeError(f"Incomplete/incompatible Transformers SAM weights: {failures}")
    model.eval()
    parameter_dtypes = {}
    for parameter in model.parameters():
        key = str(parameter.dtype)
        parameter_dtypes[key] = parameter_dtypes.get(key, 0) + parameter.numel()
    buffer_dtypes = {}
    for buffer in model.buffers():
        key = str(buffer.dtype)
        buffer_dtypes[key] = buffer_dtypes.get(key, 0) + buffer.numel()
    load_validation = {
        "parameters": sum(1 for _ in model.parameters()),
        "parameter_dtypes_numel": parameter_dtypes,
        "buffer_dtypes_numel": buffer_dtypes,
        "all_parameters_fp32": set(parameter_dtypes) == {"torch.float32"},
        "all_parameters_cpu": all(p.device.type == "cpu" for p in model.parameters()),
        "meta_tensors": sum(1 for p in [*model.parameters(), *model.buffers()] if p.is_meta),
        "parameter_bytes_fp32": sum(p.numel() * p.element_size() for p in model.parameters()),
        "loading_info_failures": failures,
        "source_weight_dtype": header["dtypes"],
    }
    progress["load_validation"] = load_validation
    _worker_progress(phases.progress_path, progress)
    if not load_validation["all_parameters_fp32"] or not load_validation["all_parameters_cpu"] \
            or load_validation["meta_tensors"]:
        raise RuntimeError(f"SAM load validation failed: {load_validation}")
    if stage == "load":
        phases.finish()
        _atomic_json(result_path, {"status": "ok", "environment": progress["environment"],
                                   "weights": progress["weights"], "lazy_probe": progress["lazy_probe"],
                                   "frame": frame_info, "load_validation": load_validation,
                                   "phase_elapsed_seconds": progress.get("phase_elapsed_seconds", {})})
        return

    phases.mark("vision")
    pixels = image_inputs["pixel_values"].to(dtype=torch.float32)
    with torch.inference_mode():
        vision_embeds = model.get_vision_features(pixel_values=pixels)
    progress["vision_shapes"] = {
        key: list(value.shape) if hasattr(value, "shape") else str(type(value))
        for key, value in vision_embeds.items()
    }
    _worker_progress(phases.progress_path, progress)

    phases.mark("text")
    with torch.inference_mode():
        text_embeds = model.get_text_features(
            input_ids=text_inputs["input_ids"],
            attention_mask=text_inputs["attention_mask"],
            return_dict=True,
        )
    progress["text_shape"] = list(text_embeds.pooler_output.shape)
    _worker_progress(phases.progress_path, progress)

    phases.mark("forward")
    with torch.inference_mode():
        predictions = model(
            vision_embeds=vision_embeds,
            text_embeds=text_embeds,
        )
    scores = predictions.pred_logits[0].sigmoid()
    if predictions.presence_logits is not None:
        scores = scores * predictions.presence_logits[0].sigmoid().reshape(())
    values = [float(value) for value in scores.tolist()]
    above = sorted(
        [(index, value) for index, value in enumerate(values) if value > SAM_CONFIDENCE],
        key=lambda item: item[1], reverse=True,
    )
    progress["predictions"] = {
        "pred_logits_shape": list(predictions.pred_logits.shape),
        "pred_masks_shape": list(predictions.pred_masks.shape),
        "pred_boxes_shape": list(predictions.pred_boxes.shape),
        "candidate_count": len(values),
        "above_confidence": len(above),
        "max_score": max(values) if values else None,
        "top_scores": [round(value, 6) for _, value in above[:5]],
    }
    _worker_progress(phases.progress_path, progress)

    phases.mark("masks")
    masks = []
    width, height = image.size
    for index, value in above[:SAM_MAX_REGIONS]:
        with torch.inference_mode():
            raw_mask = predictions.pred_masks[0, index][None, None]
            probabilities = torch.nn.functional.interpolate(
                raw_mask.float(), size=(height, width), mode="bilinear", align_corners=False
            ).sigmoid()[0, 0].cpu().numpy()
        selected = probabilities > 0.5
        import numpy as np
        area = int(np.count_nonzero(selected))
        if area:
            ys, xs = np.nonzero(selected)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        else:
            bbox = None
        masks.append({"candidate": index, "score": value, "area_px": area, "bbox": bbox,
                      "shape": [height, width]})
        del probabilities, selected
    progress["masks"] = masks
    if not above:
        outcome = "no_mask_above_confidence"
    else:
        outcome = "mask_candidates_computed"
    _worker_progress(phases.progress_path, progress)
    phases.finish()
    result = {
        "status": "ok",
        "outcome": outcome,
        "environment": progress["environment"],
        "weights": progress["weights"],
        "lazy_probe": progress["lazy_probe"],
        "frame": frame_info,
        "load_validation": load_validation,
        "vision_shapes": progress["vision_shapes"],
        "text_shape": progress["text_shape"],
        "predictions": progress["predictions"],
        "masks": masks,
        "phase_elapsed_seconds": progress.get("phase_elapsed_seconds", {}),
        "components_separate": True,
    }
    _atomic_json(result_path, result)


def _worker_fixture(job, progress, phases, result_path):
    """Tiny F32 safetensors fixture: compare pread/mmap bitwise under monitor."""
    phases.mark("import")
    import torch
    from safetensors.torch import save_file
    import safetensors

    torch.set_num_threads(2)
    from Scripts.tagger_resources import load_weight_state

    root = Path(job["work"]) / "fixture"
    root.mkdir(parents=True, exist_ok=True)
    path = root / "tiny.safetensors"
    tensors = {
        "weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "bias": torch.tensor([1.5, -2.5], dtype=torch.float32),
    }
    phases.mark("write")
    save_file(tensors, path)
    phases.mark("pread")
    pread = load_weight_state(path, backend="pread")
    phases.mark("mmap")
    mmap = load_weight_state(path, backend="mmap")
    equal = set(pread) == set(mmap) and all(torch.equal(pread[k], mmap[k]) for k in pread)
    if not equal:
        raise RuntimeError("tiny fixture pread/mmap differ")
    phases.finish()
    result = {
        "status": "ok", "safetensors": safetensors.__version__, "torch": torch.__version__,
        "reader_backends_available": True, "pread_mmap_bitwise_equal": equal,
        "file_bytes": path.stat().st_size, "dtypes": {k: str(v.dtype) for k, v in pread.items()},
        "phase_elapsed_seconds": progress.get("phase_elapsed_seconds", {}),
    }
    _atomic_json(result_path, result)


def _worker_huge_fixture(job, progress, phases, result_path):
    """Controlled tiny FP32 tagger fixture: reference vs meta pread/mmap.

    This is a fixture check, not a real Huge run: it validates the production
    meta+assign loader, completeness checks, tolerance/tag comparison, and
    pread/mmap equivalence on a few KiB of synthetic weights.
    """
    phases.mark("import")
    import torch
    from torch import nn
    from safetensors.torch import save_file
    from unittest.mock import patch
    from Scripts import tagger_resources
    from Scripts.low_ram_loaders import validate_fp32_safetensors
    from Scripts.tagger_resources import load_weight_state

    torch.set_num_threads(2)

    class TinyTagger(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 4)
            self.register_buffer("scale", torch.ones(4))

        def forward(self, values):
            return torch.nn.functional.linear(values, self.fc.weight, self.fc.bias) * self.scale

    root = Path(job["work"]) / "huge-fixture"
    root.mkdir(parents=True, exist_ok=True)
    folder = root / "model"
    folder.mkdir(exist_ok=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    checkpoint = folder / "model.safetensors"
    state = {
        "fc.weight": torch.tensor([[0.5, -0.25, 0.75, 0.1],
                                   [-0.5, 0.4, 0.2, 0.3],
                                   [0.2, 0.1, -0.4, 0.6],
                                   [0.3, 0.2, 0.1, -0.5]], dtype=torch.float32),
        "fc.bias": torch.tensor([0.1, -0.2, 0.3, 0.4], dtype=torch.float32),
        "scale": torch.tensor([1.0, 1.25, 0.75, 1.5], dtype=torch.float32),
    }
    phases.mark("write")
    save_file(state, checkpoint)
    header = validate_fp32_safetensors(checkpoint, expected={
        key: torch.empty_like(value, device="meta") for key, value in state.items()
    })
    values = torch.tensor([[0.2, 0.3, -0.1, 0.4], [0.1, -0.2, 0.5, 0.0]], dtype=torch.float32)

    # Independent reference: ordinary copying load_state_dict on CPU.
    phases.mark("reference")
    reference_weights = load_weight_state(checkpoint, backend="pread")
    reference = TinyTagger()
    reference.load_state_dict({key: value.clone() for key, value in reference_weights.items()}, strict=True)
    reference.eval()
    with torch.inference_mode():
        reference_logits = reference(values).sigmoid().cpu()

    results = {}
    for backend in ("pread", "mmap"):
        phases.mark(backend)
        with patch.object(tagger_resources.timm, "create_model", new=lambda *a, **k: TinyTagger()):
            network = tagger_resources.load_network_low_ram(folder, backend=backend)
        tensors = [*network.named_parameters(), *network.named_buffers()]
        results[backend] = {
            "meta": [name for name, t in tensors if t.is_meta],
            "wrong_dtype": [name for name, t in network.named_parameters() if t.dtype != torch.float32],
            "weights_equal_reference": all(
                torch.equal(dict(network.named_parameters())[key], value)
                for key, value in state.items() if key in dict(network.named_parameters())
            ) and torch.equal(network.scale, state["scale"]),
        }
        with torch.inference_mode():
            results[backend]["scores"] = network(values).sigmoid().cpu()
        results[backend]["max_abs_diff_reference"] = float(
            (results[backend]["scores"] - reference_logits).abs().max().item()
        )
    pread_scores = results["pread"].pop("scores")
    mmap_scores = results["mmap"].pop("scores")
    pread_mmap_diff = float((pread_scores - mmap_scores).abs().max().item())
    labels = ["tag_a", "tag_b", "tag_c", "tag_d"]
    threshold = 0.5
    reference_tags = {
        "frame0": [name for name, score in zip(labels, reference_logits[0].tolist()) if score > threshold],
        "frame1": [name for name, score in zip(labels, reference_logits[1].tolist()) if score > threshold],
    }
    predicted_tags = {
        "frame0": [name for name, score in zip(labels, pread_scores[0].tolist()) if score > threshold],
        "frame1": [name for name, score in zip(labels, pread_scores[1].tolist()) if score > threshold],
    }
    max_diff = max(
        results["pread"]["max_abs_diff_reference"],
        results["mmap"]["max_abs_diff_reference"],
        pread_mmap_diff,
    )
    ok = (
        header["dtypes"] == {"F32": 3}
        and not any(results[backend]["meta"] for backend in results)
        and not any(results[backend]["wrong_dtype"] for backend in results)
        and all(results[backend]["weights_equal_reference"] for backend in results)
        and results["pread"]["max_abs_diff_reference"] <= TOLERANCE
        and results["mmap"]["max_abs_diff_reference"] <= TOLERANCE
        and pread_mmap_diff <= TOLERANCE
        and predicted_tags == reference_tags
    )
    phases.mark("compare")
    phases.finish()
    fixture_result = {
        "status": "ok" if ok else "failed",
        "scope": "controlled synthetic tiny FP32 fixture; NOT a real Huge run",
        "checkpoint_bytes": checkpoint.stat().st_size,
        "entries": sorted(state),
        "dtypes": header["dtypes"],
        "pread": results["pread"],
        "mmap": results["mmap"],
        "pread_mmap_max_abs_diff": pread_mmap_diff,
        "reference_tags": reference_tags,
        "predicted_tags": predicted_tags,
        "tags_unchanged": predicted_tags == reference_tags,
        "max_abs_diff": max_diff,
        "tolerance": TOLERANCE,
        "within_tolerance": max_diff <= TOLERANCE,
        "phase_elapsed_seconds": progress.get("phase_elapsed_seconds", {}),
    }
    progress["fixture_result"] = fixture_result
    _atomic_json(result_path, fixture_result)
    if not ok:
        raise RuntimeError(f"controlled Huge fixture failed: {fixture_result}")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def _copy_reference(work, pilot):
    """Copy the pilot evidence/frame into the isolated work folder (read-only source)."""
    pilot = Path(pilot)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    frames = work / "frame.jpg"
    if not frames.exists():
        source = pilot / "frames/target.jpg"
        if not source.is_file():
            raise FileNotFoundError(f"pilot frame missing: {source}")
        shutil.copyfile(source, frames)
    expected_frame = "2c86257a5b790d083f4dfcd63938907677e75e608b1abc91524dd8309051c49c"
    if _sha256(frames) != expected_frame:
        raise RuntimeError("copied pilot frame hash mismatch")
    evidence = work / "evidence"
    if not evidence.exists():
        shutil.copytree(pilot / "evidence", evidence)
    from Scripts.artifact_store import ArtifactStore

    # dataset root must exist; use a dedicated empty directory.
    dataset = work / "dataset"
    dataset.mkdir(exist_ok=True)
    store = ArtifactStore(dataset, evidence)
    reference_path = work / "reference.json"
    artifact_id = "697daa317b22189831a3bc1c9ba220f56140b28d7deaf270804f1271469aec19"
    if not reference_path.exists():
        record = store.load(artifact_id)
        raw = record["payload"]
        receipt = json.loads(
            (pilot / "manager/optimizer-queue/ef775fc862334813a9cd581ac987d858/receipt.json").read_text(encoding="utf-8")
        )
        frame_report = receipt["report"]["frames"]["target.jpg"]
        merged = frame_report["merged_tags"]
        reference = {
            "source": str(pilot / "evidence"),
            "artifact_id": artifact_id,
            "stage": record["stage"],
            "raw": raw,
            "merged_tags": {"general": merged["general"], "character": merged["character"]},
            "provenance": merged.get("provenance"),
            "receipt_attempt": receipt["attempt"],
            "frame_sha256": expected_frame,
            "pilot_monitor": json.loads(
                (pilot / "manager/optimizer-queue/ef775fc862334813a9cd581ac987d858/monitor.json").read_text(encoding="utf-8")
            ),
        }
        _atomic_json(reference_path, reference)
    return frames, reference_path, evidence


def _run_worker(work, out, kind, action, extra_job, worker_env, limits):
    from Scripts.low_ram_monitor import LowRamMonitor, LowRamLimits, LowRamRefusal

    work = Path(work)
    runs = work / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = runs / f"{kind}-{stamp}"
    run_dir.mkdir(parents=True)
    job_path = run_dir / "job.json"
    result_path = run_dir / "result.json"
    progress_path = run_dir / "progress.json"
    marker_path = run_dir / "phases.log"
    log_path = run_dir / "worker.log"
    job = {
        "action": action,
        "result": str(result_path),
        "progress": str(progress_path),
        "marker": str(marker_path),
        **extra_job,
    }
    _atomic_json(job_path, job)
    command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker", str(job_path)]
    env = dict(os.environ)
    env.update({
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
    })
    env.update(worker_env)
    monitor = LowRamMonitor(
        LowRamLimits(reserve_mib=limits["reserve_mib"], tree_limit_mib=limits["tree_limit_mib"],
                     poll_seconds=limits["poll_seconds"]),
        platform=None,
        telemetry=None,
    )
    log = log_path.open("wb")
    markers = []
    try:
        try:
            handle = monitor.start(
                command, phase="start", cwd=ROOT, env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            )
        except LowRamRefusal as exc:
            return _write_run_report(out, kind, run_dir, limits, dict(exc.report), None, None, markers, log_path, refused=True)
        stop_watch = threading.Event()

        def watch():
            seen = 0
            last_phase = "start"
            while not stop_watch.is_set():
                if marker_path.is_file():
                    text = marker_path.read_text(encoding="utf-8")
                    if not text.endswith("\n"):
                        text = text[:text.rfind("\n") + 1] if "\n" in text else ""
                    lines = [line.strip() for line in text.splitlines() if line.strip()]
                    for index in range(seen, len(lines)):
                        name = lines[index]
                        markers.append({"name": name})
                        try:
                            monitor.set_phase(name)
                            last_phase = name
                        except RuntimeError:
                            pass
                    seen = len(lines)
                stop_watch.wait(0.02)

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            code = handle.wait(timeout=extra_job.get("timeout_seconds"))
        finally:
            stop_watch.set()
            watcher.join(timeout=2)
    finally:
        log.close()
    monitor_report = monitor.report()
    worker_result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else None
    return _write_run_report(out, kind, run_dir, limits, monitor_report, worker_result,
                             progress, markers, log_path, returncode=code)


def _write_run_report(out, kind, run_dir, limits, monitor_report, worker_result, progress,
                      markers, log_path, *, returncode=None, refused=False):
    log_text = ""
    if Path(log_path).is_file():
        log_text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    report = {
        "kind": kind,
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "limits": limits,
        "run_dir": str(run_dir),
        "refused": refused,
        "returncode": returncode,
        "monitor": monitor_report,
        "worker": worker_result,
        "progress": progress,
        "markers": markers,
        "log_tail": log_text[-4000:],
        "log_sha256": hashlib.sha256(log_text.encode("utf-8")).hexdigest() if log_text else None,
    }
    if out:
        _atomic_json(out, report)
    outcome = {
        "kind": kind,
        "run_dir": str(run_dir),
        "report": str(out) if out else None,
        "status": monitor_report.get("status"),
        "stop_reason": monitor_report.get("stop_reason"),
        "diagnosis": monitor_report.get("diagnosis"),
        "started": monitor_report.get("started"),
        "monitor_returncode": monitor_report.get("returncode"),
        "worker_returncode": returncode,
        "worker_status": worker_result.get("status") if worker_result else (progress.get("status") if progress else None),
        "worker_error": (worker_result or progress or {}).get("error"),
        "phases": {entry["name"]: {
            "elapsed_seconds": entry["elapsed_seconds"],
            "peak_private_bytes": entry["peak_private_bytes"],
            "peak_rss_bytes": entry["peak_rss_bytes"],
            "min_available_bytes": entry["min_available_bytes"],
            "samples": entry["samples"],
        } for entry in monitor_report.get("phases", [])},
        "overall": monitor_report.get("overall"),
    }
    print(json.dumps(outcome, ensure_ascii=False, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command")
    limits_default = {"reserve_mib": 768, "tree_limit_mib": 4608, "poll_seconds": 0.1}
    for name in ("huge-pread", "huge-mmap", "fixture-huge", "sam-import", "sam-full", "fixture-mmap"):
        command = sub.add_parser(name)
        command.add_argument("--work", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--pilot", type=Path, default=DEFAULT_PILOT)
        command.add_argument("--frame", type=Path, default=None)
        command.add_argument("--reserve-mib", type=int, default=limits_default["reserve_mib"])
        command.add_argument("--tree-limit-mib", type=int, default=limits_default["tree_limit_mib"])
        command.add_argument("--poll-seconds", type=float, default=limits_default["poll_seconds"])
        command.add_argument("--timeout", type=float, default=900.0)
        if name.startswith("huge"):
            command.add_argument("--load-only", action="store_true")
    args = parser.parse_args(argv)
    if args.worker:
        _serve_worker(args.worker)
        return 0
    if not args.command:
        parser.error("command required")
    limits = {"reserve_mib": args.reserve_mib, "tree_limit_mib": args.tree_limit_mib,
              "poll_seconds": args.poll_seconds}
    if limits["reserve_mib"] < 768 or limits["tree_limit_mib"] > 4608 or limits["tree_limit_mib"] <= 0:
        parser.error("measurements require reserve_mib>=768 and 0<tree_limit_mib<=4608")
    work = args.work.resolve()
    if args.command.startswith("huge"):
        frame, reference, evidence = _copy_reference(work, args.pilot)
        if args.frame is not None:
            if _sha256(args.frame) != _sha256(frame):
                parser.error("--frame must be the same one-frame pilot target")
        extra = {
            "model_folder": str(HUGE_FOLDER),
            "frame": str(frame),
            "reference": str(reference),
            "backend": "pread" if args.command == "huge-pread" else "mmap",
            "mode": "load_only" if args.load_only else "load_infer",
            "timeout_seconds": args.timeout,
        }
        report = _run_worker(work, args.out, args.command, "huge", extra, {}, limits)
        return 0 if report["monitor"].get("status") == "completed" and report["monitor"].get("returncode") == 0 and report["worker"] else 1
    if args.command.startswith("sam"):
        frame = args.frame if args.frame is not None else _copy_reference(work, args.pilot)[0]
        extra = {
            "model_folder": str(SAM_FOLDER),
            "frame": str(frame),
            "stage": "import" if args.command == "sam-import" else "full",
            "timeout_seconds": args.timeout,
        }
        worker_env = {"HF_DEACTIVATE_ASYNC_LOAD": "1"}
        report = _run_worker(work, args.out, args.command, "sam", extra, worker_env, limits)
        return 0 if report["monitor"].get("status") == "completed" and report["monitor"].get("returncode") == 0 and report["worker"] else 1
    if args.command == "fixture-mmap":
        extra = {"work": str(work), "timeout_seconds": args.timeout}
        report = _run_worker(work, args.out, "fixture-mmap", "fixture", extra, {}, limits)
        return 0 if report["monitor"].get("status") == "completed" and report["monitor"].get("returncode") == 0 and report["worker"] else 1
    if args.command == "fixture-huge":
        extra = {"work": str(work), "timeout_seconds": args.timeout}
        report = _run_worker(work, args.out, "fixture-huge", "huge_fixture", extra, {}, limits)
        return 0 if report["monitor"].get("status") == "completed" and report["monitor"].get("returncode") == 0 and report["worker"] else 1
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    sys.exit(main())

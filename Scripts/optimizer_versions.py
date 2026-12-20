"""Fingerprint the worker installation used by a secured optimizer plan."""

import json
from pathlib import Path

from manager.optimizer_contract import METRIC_POLICY_VERSION, digest

from .inference_plan import file_digest

_ROOT = Path(__file__).resolve().parents[1]
_WD = ("model.safetensors", "pytorch_model.bin", "config.json", "selected_tags.csv",
       "preprocess.json", "tagger-source.json")
_SAM = ("model.safetensors", "config.json", "processor_config.json", "preprocessor_config.json",
        "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
        "special_tokens_map.json", "added_tokens.json")
_CODE = ("Scripts/optimizer_executor.py", "Scripts/optimizer_queue_worker.py",
         "Scripts/optimizer_evaluation_worker.py", "Scripts/inference_plan.py",
         "Scripts/low_ram_runner.py", "Scripts/stage_worker.py", "Scripts/low_ram_monitor.py",
         "Scripts/low_ram_mode.py", "comfy_persistent_runtime.py", "comfy_processing.py",
         "Scripts/regions.py", "Scripts/region_window.py", "Scripts/tagger_resources.py",
         "Scripts/tagger_preprocessing.py")
_RULES = ("comfy_evidence.py", "Scripts/preprocess.py", "Scripts/tag_utils.py", "Scripts/tag_names.py",
          "Scripts/tag_rules.py", "manager/optimizer_planner.py", "manager/optimizer_evaluation.py",
          "manager/optimizer_contract.py")


def _folder(path, names):
    root = Path(path).resolve(strict=True)
    if root.is_file():
        root = root.parent
    result = {name: file_digest(root / name) for name in names if (root / name).is_file()}
    if not result:
        raise ValueError("An approved model binding is empty")
    return result


def observed_versions(settings):
    from importlib.metadata import PackageNotFoundError, version

    engines = {}
    for package in ("torch", "timm", "ultralytics", "transformers", "Pillow"):
        try:
            engines[package] = version(package)
        except PackageNotFoundError:
            engines[package] = None
    models = {
        "wd": {key: _folder(path, _WD) for key, path in settings["wd_models"].items()},
        "yolo": {key: file_digest(path) for key, path in settings.get("yolo_models", {}).items()},
        "sam": {key: _folder(path, _SAM) for key, path in settings.get("sam_models", {}).items()},
        "device": settings.get("device", "cpu"), "engines": engines,
    }
    return dict(models=digest(models), code=digest([file_digest(_ROOT / path) for path in _CODE]),
                rules=digest([file_digest(_ROOT / path) for path in _RULES]),
                metric_policy=METRIC_POLICY_VERSION)


if __name__ == "__main__":
    import sys

    print(json.dumps(observed_versions(json.loads(Path(sys.argv[1]).read_bytes()))))

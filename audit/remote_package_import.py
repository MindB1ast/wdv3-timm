"""Run with python -I -B from the staged package, without repository imports."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile


def main():
    if sys.platform != "linux" or not sys.flags.isolated:
        raise SystemExit("requires Linux and python -I")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-fixture", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if sys.version_info[:2] != (3, 11):
        raise SystemExit("requires Python 3.11")
    os.environ.update(HF_HUB_OFFLINE="1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    if args.cpu_fixture:
        plan = json.loads((root.parent / "plan.json").read_bytes())
        if plan["kind"] != "code":
            raise SystemExit("fixture must be code-only")
        for name, info in plan["files"].items():
            path = root.parent / name
            if not path.resolve().is_relative_to(root) or path.is_symlink():
                raise SystemExit("unexpected source path")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
                    raise SystemExit("changed source")
    for line in (root / "audit/remote_package_linux.lock").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, pin = line.split("==")
        if args.cpu_fixture and name in ("torch", "torchvision"):
            pin = pin.replace("+cu126", "+cpu")
        if importlib.metadata.version(name) != pin:
            raise SystemExit(f"required {name}=={pin}")
    sys.path.insert(0, str(root))
    for name in ("Scripts.artifact_store", "Scripts.inference_plan", "manager.optimizer_contract",
                 "Scripts.optimizer_executor", "_wdv3_backend.comfy_persistent_runtime",
                 "_wdv3_backend.comfy_processing", "_wdv3_backend.comfy_evidence",
                 "Scripts.model", "Scripts.tagger_resources", "audit.remote_cuda",
                 "audit.remote_cuda_groups", "audit.remote_cuda_models"):
        module = importlib.import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise SystemExit("unexpected module origin")
        print("imported", name, flush=True)
    import torch
    if torch.version.cuda != (None if args.cpu_fixture else "12.6"):
        raise SystemExit("unexpected torch backend")
    print("verified", "CPU fixture" if args.cpu_fixture else "CUDA build")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as config:
        os.environ["YOLO_CONFIG_DIR"] = config
        main()

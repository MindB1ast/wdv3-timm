"""Verify the application and CAFormer/YOLO sidecar for python-cu126-r1."""

from collections.abc import Callable
import json
from pathlib import Path
import re

from audit import pod_standalone_models as verify


RELEASE_SHA256 = "5654ee49f8247fbe1bce021ecbc170c6f474555020b4caed865d1f9ceb37b091"
MODELS_SHA256 = "38625c8adaec3c7181f553a3512ce9b408d18bbcf28ab06d00b35af72fa63edf"
MODEL_FILES = (
    *(f"wd/{verify.CA}/{name}" for name in (*verify.CA_PINS, "selected_tags.csv", "model.safetensors")),
    *(f"yolo/{name}" for name in verify.YOLO.values()),
)


class _Progress:
    """Discard verified blocks, allowing cancellation during large weights."""

    def __init__(self, check):
        self.check = check

    def write(self, block):
        self.check()
        return len(block)


def prepare(release: Path, models: Path, check: Callable[[], None]) -> dict[str, tuple[Path, int, str]]:
    """Return local paths and transfer pins. Sender must verify bytes again on use."""
    check()
    release, models = verify._absolute(release), verify._absolute(models)
    progress = _Progress(check)
    identities = {}

    def read(path, limit=None):
        pin = verify._pin(path)
        identities[path] = pin
        return verify._read(path, pin, progress, limit=limit)

    def manifest(path, expected):
        entry, raw = read(path, limit=1024 * 1024)
        if entry["sha256"] != expected:
            raise ValueError(f"{path.name} SHA-256 mismatch")
        return json.loads(raw, object_pairs_hook=verify._unique), len(raw)

    standalone, _ = manifest(release / "standalone.json", RELEASE_SHA256)
    model_path = models / verify.MANIFEST
    model_manifest, model_size = manifest(model_path, MODELS_SHA256)
    sources, files = standalone["sources"], model_manifest["files"]
    if not sources or any(not re.fullmatch(r"(?:\w+/)?\w+\.py", name, re.ASCII) for name in sources):
        raise ValueError("invalid application source list")
    if not files.keys() >= set(MODEL_FILES):
        raise ValueError("missing model entry")

    result = {f"models/{verify.MANIFEST}": (model_path, model_size, MODELS_SHA256)}
    for prefix, root, entries, names in (("app", release / "app", sources, sources),
                                         ("models", models, files, MODEL_FILES)):
        for name in names:
            path = root / name
            actual, _ = read(path)
            if actual != entries[name]:
                raise ValueError(f"sidecar file mismatch: {prefix}/{name}")
            result[f"{prefix}/{name}"] = path, actual["bytes"], actual["sha256"]

    # Earlier sources may have been replaced while reading the weights.
    check()
    if any(verify._pin(path) != pin for path, pin in identities.items()):
        raise ValueError("sidecar input changed")
    return result

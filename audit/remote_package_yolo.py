"""Local-only preparation of pinned YOLO resources. Never bundled."""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import shutil
import stat
import tempfile

from .remote_package import YOLO, _checked_path, regular
from manager.optimizer_contract import validate_profile


def _copy(source, target, pin):
    source, info = _checked_path(source)
    if not stat.S_ISREG(info.st_mode) or source.name != target.name or not pin:
        raise ValueError("unexpected YOLO source")
    with source.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if not os.path.samestat(info, opened) or not opened.st_size:
            raise ValueError("YOLO source changed")
        if hashlib.file_digest(stream, "sha256").hexdigest() != pin:
            raise ValueError("YOLO source hash mismatch")
        stream.seek(0)
        with target.open("xb") as out:
            shutil.copyfileobj(stream, out, length=1024 * 1024)
        stream.seek(0)
        if (hashlib.file_digest(stream, "sha256").hexdigest() != pin
                or not os.path.samestat(opened, _checked_path(source)[1])):
            raise ValueError("YOLO source changed")
    with regular(target).open("rb") as copy:
        copied = os.fstat(copy.fileno())
        if (os.path.samestat(opened, copied) or not os.path.samestat(copied, regular(target).stat())
                or hashlib.file_digest(copy, "sha256").hexdigest() != pin):
            raise ValueError("YOLO copy mismatch")


@contextmanager
def independent_yolo(job, *, parent):
    """Yield a shallow job copy with private YOLO files for build and recheck."""
    parent, info = _checked_path(parent)
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("invalid YOLO workspace")
    profile = validate_profile(job["baseline_profile"])
    detectors = {d["name"]: d for d in profile["detectors"]}
    settings = job["settings"]
    models = {}
    with tempfile.TemporaryDirectory(dir=parent, prefix="pilot-yolo-") as work:
        for name, filename in YOLO.items():
            detector = detectors[name]
            if detector["kind"] != "yolo" or detector["model_path"] not in (name, filename):
                raise ValueError("unexpected YOLO model")
            key = detector["model_path"]
            target = Path(work) / filename
            _copy(settings["yolo_models"][key], target, detector["model_sha256"])
            models[key] = str(target)
        yield dict(job, settings=dict(settings, yolo_models=models))

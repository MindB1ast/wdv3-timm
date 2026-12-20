"""Offline standalone model tree for Linux; portable verifier (stdlib only)."""

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import stat


MANIFEST = "models.json"
CA = "animetimm/caformer_b36.dbv4-full"
VIT = "SmilingWolf/wd-vit-tagger-v3"
YOLO = {"person": "person_yolov8s-seg.pt", "face": "face_yolov9c.pt"}
WEIGHTS = ("model.safetensors", "pytorch_model.bin")
CACHE = ".cache/huggingface/download/config.json.metadata"
# Reviewed bytes from audit.remote_package; no checkout needed on the node.
CA_PINS = {
    "config.json": "7d37124c2cee13d743a8843a42f623d6e626b625e4eea5876cec7fea06f9270f",
    "preprocess.json": "60c3baca177a4be5513c7bd167c60411393d8af0e0463d6bf2ba3cb43db1a74a",
    "tagger-source.json": "55ac3d56b88dc0bde7e5d0de0ddc0f85c8dc1c9f954a8f0f55405b44a665b9ae",
}
BLOCK = 1024 * 1024


ERRORS = (OSError, ValueError, TypeError, RuntimeError)


@contextmanager
def _stage(name):
    """Keep only the innermost policy-defined stage, never exception text."""
    try:
        yield
    except ERRORS as exc:
        if not hasattr(exc, "model_stage"):
            exc.model_stage = name
        raise


def _require(ok, reason="invalid"):
    if not ok:
        exc = ValueError("invalid or changed model delivery")
        exc.model_reason = reason
        raise exc


def _unique(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "duplicate_key")
    return obj


def _local_windows(path):
    raw = os.fspath(path).replace("/", "\\")
    _require(not raw.startswith(("\\\\", "\\??\\")), "namespace")
    drive = PureWindowsPath(raw).drive
    _require(not drive or re.fullmatch("[a-zA-Z]:", drive), "namespace")


def _absolute(path):
    if os.name == "nt":
        _local_windows(path)
    path = Path(path)
    _require(".." not in path.parts)
    path = path.absolute()
    if os.name == "nt":
        _local_windows(path)
        _require(path.is_absolute() and re.fullmatch("[a-zA-Z]:", path.drive), "namespace")
        _require(all(":" not in p and not p.endswith((" ", ".")) and not Path(p).is_reserved()
                     for p in path.parts[1:]))
    return path


def _plain(path):
    if os.name == "nt":
        import ctypes
        flags = ctypes.windll.kernel32.GetFileAttributesW(str(path))
        if flags == -1:
            raise ctypes.WinError()
        _require(not flags & stat.FILE_ATTRIBUTE_REPARSE_POINT, "reparse")
    info = path.lstat()
    _require(not stat.S_ISLNK(info.st_mode), "symlink")
    return info


def _directory(path):
    for part in (*reversed(path.parents), path):
        _require(stat.S_ISDIR(_plain(part).st_mode))
    _require(path.resolve(strict=True) == path)
    return path


def _identity(info):
    _require(stat.S_ISREG(info.st_mode), "not_regular")
    _require(info.st_nlink == 1, "hardlink")
    _require(info.st_ino and info.st_size, "identity")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _pin(path):
    _directory(path.parent)
    return _identity(_plain(path))


def _optional(path):
    try:
        return _pin(path)
    except FileNotFoundError:
        return None


def _read(path, pin, output=None, *, limit=None):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    digest, data = hashlib.sha256(), bytearray()
    with os.fdopen(os.open(path, flags | getattr(os, "O_BINARY", 0)), "rb") as stream:
        opened = _identity(os.fstat(stream.fileno()))
        # Windows lstat/fstat may disagree on ctime.
        _require((opened[:-1] == pin[:-1] if os.name == "nt" else opened == pin)
                 and _pin(path) == pin, "identity")
        remaining = pin[2]
        _require(limit is None or remaining <= limit)
        while remaining:
            block = stream.read(min(remaining, BLOCK))
            _require(block)
            remaining -= len(block)
            digest.update(block)
            if output is not None:
                _require(output.write(block) == len(block))
            if limit is not None:
                data.extend(block)
        _require(not stream.read(1) and _identity(os.fstat(stream.fileno())) == opened
                 and _pin(path) == pin, "changed")
    return {"bytes": pin[2], "sha256": digest.hexdigest()}, bytes(data)


def _exact(root, names):
    children = {}
    for name in names:
        path = root / name
        while path != root:
            children.setdefault(path.parent, set()).add(path.name)
            path = path.parent
    for folder, expected in children.items():
        with os.scandir(_directory(folder)) as entries:
            for entry in entries:
                _require(entry.name in expected)
                expected.remove(entry.name)
        _require(not expected)


def _inventory(root, *, installed=False, target=None, model="both", full_only=False, yolo_source=None):
    """Derive paths from policy, never from supplied JSON."""
    files, taggers, detectors, pins = {}, {}, {}, {}

    def select(path):
        pins[path] = _optional(path)
        return pins[path] is not None

    def add(path, name, *, metadata=False):
        if path not in pins:
            pins[path] = _pin(path)
        _require(pins[path])
        dest = None
        if target:
            dest = target / name
            parent = target
            for part in dest.relative_to(target).parts[:-1]:
                _directory(parent)
                parent /= part
                parent.mkdir(exist_ok=True)
            _directory(parent)
        with dest.open("xb") if dest else nullcontext() as out:
            info, raw = _read(path, pins[path], out if not metadata else None,
                              limit=2 * BLOCK if metadata else None)
            if name.endswith("/" + CACHE):
                revision = raw.split(b"\n", 1)[0].removesuffix(b"\r")
                _require(re.fullmatch(rb"[0-9a-f]{40}", revision))
                _require(not installed or raw == revision + b"\n")
                raw = revision + b"\n"
                info = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            if out and metadata:
                out.write(raw)
        files[name] = info
        return raw

    _require(model in ("both", "vit", "caformer"))
    for key, repo, local in (("vit", VIT, "wd-vit-tagger-v3"), (CA, CA, CA)):
        prefix = "wd/" + key + "/"
        folder = root / prefix if installed else root / "taggers" / local
        if installed:
            try:
                _directory(folder)
            except FileNotFoundError:
                continue
        elif model != "both" and (model == "vit") != (key == "vit"):
            continue
        role = "vit" if key == "vit" else "caformer"
        with _stage(role + "_weights"):
            weight = next((w for w in WEIGHTS if select(folder / w)), None)
            _require(weight, "missing")
            add(folder / weight, prefix + weight)
        with _stage(role + "_labels"):
            add(folder / "selected_tags.csv", prefix + "selected_tags.csv")
        revision = None
        for name, kind in (("config.json", "config"), ("preprocess.json", "preprocess"),
                           ("tagger-source.json", "source")):
            with _stage(role + "_" + kind):
                if key == "vit" and kind != "config":
                    _require(not select(folder / name), "unapproved")
                    continue
                raw = add(folder / name, prefix + name, metadata=True)
                if key == CA:
                    _require(files[prefix + name]["sha256"] == CA_PINS[name], "sha256")
                obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
                _require(isinstance(obj, dict))
                if kind == "config":
                    arch = obj.get("architecture")
                    cfg = obj.get("pretrained_cfg")
                    _require(isinstance(arch, str) and isinstance(cfg, dict) and "input_size" in cfg)
                    _require(arch == "caformer_b36" if key == CA else
                             arch.startswith("vit_") and {"mean", "std", "interpolation"} <= cfg.keys())
                elif kind == "preprocess":
                    _require(isinstance(obj.get("test"), list) and obj["test"])
                else:
                    _require(obj == {"repo_id": repo})
        with _stage(role + "_revision"):
            if select(folder / CACHE):
                revision = add(folder / CACHE, prefix + CACHE, metadata=True).decode().strip()
        taggers[key] = dict(weights=weight, weights_sha256=files[prefix + weight]["sha256"],
                            labels_sha256=files[prefix + "selected_tags.csv"]["sha256"],
                            revision=revision)
    _require(taggers)
    if target:
        (target / "yolo").mkdir()
    if installed:
        with os.scandir(_directory(root / "yolo")) as entries:
            full_only = next(entries, None) is None
    if not full_only:
        for role, filename in YOLO.items():
            name = "yolo/" + filename
            with _stage(role):
                add((yolo_source or root / "yolo") / filename, name)
            detectors[role] = dict(model_path=filename, model_sha256=files[name]["sha256"])
    if installed:
        with _stage("tree"):
            _exact(root, [MANIFEST, "yolo", *files])
    with _stage("recheck"):
        _require(all(_optional(path) == pin for path, pin in pins.items()), "changed")
    return dict(schema="pod-standalone-models-v1", taggers=taggers, detectors=detectors, files=files)


def _encode(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _report(data):
    return dict(data, ok=True, manifest_sha256=hashlib.sha256(_encode(data)).hexdigest(),
                total_bytes=sum(f["bytes"] for f in data["files"].values()))


def _sources(source, yolo_source, full_only):
    with _stage("source"):
        root = _directory(_absolute(source))
    with _stage("yolo_source"):
        if yolo_source is not None:
            _require(not full_only and bool(yolo_source))
            yolo_source = _directory(_absolute(yolo_source))
    return root, yolo_source


def preview(source, *, model="both", full_only=False, yolo_source=None):
    root, yolo = _sources(source, yolo_source, full_only)
    return _report(_inventory(root, model=model, full_only=full_only, yolo_source=yolo))


def _check_pin(expected_manifest_sha256):
    _require(isinstance(expected_manifest_sha256, str)
             and re.fullmatch("[0-9a-f]{64}", expected_manifest_sha256), "pin_format")


def verify(bundle, *, expected_manifest_sha256):
    with _stage("manifest"):
        _check_pin(expected_manifest_sha256)
        root = _directory(_absolute(bundle))
        path = root / MANIFEST
        pin = _pin(path)
        info, raw = _read(path, pin, limit=65536)
        _require(info["sha256"] == expected_manifest_sha256, "sha256")
    data = _inventory(root, installed=True)
    with _stage("manifest"):
        _require(_encode(data) == raw and _pin(path) == pin, "changed")
    return _report(data)


def assemble(source, bundle, *, expected_manifest_sha256, model="both", full_only=False,
             yolo_source=None):
    with _stage("preflight"):
        _check_pin(expected_manifest_sha256)
    source, yolo = _sources(source, yolo_source, full_only)
    bundle = _absolute(bundle)
    _directory(bundle.parent)
    script = Path(__file__).resolve()
    _require(not bundle.is_relative_to(source) and not os.path.lexists(bundle))
    _require(yolo is None or not bundle.is_relative_to(yolo))
    if script.parent.name == "audit":
        _require(not bundle.is_relative_to(script.parents[1]))
    with _stage("preflight"):
        approved = _inventory(source, model=model, full_only=full_only, yolo_source=yolo)
        _require(_report(approved)["manifest_sha256"] == expected_manifest_sha256, "sha256")
    bundle.mkdir(mode=0o700)
    data = _inventory(source, target=_directory(bundle), model=model, full_only=full_only,
                      yolo_source=yolo)
    with _stage("copy"):
        _require(data == approved, "changed")
    with (bundle / MANIFEST).open("xb") as stream:
        stream.write(_encode(data))
    return verify(bundle, expected_manifest_sha256=expected_manifest_sha256)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default diagnostics may echo paths or malformed pins.
        self.exit(2, '{"ok":false,"stage":"arguments","reason":"invalid"}\n')


def main(argv=None):
    parser = _Parser(prog="pod_standalone_models", description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("preview", "assemble", "verify"):
        cmd = commands.add_parser(action, allow_abbrev=False)
        if action != "verify":
            cmd.add_argument("--source", required=True)
            cmd.add_argument("--model", choices=("both", "vit", "caformer"), default="both")
            detectors = cmd.add_mutually_exclusive_group()
            detectors.add_argument("--full-only", action="store_true")
            detectors.add_argument("--yolo-source")
        if action != "preview":
            cmd.add_argument("--bundle", required=True)
            cmd.add_argument("--expected-manifest-sha256", required=True)
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    run = {"preview": preview, "assemble": assemble, "verify": verify}[action]
    try:
        print(json.dumps(run(**args), sort_keys=True))
    except ERRORS as exc:
        print(json.dumps(dict(ok=False, error=type(exc).__name__,
                              stage=getattr(exc, "model_stage", action),
                              reason=getattr(exc, "model_reason", "refused"))))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline tenant delivery: uint32 BE length, canonical manifest, raw files, EOF.

Use private immutable operator staging (no concurrent writers). The check
argument is the output directory of pod_tenant_check_bundle.build. Approve
the plan digest independently. The trusted receiver runs alone on Linux in
the main thread, with a new absolute destination under a trusted parent.
Failure reserves the destination; only a successful return permits handoff.
No code from any of the three inputs is imported or run.
"""

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import sys
import time


BLOCK = 65536
LIMIT = 4_500_000_000
RESERVE_BYTES = 16 << 30
RESERVE_INODES = 1024
SCHEMA = "pod-tenant-delivery-v1"
CHECK = ("pod_cuda_image.py", "pod_cuda_linux.lock", "pod_standalone_bundle.py",
         "pod_standalone_models.py", "pod_tenant_install.py", "remote_package.py")
CODE = "root/standalone/"
MODELS = "root/models/"
AUDIT = "check/audit/"
CA = "animetimm/caformer_b36.dbv4-full"
CACHE = ".cache/huggingface/download/config.json.metadata"
YOLO = {"person": "person_yolov8s-seg.pt", "face": "face_yolov9c.pt"}


def _require(ok):
    if not ok:
        raise ValueError("delivery refused")


def _pin(value):
    _require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value))
    return value


def _remaining(deadline):
    _require(type(deadline) in (float, int) and math.isfinite(deadline))
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError
    return left


def _encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _record(files):
    return "".join(f"{files[AUDIT + name][1]}  audit/{name}\n" for name in CHECK).encode("ascii")


def _model_names(taggers, detectors):
    _require(isinstance(taggers, dict) and taggers and taggers.keys() <= {"vit", CA})
    _require(isinstance(detectors, dict) and (not detectors or detectors.keys() == YOLO.keys()))
    names = set()
    for key, item in taggers.items():
        _require(isinstance(item, dict) and item.keys() ==
                 {"weights", "weights_sha256", "labels_sha256", "revision"} and item.get("weights") in
                 ("model.safetensors", "pytorch_model.bin"))
        prefix = "wd/" + key + "/"
        names.update(prefix + n for n in (item["weights"], "selected_tags.csv", "config.json"))
        if key == CA:
            names.update((prefix + "tagger-source.json", prefix + "preprocess.json"))
        if item.get("revision") is not None:
            _require(re.fullmatch("[0-9a-f]{40}", item["revision"]))
            names.add(prefix + CACHE)
    if detectors:
        names.update("yolo/" + n for n in YOLO.values())
    return names


def _manifest(raw, expected, pins):
    _require(0 < len(raw) <= BLOCK and sha256(raw).hexdigest() == _pin(expected))
    data = json.loads(raw.decode("ascii"))
    _require(isinstance(data, dict) and _encode(data) == raw
             and data.keys() == {"schema", "pins", "files"} and data["schema"] == SCHEMA
             and data["pins"] == [_pin(p) for p in pins])
    files = data["files"]
    _require(isinstance(files, dict) and 0 < len(files) <= 512)
    size = 4 + len(raw)
    for path, entry in files.items():
        _require(isinstance(entry, list) and len(entry) == 2)
        length, digest = entry
        _require(type(length) is int and length > 0)
        _pin(digest)
        size += length
        _require(size <= LIMIT)
        _require(len(path) <= 255 and all(part == ".cache" or re.fullmatch(
            r"[A-Za-z0-9_][A-Za-z0-9_.+-]*", part) for part in path.split("/")))
        if path.startswith(AUDIT):
            _require(path[len(AUDIT):] in CHECK and length <= 2 << 20)
        elif path.startswith(CODE):
            _require(re.fullmatch(r"standalone\.json|requirements-cuda\.lock|"
                                  r"app/(?:\w+/)?\w+\.py|wheels/[\w.+-]+\.whl", path[len(CODE):]))
        else:
            _require(path.startswith(MODELS))
            name = path[len(MODELS):]
            _require(name == "models.json" or name in {"yolo/" + n for n in YOLO.values()}
                     or any(name.startswith("wd/" + key + "/") and
                            name[len("wd/" + key + "/"):] in
                            ("model.safetensors", "pytorch_model.bin", "selected_tags.csv",
                             "config.json", "preprocess.json", "tagger-source.json", CACHE)
                            for key in ("vit", CA)))
    _require(all(AUDIT + name in files for name in CHECK)
             and sha256(_record(files)).hexdigest() == pins[2])
    for path, pin in zip((CODE + "standalone.json", MODELS + "models.json"), pins):
        _require(path in files and files[path][1] == pin and files[path][0] <= BLOCK)
    _require(CODE + "requirements-cuda.lock" in files and all(
        any(path.startswith(prefix) for path in files)
        for prefix in (CODE + "app/", CODE + "wheels/", MODELS + "wd/")))
    return files, dict(schema=SCHEMA, manifest_sha256=expected, files=len(files),
                       wire_bytes=size, standalone_sha256=pins[0],
                       models_sha256=pins[1], check_sha256=pins[2])


def _write(out, block, deadline):
    view = memoryview(block)
    while view:
        _remaining(deadline)
        count = out.write(view)
        _require(type(count) is int and 0 < count <= len(view))
        view = view[count:]


def _copy(stream, length, deadline, out=None):
    digest = sha256()
    while length:
        _remaining(deadline)
        block = stream.read(min(BLOCK, length))
        _require(isinstance(block, bytes) and 0 < len(block) <= min(BLOCK, length))
        digest.update(block)
        if out is not None:
            _write(out, block, deadline)
        length -= len(block)
        del block
    _remaining(deadline)
    return digest.hexdigest()


def _source(path, deadline, *, limit, out=None, capture=False, identity=None):
    from audit import pod_standalone_models as models

    before = models._pin(path)
    _require(before[2] <= limit and (identity is None or identity == before))
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags | getattr(os, "O_NONBLOCK", 0)), "rb", 0) as stream:
        opened = models._identity(os.fstat(stream.fileno()))
        _require(opened[:-1] == before[:-1] and models._pin(path) == before)
        if capture:
            _require(limit <= BLOCK)
            raw = stream.read(before[2])
            _require(len(raw) == before[2])
            digest = sha256(raw).hexdigest()
        else:
            raw = None
            digest = _copy(stream, before[2], deadline, out)
        _require(stream.read(1) == b"" and models._identity(os.fstat(stream.fileno())) == opened
                 and models._pin(path) == before)
    return [before[2], digest], raw, before


def _prepare(standalone, models, check, pins, deadline):
    # Only the operator uses the trusted checkout's policy and lock.
    from audit import pod_standalone_bundle as code, pod_standalone_models as weights
    from audit import pod_tenant_check_bundle as checker

    _remaining(deadline)
    for pin in pins:
        _pin(pin)
    roots = [weights._directory(checker._parents(p)) for p in (standalone, models, check)]
    bundle, model, stage = roots
    _require(all(not a.is_relative_to(b) for i, a in enumerate(roots)
                 for j, b in enumerate(roots) if i != j))
    _require(CHECK == checker.FILES)
    wheels, requirements = code._policy()
    wheel_names = {"wheels/" + w["file"]: w["sha256"] for w in wheels.values()}
    code_names = {code.MANIFEST, code.REQUIREMENTS, *wheel_names,
                  *("app/" + name for name in code.SOURCES)}
    info, raw, _ = _source(model / weights.MANIFEST, deadline, limit=BLOCK, capture=True)
    _require(info[1] == pins[1])
    meta = json.loads(raw)
    names = _model_names(meta["taggers"], meta["detectors"])
    _require(meta.keys() == {"schema", "taggers", "detectors", "files"}
             and meta["schema"] == "pod-standalone-models-v1"
             and meta["files"].keys() == names and weights._encode(meta) == raw)
    model_names = {weights.MANIFEST, *names}
    check_names = {"check/audit/" + name for name in CHECK}
    trees = ((bundle, code_names), (model, model_names | {"yolo"}),
             (stage, check_names | {"check.sha256"}))

    def exact_inputs():
        for folder, allowed in trees:
            weights._exact(folder, allowed)
        # A leaf directory in _exact has no child inventory when full-only.
        missing = set(YOLO.values()) if meta["detectors"] else set()
        with os.scandir(weights._directory(model / "yolo")) as entries:
            for entry in entries:
                _require(entry.name in missing)
                missing.remove(entry.name)
                weights._pin(model / "yolo" / entry.name)
        _require(not missing)

    exact_inputs()
    paths = {CODE + n: bundle / n for n in code_names}
    paths.update({MODELS + n: model / n for n in model_names})
    paths.update({n: stage / n for n in check_names})
    files, identities = {}, {}
    left = LIMIT
    for name in sorted(paths):
        cap = 2 << 20 if name.startswith(AUDIT) else LIMIT
        if name in (CODE + code.MANIFEST, MODELS + weights.MANIFEST):
            cap = BLOCK
        files[name], _, identities[name] = _source(paths[name], deadline, limit=min(cap, left))
        left -= files[name][0]

    def facts(prefix, names):
        return {n: dict(bytes=files[prefix + n][0], sha256=files[prefix + n][1]) for n in names}

    sources = facts(CODE + "app/", code.SOURCES)
    _require(sha256(code._manifest(sources, wheels, requirements)).hexdigest() == pins[0]
             and files[CODE + code.REQUIREMENTS][1] == sha256(requirements).hexdigest()
             and all(files[CODE + n][1] == pin for n, pin in wheel_names.items()))
    _require(_encode(facts(MODELS, names)) == _encode(meta["files"]))
    for key, tagger in meta["taggers"].items():
        prefix = MODELS + "wd/" + key + "/"
        _require(tagger["weights_sha256"] == files[prefix + tagger["weights"]][1]
                 and tagger["labels_sha256"] == files[prefix + "selected_tags.csv"][1])
        if tagger["revision"] is not None:
            revision = (tagger["revision"] + "\n").encode("ascii")
            _require(files[prefix + CACHE] == [len(revision), sha256(revision).hexdigest()])
        if key == CA:
            _require(all(files[prefix + n][1] == pin for n, pin in weights.CA_PINS.items()))
    for role, detector in meta["detectors"].items():
        name = YOLO[role]
        _require(detector == dict(model_path=name, model_sha256=files[MODELS + "yolo/" + name][1]))
    _, record, _ = _source(stage / "check.sha256", deadline, limit=BLOCK, capture=True)
    _require(record == _record(files))
    exact_inputs()
    raw = _encode(dict(schema=SCHEMA, pins=pins, files=files))
    _remaining(deadline)
    return raw, paths, identities


def plan(standalone, models, check, *, standalone_sha256, models_sha256, check_sha256, deadline):
    """Hash actual inputs without creating a copy. Deadline is absolute monotonic time."""
    pins = (standalone_sha256, models_sha256, check_sha256)
    raw, _, _ = _prepare(standalone, models, check, pins, deadline)
    return _manifest(raw, sha256(raw).hexdigest(), pins)[1]


def write(stream, standalone, models, check, *, standalone_sha256, models_sha256,
          check_sha256, expected_manifest_sha256, deadline):
    """Revalidate before emitting anything. Caller must bound blocking sink I/O."""
    pins = (standalone_sha256, models_sha256, check_sha256)
    _pin(expected_manifest_sha256)
    raw, paths, identities = _prepare(standalone, models, check, pins, deadline)
    files, report = _manifest(raw, expected_manifest_sha256, pins)
    _write(stream, len(raw).to_bytes(4, "big"), deadline)
    _write(stream, raw, deadline)
    for name, entry in files.items():
        actual, _, _ = _source(paths[name], deadline, limit=entry[0], out=stream,
                               identity=identities[name])
        _require(actual == entry)
    _remaining(deadline)
    return report


def _host(destination):
    _require(sys.platform == "linux" and 0 < os.getuid() == os.geteuid()
             and 0 < os.getgid() == os.getegid() and 0 not in os.getgroups())
    caps = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text(
        encoding="ascii", errors="replace").splitlines() if line.startswith("Cap"))
    _require(all(int(caps[key], 16) == 0 for key in ("CapEff", "CapPrm", "CapAmb")))
    for parent in reversed(destination.parents):
        info = parent.lstat()
        _require(stat.S_ISDIR(info.st_mode) and info.st_uid in (0, os.getuid())
                 and not info.st_mode & 0o022)


def _read(stream, length, deadline):
    buf = bytearray()
    while len(buf) < length:
        _remaining(deadline)
        chunk = stream.read(length - len(buf))
        _require(isinstance(chunk, bytes) and 0 < len(chunk) <= length - len(buf))
        buf.extend(chunk)
    return buf


def _layout(dest, dirs, files, deadline):
    expected = {folder: set() for folder in dirs}
    for path in dirs - {dest}:
        expected[path.parent].add(path.name)
    for name in files:
        path = dest / name
        expected[path.parent].add(path.name)
    for folder, missing in expected.items():
        _remaining(deadline)
        info = folder.lstat()
        readonly = folder != dest / "root" and folder.is_relative_to(dest / "root")
        _require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
                 and stat.S_IMODE(info.st_mode) == (0o500 if readonly else 0o700))
        with os.scandir(folder) as entries:
            for entry in entries:
                _require(entry.name in missing)
                missing.remove(entry.name)
                path = folder / entry.name
                if path not in dirs:
                    info = entry.stat(follow_symlinks=False)
                    _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                             and info.st_uid == os.getuid()
                             and stat.S_IMODE(info.st_mode) == (0o400 if readonly else 0o600)
                             and info.st_size == files[path.relative_to(dest).as_posix()][0])
        _require(not missing)


def _space(folder, files=None, directories=0):
    fs = os.statvfs(folder)
    _require(fs.f_frsize > 0 and fs.f_bsize > 0)
    block = max(fs.f_frsize, fs.f_bsize)
    # install() claims root/.install before its first space check. Budget
    # its inode, directory block and possible growth of root on both passes.
    needed = RESERVE_BYTES + 2 * block
    inodes = RESERVE_INODES + 1
    if files is not None:
        # Round each file separately. Include new directories and allow one
        # extra directory block per entry, including the slot in its parent.
        inodes += directories + len(files)
        needed += (2 * directories + len(files)) * block
        needed += sum((size + block - 1) // block * block for size, _ in files.values())
    _require(fs.f_bavail * fs.f_frsize >= needed and fs.f_favail >= inodes)


def _receive(stream, dest, pins, expected, deadline):
    length = int.from_bytes(_read(stream, 4, deadline), "big")
    _require(0 < length <= BLOCK)
    files, report = _manifest(_read(stream, length, deadline), expected, pins)
    dirs = {dest, dest / "root/models/yolo"}
    for name in files:
        dirs.update(dest / part for part in Path(name).parents)
    ordered = sorted(dirs, key=lambda p: len(p.parts))
    _space(dest.parent, files, len(dirs))
    for folder in ordered:
        _remaining(deadline)
        folder.mkdir(mode=0o700)
        folder.chmod(0o700)
    for name, (size, digest) in files.items():
        _remaining(deadline)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        with os.fdopen(os.open(dest / name, flags, 0o600), "wb", 0) as out:
            _require(_copy(stream, size, deadline, out) == digest)
            os.fchmod(out.fileno(), 0o600 if name.startswith(AUDIT) else 0o400)
    _require(stream.read(1) == b"")
    for folder in reversed(ordered):
        if folder != dest / "root" and folder.is_relative_to(dest / "root"):
            folder.chmod(0o500)
    _layout(dest, dirs, files, deadline)
    _space(dest)
    _remaining(deadline)
    return report


def receive(stream, destination, *, standalone_sha256, models_sha256, check_sha256,
            expected_manifest_sha256, deadline):
    """Receive into a fresh slot. Requires exclusive use of SIGALRM/ITIMER_REAL."""
    raw = os.fspath(destination)
    _require(len(raw) <= 1019 and re.fullmatch(r"(/[A-Za-z0-9_][A-Za-z0-9_.-]*)+", raw))
    dest = Path(raw)
    pins = (standalone_sha256, models_sha256, check_sha256)
    _pin(expected_manifest_sha256)
    _remaining(deadline)
    _require(sys.platform == "linux")

    def expired(*_):
        raise TimeoutError

    # Query without changing the thread mask. Never take over another timer.
    _require(signal.SIGALRM not in signal.pthread_sigmask(signal.SIG_BLOCK, set())
             and signal.getitimer(signal.ITIMER_REAL) == (0, 0)
             and signal.SIGALRM not in signal.sigpending())
    previous = signal.getsignal(signal.SIGALRM)
    _require(previous is not None)
    signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, _remaining(deadline))
        _host(dest)
        return _receive(stream, dest, pins, expected_manifest_sha256, deadline)
    finally:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0)
        finally:
            signal.signal(signal.SIGALRM, previous)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=["plan"])
    for name in ("standalone", "models", "check"):
        parser.add_argument("--" + name, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--seconds", type=int, default=3600)
    args = vars(parser.parse_args(argv))
    args.pop("action")
    try:
        deadline = time.monotonic() + args.pop("seconds")
        result = plan(**args, deadline=deadline)
    except Exception:
        parser.exit(1, "delivery refused\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

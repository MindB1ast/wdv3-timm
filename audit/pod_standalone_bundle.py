"""Prepare or verify an offline CPython 3.11/cu126 source distribution."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import sys
import tempfile

from audit import pod_cuda_image as cuda
from audit.remote_package import _checked_path, copy_entry, regular


ENTRY = "wdv3_server/standalone.py"
SERIES_ENTRY = "wdv3_server/tenant_series.py"
SOURCES = tuple(sorted(set(cuda.ALLOWLIST) | {ENTRY, SERIES_ENTRY}))
MANIFEST = "standalone.json"
REQUIREMENTS = cuda.REQUIREMENTS_NAME
TARGET = {"schema": "pod-standalone-v1", "python": "3.11", "cuda": "12.6",
          "platform": "linux-x86_64", "entry": "wdv3_server.standalone",
          "series_entry": "wdv3_server.tenant_series"}


def _policy():
    regular(cuda.REPO_ROOT / "audit" / cuda.LOCK_NAME)
    pins = cuda._pins(TARGET["python"])
    if pins.get("torchvision", {}).get("version") != "0.22.1+cu126":
        raise ValueError("unexpected torchvision version")
    lines = []
    for dist, pin in sorted(pins.items()):
        version = pin["version"]
        prefix = f"{dist.replace('-', '_')}-{version}-"
        filename = pin["file"]
        if (not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", dist)
                or not re.fullmatch(r"[0-9][a-z0-9.+]*", version)
                or not filename.lower().startswith(prefix)
                or not re.fullmatch(r"[A-Za-z0-9_.+-]+\.whl", filename)):
            raise ValueError("invalid wheel requirement")
        lines.append(f"{dist}=={version} --hash=sha256:{pin['sha256']}\n")
    return pins, "".join(lines).encode("ascii")


def _exact_tree(directory, names):
    """Check all directories too; never descend through an unapproved name."""
    directory, info = _checked_path(directory)
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("directory required")
    children = {}
    for name in names:
        head, _, tail = name.partition("/")
        children.setdefault(head, []).append(tail)
    if {p.name for p in directory.iterdir()} != children.keys():
        raise ValueError("unexpected or missing bundle entries")
    for name, tails in children.items():
        if tails == [""]:
            regular(directory / name)
        else:
            _exact_tree(directory / name, tails)


def _manifest(files, pins, requirements):
    data = dict(TARGET, sources=files, wheels=pins,
                requirements_sha256=hashlib.sha256(requirements).hexdigest())
    return (json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode()


def verify(bundle, *, expected_manifest_sha256):
    if not re.fullmatch("[0-9a-f]{64}", expected_manifest_sha256 or ""):
        raise ValueError("independent manifest SHA-256 required")
    bundle = Path(bundle)
    pins, requirements = _policy()
    _exact_tree(bundle, [MANIFEST, REQUIREMENTS, *(f"app/{p}" for p in SOURCES),
                         *(f"wheels/{p['file']}" for p in pins.values())])
    manifest = bundle / MANIFEST
    if cuda._sha256_file(manifest) != expected_manifest_sha256:
        raise ValueError("manifest SHA-256 mismatch")
    if cuda._sha256_file(bundle / REQUIREMENTS) != hashlib.sha256(requirements).hexdigest():
        raise ValueError("requirements differ from lock")
    files = {}
    for name in SOURCES:
        path = bundle / "app" / name
        size = path.stat().st_size
        if not size:
            raise ValueError("empty module")
        files[name] = {"sha256": cuda._sha256_file(path), "bytes": size}
    # Never use paths, requirement text or version claims from the supplied manifest.
    if hashlib.sha256(_manifest(files, pins, requirements)).hexdigest() != expected_manifest_sha256:
        raise ValueError("source or policy mismatch")
    cuda._select_wheels(bundle / "wheels", TARGET["python"], pins)
    return dict(TARGET, ok=True, manifest_sha256=expected_manifest_sha256,
                files=len(files), wheels=len(pins))


def assemble(bundle, wheels, *, expected_manifest_sha256=None):
    bundle = Path(bundle).absolute()
    _checked_path(bundle.parent)
    wheels, _ = _checked_path(wheels)
    if os.path.lexists(bundle) or bundle.is_relative_to(wheels):
        raise ValueError("new destination outside wheelhouse required")
    pins, requirements = _policy()
    _exact_tree(wheels, [p["file"] for p in pins.values()])
    stage = Path(tempfile.mkdtemp(dir=bundle.parent, prefix=".standalone-"))
    try:
        files = {name: copy_entry(cuda.REPO_ROOT / name, stage / "app" / name)
                 for name in SOURCES}
        for pin in pins.values():
            name = pin["file"]
            copy_entry(wheels / name, stage / "wheels" / name, pin["sha256"])
        (stage / REQUIREMENTS).write_bytes(requirements)
        manifest = _manifest(files, pins, requirements)
        (stage / MANIFEST).write_bytes(manifest)
        if expected_manifest_sha256 is None:
            expected_manifest_sha256 = hashlib.sha256(manifest).hexdigest()
        result = verify(stage, expected_manifest_sha256=expected_manifest_sha256)
        stage.rename(bundle)
        return result
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def check_runtime():
    """Check the target only, after admission and offline install."""
    if (sys.platform != "linux" or platform.machine() != "x86_64"
            or sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 11)
            or os.geteuid() == 0 or sys.prefix == sys.base_prefix):
        raise ValueError("non-root Linux x86_64 CPython 3.11 venv required")
    from importlib.metadata import distributions

    installed = {}
    for item in distributions():
        name = re.sub(r"[-_.]+", "-", item.name.lower())
        if name in installed:
            raise ValueError("duplicate distribution")
        installed[name] = item.version
    pins, _ = _policy()
    installed.pop("pip", None)
    if installed != {name: pin["version"] for name, pin in pins.items()}:
        raise ValueError("installed distributions differ from lock")
    import torch

    if (torch.version.cuda != TARGET["cuda"] or not torch.cuda.is_available()
            or not torch.ones(1, device="cuda").is_cuda):
        raise ValueError("CUDA 12.6 runtime required")
    torch.cuda.synchronize()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("assemble", "verify"):
        command = commands.add_parser(action)
        command.add_argument("--bundle", required=True)
        command.add_argument("--expected-manifest-sha256", required=action == "verify")
        if action == "assemble":
            command.add_argument("--wheels", required=True)
        else:
            command.add_argument("--runtime", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.action == "assemble":
            result = assemble(args.bundle, args.wheels,
                              expected_manifest_sha256=args.expected_manifest_sha256)
        else:
            result = verify(args.bundle, expected_manifest_sha256=args.expected_manifest_sha256)
            if args.runtime:
                check_runtime()
                result["runtime_checked"] = True
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": type(exc).__name__}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Extract a portable offline Python/cu126 pack from a pinned standalone release."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from audit import pod_standalone_bundle as standalone
from audit.remote_package import _checked_path, canonical, copy_entry, regular


INSTALLER = Path(__file__).with_name("pod_python_install.py")
SCHEMA = "wdv3-python-cu126-v1"


def _dependencies(release, expected):
    with regular(release / standalone.MANIFEST).open("rb") as stream:
        raw = stream.read(1024 * 1024)
        if stream.read(1) or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("standalone.json SHA-256 mismatch or oversized manifest")
    # Reconstruct the dependency section from the reviewed local CUDA pins.
    # No release-provided paths or application code are used.
    pins, lock = standalone._policy()
    if len(pins) != 72 or pins.get("torch", {}).get("version") != "2.7.1+cu126":
        raise ValueError("expected 72 wheels including torch 2.7.1+cu126")
    data = json.loads(raw)
    if not isinstance(data, dict) or raw != standalone._manifest(data.get("sources"), pins, lock):
        raise ValueError("release does not match CUDA policy")
    wheels = {pin["file"]: pin["sha256"] for pin in pins.values()}
    if len(wheels) != len(pins):
        raise ValueError("duplicate wheel filename")
    standalone._exact_tree(release / "wheels", wheels)
    return {standalone.REQUIREMENTS: data["requirements_sha256"],
            **{f"wheels/{name}": digest for name, digest in wheels.items()}}


def pack(release, release_sha256, runtime, runtime_sha256, output):
    for digest in (release_sha256, runtime_sha256):
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("lowercase SHA-256 required")
    release, _ = _checked_path(release)
    output = Path(output).absolute()
    parent, _ = _checked_path(output.parent)
    if output.name in ("", "..") or ":" in output.name or parent.resolve().is_relative_to(release.resolve()):
        raise ValueError("new output directory outside release required")
    dependencies = _dependencies(release, release_sha256)
    output.mkdir(mode=0o700)
    try:
        entries = {"install.py": copy_entry(INSTALLER, output / "install.py"),
                   "python.tar.gz": copy_entry(runtime, output / "python.tar.gz", runtime_sha256)}
        for name, expected in dependencies.items():
            entries[name] = copy_entry(release / name, output / name, expected)
        files = {name: entry["sha256"] for name, entry in entries.items()}
        manifest = canonical(dict(schema=SCHEMA, release_sha256=release_sha256, files=files)) + b"\n"
        with (output / "manifest.json").open("xb") as stream:
            stream.write(manifest)
    except BaseException:
        shutil.rmtree(output)
        raise
    return dict(ok=True, manifest_sha256=hashlib.sha256(manifest).hexdigest(),
                install_sha256=files["install.py"], wheels=len(dependencies) - 1,
                files=len(files) + 1, bytes=len(manifest) + sum(e["bytes"] for e in entries.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "release-sha256", "runtime", "runtime-sha256", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(pack(**vars(args)), sort_keys=True))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

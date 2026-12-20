"""Prepare a relay image record from an admitted context and a pinned local image."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import tempfile
import time

from . import pod_cuda_image as build


_DOCKER = ("/usr/bin/docker", "--host=unix:///var/run/docker.sock")
_RUNTIME = ("lifecycle", "lifecycle_cuda", "cuda_service")
_NAME = "cuda-image.json"
_LABEL = "wdv3.cuda-image-probe"
_OWNER_FORMAT = ('{{.Id}} {{.Name}} {{.Image}} {{index .Config.Labels "wdv3.cuda-image-probe"}} '
                 '{{.Path}}')
_PYTHON = "/usr/local/bin/python3"
_CLEANUP_SECONDS = 6

# Isolated stdlib only. The arguments after -c are the repository's fixed
# allowlist, never paths from the manifest, the operator or the image.
_PROBE = """\
import hashlib, os, stat, sys
root = "/app"
def fail(*args):
    raise SystemExit(1)
if not stat.S_ISDIR(os.lstat(root).st_mode):
    fail()
files = set()
for base, dirs, names in os.walk(root, onerror=fail):
    for name in dirs:
        if not stat.S_ISDIR(os.lstat(os.path.join(base, name)).st_mode):
            fail()
    for name in names:
        path = os.path.join(base, name)
        if not stat.S_ISREG(os.lstat(path).st_mode):
            fail()
        files.add(os.path.relpath(path, root).replace(os.sep, "/"))
if files != set(sys.argv[1:]):
    fail()
for name in sys.argv[1:]:
    with open(os.path.join(root, name), "rb") as stream:
        print(hashlib.file_digest(stream, "sha256").hexdigest())
"""


def _cleanup_probe(name, owner, ref, options):
    """Only remove an inspected, uniquely marked probe by its full ID."""
    end = time.monotonic() + _CLEANUP_SECONDS

    def call(*args):
        left = end - time.monotonic()
        if left <= 0:
            raise TimeoutError
        return subprocess.run([*_DOCKER, "container", *args],
                              **dict(options, timeout=left)).stdout

    proof = call("inspect", "--format", _OWNER_FORMAT, name)
    cid = proof.partition(b" ")[0]
    if (not re.fullmatch(rb"[0-9a-f]{64}", cid)
            or proof != cid + f" /{name} {ref} {owner} {_PYTHON}\n".encode("ascii")):
        return False
    identity = cid.decode("ascii")
    if call("rm", "--force", identity) != cid + b"\n":
        return False
    remaining = call("ls", "--all", "--no-trunc", "--filter", "id=" + identity, "--format", "{{.ID}}")
    return remaining == b"" and time.monotonic() < end


def _measure(image):
    if type(image) is not str or not re.fullmatch("[0-9a-f]{64}", image):
        raise build.BuildRefusal("a full approved lowercase image ID is required")
    ref = "sha256:" + image
    options = dict(stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                   env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"}, timeout=30, check=True)
    # Do not expose image Config.Env. Image-declared volumes would introduce
    # implicit writable mounts even without any -v arguments.
    inspect = subprocess.run(
        [*_DOCKER, "image", "inspect", "--format", "{{.Id}} {{json .Config.Volumes}}", ref],
        **options)
    if inspect.stdout not in ((ref + " null\n").encode(), (ref + " {}\n").encode()):
        raise build.BuildRefusal("local image ID or volumes mismatch")
    name = "wdv3-probe-" + secrets.token_hex(16)
    owner = secrets.token_hex(32)
    try:
        probe = subprocess.run(
            [*_DOCKER, "run", "--rm", "--name=" + name, f"--label={_LABEL}={owner}",
             "--pull=never", "--network=none", "--read-only",
             "--user=10001:10001", "--runtime=runc", "--cap-drop=ALL",
             "--security-opt=no-new-privileges", "--no-healthcheck", "--pids-limit=16",
             "--entrypoint=" + _PYTHON, ref, "-I", "-S", "-B", "-c", _PROBE,
             *build.ALLOWLIST], **options)
    except BaseException as error:
        # A dead Docker client says nothing about the lifetime of the container.
        # Even a failed inspect can race a delayed create or automatic removal.
        try:
            removed = _cleanup_probe(name, owner, ref, options)
        except BaseException:
            removed = False
        cleanup = "removed" if removed else "unknown"
        error.probe_status = dict(probe=name, outcome="unknown", cleanup=cleanup)
        error.add_note(f"{name}: probe outcome unknown; cleanup={cleanup}")
        raise
    lines = probe.stdout.split(b"\n")
    if (len(lines) != len(build.ALLOWLIST) + 1 or lines[-1] != b""
            or any(not re.fullmatch(rb"[0-9a-f]{64}", line) for line in lines[:-1])):
        raise build.BuildRefusal("invalid image probe output")
    return dict(zip(build.ALLOWLIST, (line.decode("ascii") for line in lines[:-1]), strict=True))


def _context_hashes(context, pin):
    manifest = json.loads((context / build.MANIFEST_NAME).read_bytes())
    if build._manifest_digest(manifest) != pin:
        raise build.BuildRefusal("manifest changed after admission")
    hashes = {}
    for name in build.ALLOWLIST:
        path = context / "app" / name
        if not path.is_file() or path.resolve(strict=True) != path:
            raise build.BuildRefusal("application path changed after admission")
        hashes[name] = build._sha256_file(path)
        if hashes[name] != manifest["files"][name]["sha256"]:
            raise build.BuildRefusal("application bytes changed after admission")
    return hashes


def _publish(target, body):
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".cuda-image-")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(body)
            out.flush()
            os.fsync(out.fileno())
        os.link(tmp, target)  # Atomic no-replace, even if a concurrent writer won.
    finally:
        os.unlink(tmp)


def prepare(context, *, wheelhouse, debs_dir, expected_manifest_sha256,
            expected_deb_sums_sha256, approved_image, output_dir):
    """Write only cuda-image.json. Return the separate operator report."""
    for pin in (expected_manifest_sha256, expected_deb_sums_sha256):
        if type(pin) is not str or not re.fullmatch("[0-9a-f]{64}", pin):
            raise build.BuildRefusal("both independent context pins are required")
    if wheelhouse is None or debs_dir is None:
        raise build.BuildRefusal("both external directories are required")
    context, wheels, debs, output = (Path(p).resolve(strict=True)
                                     for p in (context, wheelhouse, debs_dir, output_dir))
    target = output / _NAME
    if (not output.is_dir() or os.path.lexists(target)
            or any(output.is_relative_to(p) for p in (context, wheels, debs, Path("/etc/wdv3")))):
        raise build.BuildRefusal("use a separate staging directory without cuda-image.json")
    checked = build.verify_context(context, wheelhouse=wheels, debs_dir=debs,
                                   expected_manifest_sha256=expected_manifest_sha256,
                                   expected_deb_sums_sha256=expected_deb_sums_sha256, tree_only=False)
    if (not all(checked.get(k) is True for k in ("ok", "admission", "wheels_checked", "debs_checked"))
            or checked["manifest_sha256"] != expected_manifest_sha256):
        raise build.BuildRefusal("full build admission required")
    expected = _context_hashes(context, expected_manifest_sha256)
    measured = _measure(approved_image)
    if measured != expected or measured != _context_hashes(context, expected_manifest_sha256):
        raise build.BuildRefusal("image and admitted application differ")
    code = {name: measured[f"wdv3_server/{name}.py"] for name in _RUNTIME}
    record = dict(image=approved_image, code=code)
    body = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
    _publish(target, body)
    return dict(ok=True, image=approved_image, manifest_sha256=expected_manifest_sha256,
                deb_sums_sha256=expected_deb_sums_sha256, files_checked=len(measured),
                record_sha256=hashlib.sha256(body).hexdigest())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--context", required=True)
    parser.add_argument("--wheels", dest="wheelhouse", required=True)
    parser.add_argument("--debs", dest="debs_dir", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--expected-deb-sums-sha256", required=True)
    parser.add_argument("--approved-image", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        report = prepare(**vars(args))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, KeyboardInterrupt) as error:
        print(json.dumps(dict(ok=False, error=type(error).__name__, **getattr(error, "probe_status", {}))))
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    def _cancel(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _cancel)
    raise SystemExit(main())

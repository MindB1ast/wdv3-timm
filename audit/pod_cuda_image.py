"""Assemble and verify the isolated CUDA build context. No Docker, no network.

The context is a staging directory published only after
``verify_context`` passes on the staging tree itself: ``app/`` holds
exactly the explicit allowlist below (paths preserved from the
repository root, so ``wdv3_server``, ``Scripts``, the root-level
``comfy_*.py`` backend modules and the three ``manager/optimizer_*``
modules import exactly as in the tree -- ``Scripts.workflow_api``
``runtime_module()`` roots the dynamic backend package at the app
root), plus a hash-locked ``requirements-cuda.lock`` for offline
install, the copied ``Dockerfile.cuda`` and a manifest of everything.
Wheels are never copied into the context or the final image layers:
they stay in the external wheelhouse and are bind-mounted at build
time (BuildKit ``from=wheels``), recorded in the manifest by exact
filename and SHA-256. The native libraries are likewise bind-mounted
from a separately prepared, checksum-verified local ``.deb`` bundle
(``from=debs``); no build step uses the network.

There is exactly one complete offline recipe: CPython 3.11 + CUDA 12.6
from ``audit/pod_cuda_linux.lock`` (every wheel there carries an
independent expected SHA-256 -- PyPI file digests or the verified
cu126 torch/torchvision pins; self-measured hashes are refused).
CPython 3.12 is blocked outright, never silently re-pinned to a
different torch. Refusals are the point: a missing allowlisted module,
a missing/substituted wheel, a manifest whose file set is not exactly
the fixed ALLOWLIST, an external manifest-digest mismatch (coordinated
file+manifest substitution), or any tampered/missing/extra/secret-like
or weight file raises ``BuildRefusal`` and publishes nothing.

With no arguments, the image entrypoint waits for a stop signal without
starting the API. Explicit arguments go directly to
``python -m wdv3_server.cuda_service`` without a shell. That module is a
required allowlist member (assembly refuses if it is missing), and the
remaining pre-Linux-build gaps are documented in ``docs/pod-cuda-image.md``.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from audit.remote_package import COMFY, SCRIPTS, copy_entry

SCHEMA = "pod-cuda-build-context-v1"
DOCKERFILE_SOURCE = "wdv3_server/Dockerfile.cuda"
LOCK_NAME = "pod_cuda_linux.lock"
SUPPORTED_PYTHON = ("3.11",)
MANIFEST_NAME = "pod-cuda-manifest.json"
REQUIREMENTS_NAME = "requirements-cuda.lock"
DEBS_SUMS_NAME = "SHA256SUMS"
DEB_SUMS_PIN_NAME = "deb-sums.sha256"
# Required native groups by .deb filename prefix (any one prefix per
# group satisfies it). glib is libglib2.0-0 on bookworm and
# libglib2.0-0t64 on trixie-era bases; libglx0 is satisfied by the mesa
# provider. The full transitive closure must be in the bundle: offline
# dpkg configuration and apt-get check must both succeed at build time.
_DEB_REQUIRED_GROUPS = (
    ("libgl1_",),
    ("libglvnd0_",),
    ("libglx0_", "libglx-mesa0_"),
    ("libglib2.0-0_", "libglib2.0-0t64_"),
    ("libgomp1_",),
)

# Server-side wdv3_server modules for the inference path (tag/search apps,
# queue journal, uploads, prepare identity, archive streaming, replay
# reuse). CPU-only simulation/bench and all test modules are excluded.
WDV3_SERVER_FILES = (
    "__init__.py", "__main__.py", "app.py", "archive_semantics.py",
    "archive_stream.py", "contract.py", "cuda_preview.py", "cuda_service.py",
    "delivery.py",
    "inference.py", "inference_core.py", "inference_export.py",
    "journal.py", "lifecycle.py", "lifecycle_cuda.py", "manifest.py",
    "prepare.py", "receipts.py", "replay.py", "replay_projection.py",
    "report_preview.py", "report_preview_route.py",
    "resident_models.py", "runtime.py", "uploads.py",
)
# Only the optimizer contracts the compute core imports -- never the
# Manager server (api/catalog/grants) or any Manager data.
MANAGER_FILES = (
    "manager/optimizer_contract.py",
    "manager/optimizer_planner.py",
    "manager/optimizer_evaluation.py",
)
ALLOWLIST = tuple(sorted({
    *(f"wdv3_server/{name}" for name in WDV3_SERVER_FILES),
    *(f"Scripts/{name}.py" for name in SCRIPTS.split()),
    *(f"comfy_{name}.py" for name in COMFY.split()),
    *MANAGER_FILES,
}))
_SECRET_WORDS = ("secret", "token", "password", "credential")
_SECRET_SUFFIXES = {".pt", ".pth", ".safetensors", ".bin", ".sqlite",
                    ".sqlite3", ".key", ".pem"}
_HEX64 = re.compile(r"[0-9a-f]{64}")


class BuildRefusal(ValueError):
    """The context cannot be assembled or verified as specified."""


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_digest(manifest):
    canonical = json.dumps(manifest, sort_keys=True,
                           separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def _check_expected_digest(value):
    if value is not None and not _HEX64.fullmatch(value):
        raise BuildRefusal(f"expected manifest digest is not SHA-256 hex: {value!r}")


def _load_lock():
    """The single verified 3.11/cu126 lock; every wheel carries its SHA."""
    path = REPO_ROOT / "audit" / LOCK_NAME
    try:
        lock = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as error:
        raise BuildRefusal(f"cannot read wheel lock {path}: {error}") from error
    if (lock.get("schema") != "pod-cuda-linux-lock-v1"
            or lock.get("python") != "3.11" or lock.get("cuda") != "12.6"
            or not re.fullmatch(r"python:3\.11-slim@sha256:[0-9a-f]{64}", lock.get("base", ""))):
        raise BuildRefusal(f"unsupported or malformed lock in {path}")
    wheels = lock.get("wheels")
    if not isinstance(wheels, dict) or not wheels:
        raise BuildRefusal(f"empty wheel lock in {path}")
    pins = {}
    for pin, entry in wheels.items():
        dist, sep, version = pin.partition("==")
        dist = dist.lower().replace("_", "-")
        if (not sep or dist in pins or not isinstance(entry, list) or len(entry) != 2
                or not _HEX64.fullmatch(entry[1])
                or not entry[0].endswith(".whl")
                or not any(tag in entry[0] for tag in
                           ("-cp311-", "-py3-none-", "-py2.py3-none-any", "-abi3-"))):
            raise BuildRefusal(f"malformed wheel pin {pin!r} in {path}")
        pins[dist] = {"version": version, "sha256": entry[1], "file": entry[0]}
    if pins.get("torch", {}).get("version") != "2.7.1+cu126":
        raise BuildRefusal("lock must pin torch==2.7.1+cu126 exactly for the "
                           "CPython 3.11 path; no substitution is accepted")
    return lock, pins


def _pins(python_version):
    if python_version != "3.11":
        raise BuildRefusal(
            f"unsupported python {python_version!r}: the only complete "
            "offline recipe is CPython 3.11 + cu126 from "
            "audit/pod_cuda_linux.lock; CPython 3.12 stays blocked until "
            "a complete verified lock replaces it")
    return _load_lock()[1]


def _select_wheels(wheelhouse, python_version, expected=None):
    wheelhouse = Path(wheelhouse).resolve()
    pins = expected if expected is not None else _pins(python_version)
    selected = {}
    for dist in sorted(pins):
        pin = pins[dist]
        expected_sha = pin.get("sha256")
        if not expected_sha:
            raise BuildRefusal(
                f"unverified wheel pin for {dist}: no independent expected "
                "SHA-256 (self-measured hashes are refused)")
        if pin.get("file"):
            files = [wheelhouse / pin["file"]]
        else:
            prefix = f"{dist.replace('-', '_')}-{pin['version']}-".lower()
            files = [path for path in wheelhouse.iterdir()
                     if path.is_file() and not path.is_symlink()
                     and path.name.lower().startswith(prefix)
                     and path.name.endswith(".whl")]
        if len(files) != 1:
            raise BuildRefusal(
                f"expected exactly one wheel for {dist}=={pin['version']} "
                f"in {wheelhouse}, found {len(files)}")
        wheel = files[0]
        digest = _sha256_file(wheel)
        if digest != expected_sha:
            raise BuildRefusal(f"wheel SHA-256 mismatch for {dist}: {wheel.name}")
        selected[dist] = {"file": wheel.name, "version": pin["version"],
                          "sha256": digest, "bytes": wheel.stat().st_size}
    # The external wheelhouse is exactly the locked set: no extra files,
    # no subdirectories, no symlinks (it is bind-mounted into the build).
    actual = set()
    for path in wheelhouse.iterdir():
        if path.is_symlink() or not path.is_file():
            raise BuildRefusal(f"wheelhouse contains a non-file entry: {path.name}")
        actual.add(path.name)
    locked_files = {selection["file"] for selection in selected.values()}
    if actual != locked_files:
        raise BuildRefusal(
            f"wheelhouse is not exactly the locked wheels: "
            f"extra={sorted(actual - locked_files)} "
            f"missing={sorted(locked_files - actual)}")
    return selected


def _select_debs(debs_dir, expected_sums_sha256=None):
    """Verify the local .deb bundle against its own SHA256SUMS pins.

    The bundle is prepared separately on the Linux host from a Debian
    snapshot (see docs/pod-cuda-image.md); here it is only checked:
    exact file set, every hash against SHA256SUMS, the required native
    groups present, and (when given) the SHA256SUMS file digest itself
    against an independently pinned expected digest -- so swapping the
    bundle together with its SHA256SUMS is refused at input. Nothing is
    downloaded or installed.
    """
    debs_dir = Path(debs_dir).resolve()
    sums = debs_dir / DEBS_SUMS_NAME
    if not sums.is_file() or sums.is_symlink():
        raise BuildRefusal(f"missing deb bundle checksum file: {sums}")
    if expected_sums_sha256 is not None:
        if not _HEX64.fullmatch(expected_sums_sha256):
            raise BuildRefusal("expected deb sums digest is not SHA-256 hex")
        if _sha256_file(sums) != expected_sums_sha256:
            raise BuildRefusal(
                "deb bundle SHA256SUMS digest mismatch against the "
                "independently pinned expected digest")
    # Strict GNU sha256sum subset, identical in both phases: ASCII
    # hex64, exactly two spaces, then a safe .deb basename (no spaces,
    # glob/metachars, paths or empty lines; LF line endings only).
    # Debian package/version characters + ~ % are allowed. The image
    # build derives its install list with awk $2 from this same file
    # (whose digest is pinned), so the two parsers coincide by shape.
    try:
        text = sums.read_bytes().decode("ascii")
    except UnicodeDecodeError as error:
        raise BuildRefusal(f"SHA256SUMS is not ASCII: {error}") from error
    if not text.endswith("\n") or text.endswith("\n\n") or "\r" in text:
        raise BuildRefusal(
            "SHA256SUMS must be LF-terminated lines without blank lines")
    entries = {}
    for line in text[:-1].split("\n"):
        match = re.fullmatch(
            r"([0-9a-f]{64})  ([A-Za-z0-9][A-Za-z0-9+_.~%-]*\.deb)", line)
        if not match:
            raise BuildRefusal(
                "malformed SHA256SUMS line (hex64 + exactly two spaces "
                f"+ safe .deb basename required): {line!r}")
        digest, filename = match.group(1), match.group(2)
        if filename in entries:
            raise BuildRefusal(f"duplicate deb entry in SHA256SUMS: {filename}")
        entries[filename] = digest
    if not entries:
        raise BuildRefusal("empty deb bundle")
    actual = set()
    for path in debs_dir.iterdir():
        if path.is_symlink() or not path.is_file():
            raise BuildRefusal(f"deb bundle contains a non-file entry: {path.name}")
        actual.add(path.name)
    expected = set(entries) | {DEBS_SUMS_NAME}
    if actual != expected:
        raise BuildRefusal(
            f"deb bundle is not exactly its SHA256SUMS set: "
            f"extra={sorted(actual - expected)} missing={sorted(expected - actual)}")
    for group in _DEB_REQUIRED_GROUPS:
        if not any(name.startswith(prefix) for name in entries for prefix in group):
            raise BuildRefusal(
                f"deb bundle lacks required native package {'|'.join(group)}")
    records = {}
    for filename, digest in sorted(entries.items()):
        path = debs_dir / filename
        if _sha256_file(path) != digest:
            raise BuildRefusal(f"deb SHA-256 mismatch: {filename}")
        records[filename] = {"sha256": digest, "bytes": path.stat().st_size}
    return records


def assemble(context, wheelhouse, debs_dir, *, python_version="3.11", root=REPO_ROOT,
             expected_wheels=None, expected_manifest_sha256=None,
             expected_deb_sums_sha256=None):
    """Stage, verify (on the staging tree) and publish; refusals publish nothing."""
    if python_version not in SUPPORTED_PYTHON:
        raise BuildRefusal(f"unsupported python {python_version!r}; "
                           f"use one of {SUPPORTED_PYTHON}")
    _check_expected_digest(expected_manifest_sha256)
    if expected_deb_sums_sha256 is None:
        raise BuildRefusal(
            "an independent deb sums pin is required for assemble "
            "(--expected-deb-sums-sha256); SHA256SUMS from the bundle "
            "directory is never trusted by default")
    if not _HEX64.fullmatch(expected_deb_sums_sha256):
        raise BuildRefusal("expected deb sums digest is not SHA-256 hex")
    root = Path(root).resolve()
    context = Path(context).resolve()
    wheelhouse = Path(wheelhouse).resolve()
    if os.path.lexists(context):
        raise BuildRefusal(f"context already exists: {context}")
    lock, _ = _load_lock()
    selected = _select_wheels(wheelhouse, python_version, expected_wheels)
    deb_records = _select_debs(debs_dir, expected_deb_sums_sha256)
    deb_sums_sha256 = _sha256_file(Path(debs_dir).resolve() / DEBS_SUMS_NAME)
    context.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".pod-cuda-stage-", dir=context.parent))
    try:
        files = {}
        for rel in ALLOWLIST:
            source = root / rel
            if not source.is_file() or source.is_symlink():
                raise BuildRefusal(f"missing allowlisted module: {rel}")
            files[rel] = copy_entry(source, stage / "app" / rel)
        docker_source = root / DOCKERFILE_SOURCE
        if not docker_source.is_file() or docker_source.is_symlink():
            raise BuildRefusal(f"missing Dockerfile: {DOCKERFILE_SOURCE}")
        dockerfile = copy_entry(docker_source, stage / "Dockerfile.cuda")
        # Wheels stay in the external wheelhouse (bind-mounted at build);
        # the manifest records each exact filename and expected SHA-256.
        wheels = {}
        for dist, selection in sorted(selected.items()):
            source = wheelhouse / selection["file"]
            if not source.is_file() or source.is_symlink():
                raise BuildRefusal(f"missing wheel for {dist}: {selection['file']}")
            wheels[dist] = {"file": selection["file"],
                            "version": selection["version"],
                            "sha256": selection["sha256"],
                            "bytes": source.stat().st_size}
        requirements = "".join(
            f"{dist}=={sel['version']} --hash=sha256:{sel['sha256']}\n"
            for dist, sel in sorted(selected.items())).encode()
        (stage / REQUIREMENTS_NAME).write_bytes(requirements)
        # Pin the bundle's SHA256SUMS digest into the main context: the
        # image build compares the bind-mounted bundle's sums file
        # against this digest, so swapping bundle+sums after verify
        # cannot pass the build.
        # Bytes, not text mode: the pin file is exactly "<digest>\n"
        # (ASCII + LF) on Windows and Linux alike -- no CRLF translation.
        (stage / DEB_SUMS_PIN_NAME).write_bytes(
            (deb_sums_sha256 + "\n").encode("ascii"))
        manifest = {
            "schema": SCHEMA,
            "python": python_version,
            "base": lock["base"],
            "files": files,
            "dockerfile": dockerfile,
            "wheels": wheels,
            "debs": deb_records,
            "deb_sums_sha256": deb_sums_sha256,
            "requirements": {"file": REQUIREMENTS_NAME,
                             "bytes": len(requirements),
                             "sha256": hashlib.sha256(requirements).hexdigest()},
        }
        (stage / MANIFEST_NAME).write_text(
            json.dumps(manifest, sort_keys=True, indent=1) + "\n",
            encoding="utf-8")
        checked = _verify_context_impl(
            stage, wheelhouse=wheelhouse, debs_dir=debs_dir,
            expected_manifest_sha256=expected_manifest_sha256,
            expected_deb_sums_sha256=expected_deb_sums_sha256)
        stage.rename(context)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return {"context": str(context), "python": python_version,
            "files": len(files), "wheels": len(wheels),
            "manifest_sha256": checked["manifest_sha256"],
            "manifest_file_sha256": _sha256_file(context / MANIFEST_NAME)}


def verify_context(context, *, wheelhouse=None, debs_dir=None,
                   expected_manifest_sha256=None, expected_deb_sums_sha256=None,
                   tree_only=False):
    """External admission verify: both independent pins are required.

    The manifest digest (``manifest_sha256``) and the deb-bundle
    SHA256SUMS digest must be supplied from outside the context/bundle
    being checked; a pin-less verify proves only self-consistency and
    is refused. Admission also requires both external directories
    (wheelhouse and deb bundle); with ``tree_only=True`` only the
    context tree is checked and the result explicitly carries
    ``admission=False`` -- it grants no build admission. (``assemble``
    uses ``_verify_context_impl`` for its staging tree, where the deb
    pin is already a required input.)
    """
    if expected_manifest_sha256 is None:
        raise BuildRefusal(
            "manifest_sha256 pin is required for verify admission "
            "(--expected-manifest-sha256)")
    if expected_deb_sums_sha256 is None:
        raise BuildRefusal(
            "deb sums pin is required for verify admission "
            "(--expected-deb-sums-sha256); SHA256SUMS from the bundle "
            "directory is never trusted by default")
    if not tree_only and (wheelhouse is None or debs_dir is None):
        raise BuildRefusal(
            "wheelhouse and debs directories are required for admission "
            "verify; tree-only mode explicitly grants no build admission")
    result = _verify_context_impl(
        context, wheelhouse=wheelhouse, debs_dir=debs_dir,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_deb_sums_sha256=expected_deb_sums_sha256)
    result["admission"] = not tree_only
    return result


def _verify_context_impl(context, *, wheelhouse=None, debs_dir=None,
                         expected_manifest_sha256=None,
                         expected_deb_sums_sha256=None):
    """Re-hash everything against the fixed ALLOWLIST (not the manifest)."""
    _check_expected_digest(expected_manifest_sha256)
    context = Path(context).resolve()
    manifest_path = context / MANIFEST_NAME
    if not manifest_path.is_file():
        raise BuildRefusal(f"missing {MANIFEST_NAME} in {context}")
    try:
        manifest = json.loads(manifest_path.read_text("utf-8"))
    except (OSError, ValueError) as error:
        raise BuildRefusal(f"unreadable manifest: {error}") from error
    if manifest.get("schema") != SCHEMA:
        raise BuildRefusal("unknown build-context schema")
    if manifest.get("python") not in SUPPORTED_PYTHON:
        raise BuildRefusal(f"unsupported python in manifest: {manifest.get('python')!r}")
    manifest_files = manifest.get("files")
    if not isinstance(manifest_files, dict):
        raise BuildRefusal("manifest has no files record")
    if set(manifest_files) != set(ALLOWLIST):
        raise BuildRefusal(
            f"manifest files are not exactly the fixed ALLOWLIST: "
            f"missing={sorted(set(ALLOWLIST) - set(manifest_files))} "
            f"extra={sorted(set(manifest_files) - set(ALLOWLIST))}")
    wheel_records = manifest.get("wheels")
    if not isinstance(wheel_records, dict) or not wheel_records:
        raise BuildRefusal("manifest has no wheels record")
    for dist, info in wheel_records.items():
        if (not isinstance(info, dict)
                or not all(info.get(key) for key in ("file", "version", "sha256"))):
            raise BuildRefusal(f"malformed wheel record in manifest: {dist}")
    for section in ("dockerfile", "requirements"):
        record = manifest.get(section)
        if not isinstance(record, dict) or not record.get("sha256"):
            raise BuildRefusal(f"manifest has no {section} record")
    deb_records = manifest.get("debs")
    if not isinstance(deb_records, dict) or not deb_records:
        raise BuildRefusal("manifest has no debs record")
    for filename, info in deb_records.items():
        if not isinstance(info, dict) or not info.get("sha256"):
            raise BuildRefusal(f"malformed deb record in manifest: {filename}")
    sums_digest = manifest.get("deb_sums_sha256")
    if not isinstance(sums_digest, str) or not _HEX64.fullmatch(sums_digest):
        raise BuildRefusal("manifest has no valid deb_sums_sha256 record")
    if expected_deb_sums_sha256 is not None:
        if not _HEX64.fullmatch(expected_deb_sums_sha256):
            raise BuildRefusal("expected deb sums digest is not SHA-256 hex")
        if expected_deb_sums_sha256 != sums_digest:
            raise BuildRefusal(
                "deb sums digest mismatch against the independently "
                "pinned expected digest")
    # The base digest is pinned in the Dockerfile text itself (not a free
    # build-arg): a coordinated Dockerfile+manifest edit that changes
    # the FROM line is refused here even if every hash is consistent.
    docker_path = context / "Dockerfile.cuda"
    if not docker_path.is_file():
        raise BuildRefusal("missing Dockerfile.cuda in context")
    approved_base = _load_lock()[0]["base"]
    docker_lines = [line.strip() for line in
                    docker_path.read_text("utf-8").splitlines()]
    if not any(line == f"FROM {approved_base}"
               or line.startswith(f"FROM {approved_base} AS ")
               for line in docker_lines):
        raise BuildRefusal(
            f"Dockerfile does not pin the approved base digest ({approved_base})")
    for rel, info in manifest_files.items():
        if not isinstance(info, dict) or not info.get("sha256"):
            raise BuildRefusal(f"malformed file record in manifest: {rel}")
    expected = {"Dockerfile.cuda", MANIFEST_NAME, REQUIREMENTS_NAME,
                DEB_SUMS_PIN_NAME,
                *(f"app/{rel}" for rel in ALLOWLIST)}
    actual = set()
    for path in context.rglob("*"):
        if path.is_symlink():
            raise BuildRefusal(f"symlink in context: {path.relative_to(context)}")
        if path.is_file():
            actual.add(path.relative_to(context).as_posix())
    for rel in sorted(actual):
        name = Path(rel).name.lower()
        if (".env" in name or Path(rel).suffix.lower() in _SECRET_SUFFIXES
                or any(word in name for word in _SECRET_WORDS)
                or name in ("pod-key", "pod-token", "known_hosts")):
            raise BuildRefusal(f"forbidden file in context: {rel}")
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    if missing or extra:
        raise BuildRefusal(f"context mismatch: missing={missing} extra={extra}")
    records = {**{f"app/{rel}": info for rel, info in manifest_files.items()},
               "Dockerfile.cuda": manifest["dockerfile"],
               REQUIREMENTS_NAME: manifest["requirements"]}
    for rel, info in sorted(records.items()):
        if _sha256_file(context / rel) != info["sha256"]:
            raise BuildRefusal(f"SHA-256 mismatch: {rel}")
    try:
        pin_text = (context / DEB_SUMS_PIN_NAME).read_bytes().decode("ascii")
    except (OSError, UnicodeDecodeError) as error:
        raise BuildRefusal(f"deb-sums.sha256 pin is not readable ASCII: {error}") from error
    if pin_text != sums_digest + "\n":
        raise BuildRefusal(
            "deb-sums.sha256 pin does not match manifest deb_sums_sha256 "
            "(exact ASCII digest + LF required)")
    if wheelhouse is not None:
        wheelhouse = Path(wheelhouse).resolve()
        # Repeat verification is strict too: anything added to the
        # external wheelhouse after assembly (extra file, subdirectory
        # or symlink) is refused, not just checked wheels.
        actual_wheels = set()
        for path in wheelhouse.iterdir():
            if path.is_symlink() or not path.is_file():
                raise BuildRefusal(f"wheelhouse contains a non-file entry: {path.name}")
            actual_wheels.add(path.name)
        locked_files = {info["file"] for info in wheel_records.values()}
        if actual_wheels != locked_files:
            raise BuildRefusal(
                f"wheelhouse is not exactly the manifest wheels: "
                f"extra={sorted(actual_wheels - locked_files)} "
                f"missing={sorted(locked_files - actual_wheels)}")
        for dist, info in sorted(wheel_records.items()):
            wheel = wheelhouse / info["file"]
            if not wheel.is_file() or wheel.is_symlink():
                raise BuildRefusal(f"missing wheel for {dist}: {info['file']}")
            if _sha256_file(wheel) != info["sha256"]:
                raise BuildRefusal(f"wheel SHA-256 mismatch for {dist}: {info['file']}")
    if debs_dir is not None:
        if _select_debs(debs_dir, expected_deb_sums_sha256) != deb_records:
            raise BuildRefusal("deb bundle does not match the manifest debs record")
        actual_sums = _sha256_file(Path(debs_dir).resolve() / DEBS_SUMS_NAME)
        if actual_sums != sums_digest:
            raise BuildRefusal(
                "deb bundle SHA256SUMS digest does not match the manifest "
                "deb_sums_sha256 (bundle+sums substitution refused)")
    digest = _manifest_digest(manifest)
    if expected_manifest_sha256 is not None and digest != expected_manifest_sha256:
        raise BuildRefusal(
            f"manifest digest mismatch: expected {expected_manifest_sha256}, "
            f"got {digest} (coordinated file+manifest substitution refused)")
    return {"ok": True, "admission": False, "python": manifest["python"],
            "files": len(manifest_files), "wheels": len(wheel_records),
            "wheels_checked": wheelhouse is not None,
            "debs_checked": debs_dir is not None,
            "manifest_sha256": digest,
            "manifest_file_sha256": _sha256_file(manifest_path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("assemble", help="stage, verify and publish a context")
    build.add_argument("--context", required=True)
    build.add_argument("--wheels", required=True, help="external wheelhouse directory")
    build.add_argument("--debs", required=True, help="external verified .deb bundle directory")
    build.add_argument("--python", dest="python_version", default="3.11",
                       choices=SUPPORTED_PYTHON)
    build.add_argument("--expected-manifest-sha256", default=None,
                       help="externally pinned manifest digest (hex)")
    build.add_argument("--expected-deb-sums-sha256", required=True,
                       help="externally pinned SHA256SUMS digest of the deb bundle (hex); required")
    check = sub.add_parser("verify", help="re-hash a staged build context")
    check.add_argument("--context", required=True)
    check.add_argument("--wheels", default=None,
                       help="external wheelhouse to re-check wheel hashes against")
    check.add_argument("--debs", default=None,
                       help="external .deb bundle to re-check against the manifest")
    check.add_argument("--expected-manifest-sha256", required=True,
                       help="externally pinned manifest digest (hex); required")
    check.add_argument("--expected-deb-sums-sha256", required=True,
                       help="externally pinned SHA256SUMS digest of the deb bundle (hex); required")
    check.add_argument("--tree-only", action="store_true",
                       help="check only the context tree; grants no build admission")
    args = parser.parse_args(argv)
    try:
        if args.command == "assemble":
            result = assemble(
                args.context, args.wheels, args.debs,
                python_version=args.python_version,
                expected_manifest_sha256=args.expected_manifest_sha256,
                expected_deb_sums_sha256=args.expected_deb_sums_sha256)
        else:
            result = verify_context(
                args.context, wheelhouse=args.wheels, debs_dir=args.debs,
                expected_manifest_sha256=args.expected_manifest_sha256,
                expected_deb_sums_sha256=args.expected_deb_sums_sha256,
                tree_only=args.tree_only)
    except (BuildRefusal, OSError, ValueError, KeyError) as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

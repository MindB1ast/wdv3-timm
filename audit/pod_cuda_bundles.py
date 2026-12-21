"""Prepare the external Linux bundles (wheelhouse + .deb) for the CUDA image.

Operator route for task 1.2.1/2.4, separate from assembling/verifying
the image context (``audit.pod_cuda_image``). Inputs are the existing
verified lock ``audit/pod_cuda_linux.lock`` (CPython 3.11 + cu126, every
wheel with an independent expected SHA-256, base pinned by digest).

Default mode is a dry run: it prints the exact plan and creates
nothing. Real execution (``--execute``) is Linux-host only and runs
everything inside one-time ``docker run --pull=never`` containers on
the exact lock base image (linux/amd64): pip download runs with the
base image's own Python/pip (no host pip configs), and apt runs with
the container's fresh, isolated state/cache against a signed Debian
snapshot (deb822 ``.sources`` with ``Signed-By``; signatures are never
disabled). No host root/dpkg, no Docker socket, no repository mount --
only the bundle staging directories (rw) and one separate private
input directory (ro, created exclusively for this run) are mounted;
nothing else from any destination directory is ever mounted or written
before publication. Suite of the pinned base is verified inside the
container (``/etc/os-release``) before anything is downloaded.

Outputs are staged beside their destinations (same filesystem),
verified as a whole (wheelhouse strict set + hashes; deb bundle through
the standard ``pod_cuda_image._select_debs``), fsynced (files and, on
Linux, directories), and published bundle-first with the record as the
strictly-last commit marker: the record file is hard-linked
no-clobber only after both bundles are in place, so a present record
proves both bundles were complete and fsynced, while bundles without a
record are an incomplete publication that a rerun refuses (operator
reconciles manually; preparation never auto-repairs or overwrites).
``SHA256SUMS`` inside the deb bundle is generated here in the strict
LF subset the consumer accepts, written exclusively (no-follow) after
refusing any unexpected staging entry, and its digest is written into
that independent preparation record *outside* both bundles -- the
record supplies the trusted ``--expected-deb-sums-sha256`` pin at
assemble/verify time, so the bundle is never trusted on its own say-so.
The three output paths (wheelhouse, deb bundle, record directory) must
be disjoint. All staging (inputs, wheels, debs) lives in a protected
scope whose cleanup removes only directories this run created.

Nothing here downloads, installs, builds or rents anything by default;
execution is injected through a runner callable, which the tests stub.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCK = REPO_ROOT / "audit" / "pod_cuda_linux.lock"
SCHEMA = "pod-cuda-bundles-record-v1"
SNAPSHOT_RE = re.compile(r"\d{8}T\d{6}Z")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_GLIB_BY_SUITE = {"12": "libglib2.0-0", "13": "libglib2.0-0t64"}
_SUITE_NAME = {"12": "bookworm", "13": "trixie"}


class BundleRefusal(ValueError):
    """Preparation cannot proceed or failed verification."""


def _require(condition, message="invalid bundle preparation state"):
    """Local strict refusal (this module imports no contract helper)."""
    if not condition:
        raise BundleRefusal(message)


class UncertainPublication(BundleRefusal):
    """Record linked, but its directory could not be fsynced afterwards.

    The bundles and record are deliberately kept (no rollback): the
    publication may or may not be durable, so the outcome is explicitly
    uncertain and requires operator reconciliation before any reuse --
    see docs/pod-cuda-bundles.md.  A rerun refuses on the existing
    destinations, which is the safe side of the ambiguity.
    """


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_lock(path=DEFAULT_LOCK):
    """Read and validate the existing 3.11/cu126 lock (never modified)."""
    path = Path(path)
    try:
        lock = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as error:
        raise BundleRefusal(f"cannot read lock {path}: {error}") from error
    if (lock.get("schema") != "pod-cuda-linux-lock-v1"
            or lock.get("python") != "3.11" or lock.get("cuda") != "12.6"
            or not re.fullmatch(r"python:3\.11-slim@sha256:[0-9a-f]{64}",
                                lock.get("base", ""))):
        raise BundleRefusal(f"unsupported or malformed lock in {path}")
    wheels = lock.get("wheels")
    native = lock.get("native_libs")
    if not isinstance(wheels, dict) or not wheels:
        raise BundleRefusal(f"empty wheel lock in {path}")
    if not isinstance(native, dict) or not native.get("packages"):
        raise BundleRefusal(f"lock {path} has no native_libs packages")
    pins = {}
    for pin, entry in wheels.items():
        dist, sep, version = pin.partition("==")
        dist = dist.lower().replace("_", "-")
        if (not sep or dist in pins or not isinstance(entry, list) or len(entry) != 2
                or not _HEX64.fullmatch(entry[1])
                or not entry[0].endswith(".whl")):
            raise BundleRefusal(f"malformed wheel pin {pin!r} in {path}")
        pins[dist] = {"version": version, "sha256": entry[1], "file": entry[0]}
    if pins.get("torch", {}).get("version") != "2.7.1+cu126":
        raise BundleRefusal("lock must pin torch==2.7.1+cu126 exactly")
    return lock, pins


def _glib_package(suite):
    try:
        return _GLIB_BY_SUITE[suite]
    except KeyError:
        raise BundleRefusal(
            f"unsupported Debian suite {suite!r}: expected one of "
            f"{sorted(_GLIB_BY_SUITE)} (confirm the pinned base image "
            "suite on the Linux host before preparation)") from None


def _validate_snapshot_date(value):
    if not SNAPSHOT_RE.fullmatch(value or ""):
        raise BundleRefusal(
            f"snapshot date must be YYYYMMDDTHHMMSSZ, got {value!r}")
    return value


def _sources_content(snapshot_date, suite):
    """deb822 source (``.sources``), signed by the Debian archive keyring."""
    name = _SUITE_NAME[suite]
    return "\n".join(
        "Types: deb\n"
        f"URIs: https://snapshot.debian.org/archive/{archive}/{snapshot_date}/\n"
        f"Suites: {suites}\n"
        "Components: main\n"
        "Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg\n"
        for archive, suites in (("debian", f"{name} {name}-updates"),
                                ("debian-security", f"{name}-security"))
    )


_DOCKER_BASE = ["docker", "run", "--rm", "--pull=never",
                "--platform=linux/amd64"]


def _wheelhouse_command(base, wheelhouse_host, input_host):
    # -I (isolated): no PYTHONPATH/user config/host pip configuration can
    # leak in; indexes are explicit, never inherited defaults.  Only the
    # private per-run input directory is mounted (ro) at /record -- never
    # the record destination's parent or anything else beside it.
    return [*_DOCKER_BASE,
            "-e", "PIP_DISABLE_PIP_VERSION_CHECK=1",
            "-v", f"{wheelhouse_host}:/out",
            "-v", f"{input_host}:/record:ro",
            base, "python3.11", "-I", "-m", "pip", "download",
            "--only-binary=:all:", "--require-hashes", "--no-cache-dir",
            "-i", "https://pypi.org/simple",
            "--extra-index-url", "https://download.pytorch.org/whl/cu126",
            "-r", "/record/requirements-download.lock",
            "--dest", "/out"]


def _suite_check_command(base, suite):
    """Fail closed on arch/suite mismatch before *any* download runs."""
    return [*_DOCKER_BASE, base, "bash", "-c",
            "test \"$(dpkg --print-architecture)\" = amd64 && "
            f"grep -qx 'VERSION_ID=\"{suite}\"' /etc/os-release"]


def _download_debs_script(suite, glib):
    # Check-Valid-Until is relaxed only for this invocation against the
    # single pinned historical snapshot (its Release is expired by
    # construction); signature verification is never relaxed
    # (AllowUnauthenticated=false + Signed-By keyring stay mandatory).
    apt_common = ("-o Dir::State=/apt-state -o Dir::Cache=/apt-cache "
                  "-o Dir::State::status=/var/lib/dpkg/status "
                  "-o Dir::Etc::sourcelist=/record/snapshot.sources "
                  "-o Dir::Etc::sourceparts=- "
                  "-o APT::Get::AllowUnauthenticated=false "
                  "-o Acquire::AllowInsecureRepositories=false "
                  "-o Acquire::AllowWeakRepositories=false "
                  "-o Acquire::AllowDowngradeToInsecureRepositories=false "
                  "-o Acquire::Languages=none "
                  "-o Acquire::Check-Valid-Until=false")
    return (
        "test \"$(dpkg --print-architecture)\" = amd64 && "
        f"grep -qx 'VERSION_ID=\"{suite}\"' /etc/os-release && "
        "test -s /usr/share/keyrings/debian-archive-keyring.gpg && "
        "test -s /var/lib/dpkg/status && "
        "mkdir -p /apt-state/lists/partial /apt-cache/archives/partial && "
        f"apt-get {apt_common} -o APT::Update::Error-Mode=any update && "
        f"apt-get {apt_common} install --download-only -y "
        f"--no-install-recommends libgl1 {glib} libgomp1 && "
        "cp /apt-cache/archives/*.deb /debs/"
    )


def _debs_command(base, debs_host, input_host, suite, glib):
    return [*_DOCKER_BASE,
             "-v", f"{debs_host}:/debs",
             "-v", f"{input_host}:/record:ro",
             base, "bash", "-c", _download_debs_script(suite, glib)]


def plan(lock, *, wheelhouse, debs, record, snapshot_date, suite="12"):
    """Return the exact containers/commands preparation would run.

    Dry-run honesty: staging paths are created only at execute time, so
    commands below show ``<...-staging>`` placeholders for the actual
    mount sources (sibling staging dirs for the bundles, one private
    input dir mounted alone at ``/record:ro``).  Nothing is created,
    written into any destination parent, or mounted from a destination
    parent by the dry run.
    """
    _validate_snapshot_date(snapshot_date)
    glib = _glib_package(suite)
    wheelhouse, debs, record = Path(wheelhouse), Path(debs), Path(record)
    return {
        "lock_base": lock["base"],
        "python": lock["python"],
        "cuda": lock["cuda"],
        "execution": "one-time docker run --pull=never on the exact lock "
                     "base (linux/amd64); no host pip/apt/dpkg, no Docker "
                     "socket, no repository mount",
        "snapshot": {"date": snapshot_date, "suite": suite,
                     "glib_package": glib,
                     "suite_check": "runs first, before any download: "
                                    "amd64 + /etc/os-release VERSION_ID "
                                    "must match the operator suite",
                     "suite_check_commands": [_suite_check_command(lock["base"], suite)],
                     "signed": "apt verifies the snapshot InRelease with "
                               "the base image debian-archive-keyring "
                               "(Signed-By); signatures are never disabled"},
        "staging": {
            "inputs": "one private per-run temp directory holding only "
                      "requirements-download.lock and snapshot.sources, "
                      "each written exclusively (create-new, no-follow) "
                      "and fsynced; only this directory is mounted "
                      "(ro) at /record -- never record.parent",
            "wheelhouse": "fresh sibling staging dir beside the wheelhouse "
                          "destination (same filesystem for rename)",
            "debs": "fresh sibling staging dir beside the debs destination "
                    "(same filesystem for rename)",
            "cleanup": "protected scope: finally removes only directories "
                       "created by this run (inputs and unrenamed stages)",
        },
        "publication": {
            "order": "verify staged bundles -> fsync every .whl/.deb file "
                     "(regular-file + identity checked) and staging dirs -> "
                     "rename wheelhouse into place (Linux-only renameat2 "
                     "RENAME_NOREPLACE, no os.rename fallback; staging "
                     "identity taken on an open fd before the rename and "
                     "verified at the destination after it) -> rename "
                     "debs into place -> fsync destination parents -> "
                     "hard-link the record last (atomic no-clobber "
                     "commit marker) -> fsync record parent",
            "recovery": "record present => both bundles were complete and "
                        "fsynced before it; bundles without a record are "
                        "an incomplete publication left exactly as "
                        "published for the operator -- a rerun refuses "
                        "(destinations exist) and preparation never "
                        "auto-repairs, overwrites, or deletes a published "
                        "bundle, at any stage. If the record-parent "
                        "fsync after the link fails, the outcome is "
                        "explicitly uncertain (UncertainPublication): "
                        "bundles+record are kept and must be reconciled "
                        "manually before reuse",
        },
        "wheelhouse": {
            "requirements_file": "requirements-download.lock",
            "commands": [_wheelhouse_command(lock["base"], "<wheelhouse-staging>",
                                             "<private-input-staging>")],
            "expected_files": sorted(entry[0] for entry in lock["wheels"].values()),
        },
        "debs": {
            "sources_file": "snapshot.sources",
            "sources_content": _sources_content(snapshot_date, suite),
            "commands": [_debs_command(lock["base"], "<debs-staging>",
                                       "<private-input-staging>", suite, glib)],
        },
        "record": str(record),
        "record_note": "written strictly last, outside both bundles, "
                       "hard-linked atomically without overwriting a "
                       "previous record; its deb_sums_sha256 is the "
                       "independent pin for pod_cuda_image",
    }


def _assert_disjoint(paths):
    resolved = [Path(path).resolve() for path in paths]
    for i, left in enumerate(resolved):
        for right in resolved[i + 1:]:
            if left == right or left.is_relative_to(right) or right.is_relative_to(left):
                raise BundleRefusal(
                    f"output paths must be disjoint: {left} vs {right}")


def _assert_no_symlink_components(path, label):
    raw = Path(path).absolute()
    for prefix in (*reversed(raw.parents), raw):
        if prefix.is_symlink():
            raise BundleRefusal(f"{label} path contains a symlink: {prefix}")


def _assert_absent(path, label):
    """Any pre-existing destination -- even an empty dir -- is a refusal."""
    path = Path(path)
    if path.is_symlink():
        raise BundleRefusal(f"{label} path is a symlink: {path}")
    if os.path.lexists(path):
        raise BundleRefusal(f"{label} already exists (no overwrite): {path}")


def _run(runner, argv):
    if runner is not None:
        returncode = runner(argv)
    else:
        returncode = subprocess.run(argv, capture_output=True, text=True).returncode
    if returncode != 0:
        raise BundleRefusal(f"command failed ({returncode}): {' '.join(argv)}")


def _write_exclusive(path, data):
    """Create ``path`` new-only (no-follow where available), write, fsync.

    A pre-existing file or symlink at the path is a refusal, never a
    follow-and-truncate: generated inputs (requirements, snapshot
    sources, SHA256SUMS) must not be plantable through a symlink.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as error:
        raise BundleRefusal(
            f"cannot exclusively create {Path(path).name}: {error}") from error
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _fsync_dir(path):
    """Fsync a directory on Linux (durability of the rename/link inside it).

    Real execution is Linux-only; on other platforms directory fsync is
    a no-op (tests run the stubbed route there).
    """
    if sys.platform != "linux":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_file(path):
    """Fsync one regular file, verifying identity across the fsync.

    The path must lstat as a regular file, the opened (no-follow) file
    must be that same inode, and the path must still be that inode
    afterwards -- a swapped file is a refusal, never an fsync of the
    wrong object.  The fsync syscall itself runs on Linux (the only
    real execution platform); identity checks run everywhere.
    """
    path = Path(path)
    before = os.lstat(path)
    _require(stat.S_ISREG(before.st_mode), f"not a regular file: {path.name}")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        opened = os.fstat(fd)
        _require(stat.S_ISREG(opened.st_mode)
                 and (opened.st_dev, opened.st_ino) == (before.st_dev, before.st_ino),
                 f"file identity changed while opening: {path.name}")
        if sys.platform == "linux":
            os.fsync(fd)
        again = os.lstat(path)
        _require(stat.S_ISREG(again.st_mode)
                 and (again.st_dev, again.st_ino) == (before.st_dev, before.st_ino),
                 f"file identity changed across fsync: {path.name}")
    finally:
        os.close(fd)


def _path_identity(path):
    """(dev, ino) identity of a directory itself, taken without following."""
    info = os.lstat(path)
    _require(stat.S_ISDIR(info.st_mode), f"not a directory: {path}")
    return (info.st_dev, info.st_ino)


def _cleanup_staging_dir(path, identity, parent):
    """Remove one staging dir only if it is still provably this run's.

    The path must still lstat as the very directory recorded at
    creation (dev/ino), not a symlink, directly inside the expected
    staging parent.  Anything missing, substituted, symlinked, or
    otherwise uncertain is left untouched for the operator; links are
    never followed.  Published destinations are never passed here.
    """
    if path is None or identity is None:
        return
    try:
        info = os.lstat(path)
    except OSError:
        return
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        return
    if (info.st_dev, info.st_ino) != identity:
        return
    if Path(path).resolve().parent != Path(parent).resolve():
        return
    shutil.rmtree(path, ignore_errors=True)


def _rename_noreplace(src, dst):
    """Atomic no-clobber rename via Linux renameat2(RENAME_NOREPLACE) only.

    No ``os.rename`` fallback: on a non-Linux platform, an unknown
    architecture, or a kernel/filesystem without renameat2 NOREPLACE
    support this refuses (``BundleRefusal``) instead of weakening the
    guarantee.  Tests stub this seam; production never falls back.
    """
    if sys.platform != "linux":
        raise BundleRefusal(
            "atomic NOREPLACE publication requires Linux renameat2")
    import ctypes
    import platform

    number = {"x86_64": 316, "amd64": 316,
              "aarch64": 276, "arm64": 276}.get(platform.machine().lower())
    if not number:
        raise BundleRefusal(
            f"renameat2 syscall number unknown for arch {platform.machine()!r}")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(number, ctypes.c_long(-100),
                          ctypes.c_char_p(os.fsencode(src)),
                          ctypes.c_long(-100),
                          ctypes.c_char_p(os.fsencode(dst)),
                          ctypes.c_long(1))  # RENAME_NOREPLACE
    if result == 0:
        return
    error = ctypes.get_errno()
    if error in (38, 22):  # ENOSYS / EINVAL: kernel or FS lacks NOREPLACE
        raise BundleRefusal(
            f"renameat2 RENAME_NOREPLACE unsupported here: {os.strerror(error)}"
        ) from OSError(error, os.strerror(error))
    raise OSError(error, f"renameat2 RENAME_NOREPLACE failed: {os.strerror(error)}")


def _publish_dir(stage, dest):
    """Rename a verified staging dir onto an *absent* destination.

    Any existing destination -- file, symlink, empty or non-empty
    directory, including one that appeared concurrently -- is a refusal
    and is left exactly as found (never rmdir'd, never replaced).  The
    staging directory's identity is taken on an open fd before the
    rename (lstat fallback where a directory cannot be opened) and
    verified against the destination after it.  Nothing published here
    is ever deleted by preparation again: a later failure leaves the
    incomplete bundle in place for the operator.
    """
    stage, dest = Path(stage), Path(dest)
    if os.path.lexists(dest):
        raise BundleRefusal(
            f"publication destination already exists (no overwrite): {dest}")
    try:
        fd = os.open(stage, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        fd, identity = None, _path_identity(stage)
    else:
        info = os.fstat(fd)
        _require(stat.S_ISDIR(info.st_mode),
                 f"staging path is not a directory: {stage}")
        identity = (info.st_dev, info.st_ino)
    try:
        _rename_noreplace(stage, dest)
        _require(_path_identity(dest) == identity,
                 f"published directory identity mismatch: {dest}")
    finally:
        if fd is not None:
            os.close(fd)
    _fsync_dir(dest)
    _fsync_dir(dest.parent)


def _verify_wheelhouse(wheelhouse, pins):
    actual = set()
    for path in Path(wheelhouse).iterdir():
        if path.is_symlink() or not path.is_file():
            raise BundleRefusal(f"wheelhouse contains a non-file entry: {path.name}")
        actual.add(path.name)
    expected = {pin["file"] for pin in pins.values()}
    if actual != expected:
        raise BundleRefusal(
            f"wheelhouse is not exactly the locked wheels: "
            f"extra={sorted(actual - expected)} missing={sorted(expected - actual)}")
    for dist in sorted(pins):
        pin = pins[dist]
        wheel = Path(wheelhouse) / pin["file"]
        if _sha256_file(wheel) != pin["sha256"]:
            raise BundleRefusal(f"wheel SHA-256 mismatch for {dist}: {pin['file']}")
        _fsync_file(wheel)  # every actual .whl durable before publication


def _collect_debs(staged_debs):
    """Hash the staged .deb set and emit its strict LF SHA256SUMS.

    Every staging entry must be a regular ``.deb`` file: anything else
    (a pre-existing ``SHA256SUMS``, a stray file, a subdirectory, a
    symlink) refuses *before* anything is written, and the sums file
    itself is created exclusively/no-follow -- never through a link.
    """
    staged_debs = Path(staged_debs)
    hashes = {}
    for path in sorted(staged_debs.iterdir(), key=lambda p: p.name):
        if path.is_symlink() or not path.is_file() or not path.name.endswith(".deb"):
            raise BundleRefusal(
                f"deb staging contains an unexpected entry: {path.name}")
        hashes[path.name] = _sha256_file(path)
        _fsync_file(path)  # every actual .deb durable before publication
    if not hashes:
        raise BundleRefusal(f"apt download produced no .deb files in {staged_debs}")
    sums = "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes))
    _write_exclusive(staged_debs / "SHA256SUMS", sums.encode("ascii"))
    return hashes


def _publish_record(record, preparation):
    """Publish the independent pin as the final no-clobber commit marker."""
    fd, tmp_name = tempfile.mkstemp(prefix=".preparation-", dir=record.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(preparation, sort_keys=True, indent=1) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(tmp_name, record)
    finally:
        try:
            Path(tmp_name).unlink(missing_ok=True)
        except OSError:
            pass
    try:
        _fsync_dir(record.parent)
    except OSError as error:
        raise UncertainPublication(
            "record linked but record-parent fsync failed; bundles "
            "and record are kept and the outcome is uncertain -- "
            "reconcile manually before reuse (docs/pod-cuda-bundles.md)"
        ) from error


def prepare(lock_path=DEFAULT_LOCK, *, wheelhouse, debs, record,
            snapshot_date, suite="12", execute=False, runner=None):
    """Dry-run by default; with execute=True prepare, verify, publish bundles."""
    lock, pins = load_lock(lock_path)
    planned = plan(lock, wheelhouse=wheelhouse, debs=debs, record=record,
                   snapshot_date=snapshot_date, suite=suite)
    if not execute:
        return {"dry_run": True, "plan": planned}
    if runner is None and sys.platform != "linux":
        raise BundleRefusal("real preparation requires a Linux host with Docker")
    from audit.pod_cuda_image import _select_debs

    _assert_no_symlink_components(wheelhouse, "wheelhouse")
    _assert_no_symlink_components(debs, "debs")
    _assert_no_symlink_components(record, "record")
    wheelhouse = Path(wheelhouse).resolve()
    debs = Path(debs).resolve()
    record = Path(record).resolve()
    _assert_disjoint([wheelhouse, debs, record.parent])
    if os.path.lexists(record):
        raise BundleRefusal(f"preparation record already exists (no overwrite): {record}")
    _assert_absent(wheelhouse, "wheelhouse")
    _assert_absent(debs, "debs")
    record.parent.mkdir(parents=True, exist_ok=True)
    wheelhouse.parent.mkdir(parents=True, exist_ok=True)
    debs.parent.mkdir(parents=True, exist_ok=True)

    # Protected staging scope: every directory below is created by this
    # run and removed in the finally unless it was renamed into place.
    # The private input dir holds only the two generated files and is
    # the *only* thing mounted at /record (ro) -- record.parent itself
    # is never written to (except the record tmp at publication) and
    # never mounted, so foreign files beside the record cannot leak in.
    inputs = stage_wheels = stage_debs = None
    staging = []  # (path, identity, parent) for identity-verified cleanup
    try:
        inputs = Path(tempfile.mkdtemp(prefix="pod-cuda-input-"))
        staging.append((inputs, _path_identity(inputs), inputs.parent))
        stage_wheels = Path(tempfile.mkdtemp(prefix=".wheelhouse-stage-",
                                             dir=wheelhouse.parent))
        staging.append((stage_wheels, _path_identity(stage_wheels),
                        wheelhouse.parent))
        stage_debs = Path(tempfile.mkdtemp(prefix=".debs-stage-", dir=debs.parent))
        staging.append((stage_debs, _path_identity(stage_debs), debs.parent))
        _write_exclusive(inputs / "requirements-download.lock", "".join(
            f"{dist}=={pins[dist]['version']} --hash=sha256:{pins[dist]['sha256']}\n"
            for dist in sorted(pins)).encode())
        _write_exclusive(inputs / "snapshot.sources",
                         planned["debs"]["sources_content"].encode("ascii"))
        # Suite/architecture of the pinned base, verified before downloads.
        _run(runner, _suite_check_command(lock["base"], suite))
        _run(runner, _wheelhouse_command(lock["base"], str(stage_wheels),
                                         str(inputs)))
        _verify_wheelhouse(stage_wheels, pins)
        _run(runner, _debs_command(lock["base"], str(stage_debs), str(inputs),
                                   suite, _glib_package(suite)))
        deb_hashes = _collect_debs(stage_debs)
        deb_sums_sha256 = _sha256_file(stage_debs / "SHA256SUMS")
        # Standard consumer check on the staged bundle before issuance.
        _select_debs(stage_debs, deb_sums_sha256)
        preparation = {
            "schema": SCHEMA,
            "base": lock["base"],
            "python": lock["python"],
            "cuda": lock["cuda"],
            "snapshot": planned["snapshot"],
            "wheels": {dist: {"file": pins[dist]["file"],
                              "sha256": pins[dist]["sha256"]}
                       for dist in sorted(pins)},
            "debs": {name: {"sha256": deb_hashes[name]}
                     for name in sorted(deb_hashes)},
            "deb_sums_sha256": deb_sums_sha256,
            "note": "independent operator record outside both bundles; supply "
                    "deb_sums_sha256 to pod_cuda_image as --expected-deb-sums-sha256",
        }
        _fsync_dir(stage_wheels)
        _fsync_dir(stage_debs)
        # Publication: bundles first (no-clobber rename each), record
        # strictly last as the commit marker.  A crash before the link
        # leaves bundles without a record -- an incomplete publication
        # a rerun refuses; a present record proves both bundles complete.
        # From here on, failures never delete a published bundle: an
        # incomplete (recordless) bundle is left exactly as published
        # for operator reconciliation, per the commit-marker contract.
        _publish_dir(stage_wheels, wheelhouse)
        _publish_dir(stage_debs, debs)
        _publish_record(record, preparation)
    finally:
        # Cleanup scope is staging only, identity-verified per entry:
        # stages already renamed into place no longer exist at these
        # paths (lstat fails -> untouched destinations), inputs go
        # away, and anything substituted/uncertain is left alone.
        for staged, identity, parent in staging:
            _cleanup_staging_dir(staged, identity, parent)
    return {"dry_run": False, "record": preparation}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lock", default=str(DEFAULT_LOCK))
    parser.add_argument("--wheelhouse", required=True)
    parser.add_argument("--debs", required=True)
    parser.add_argument("--record", required=True,
                        help="preparation record path (outside both bundles)")
    parser.add_argument("--snapshot-date", required=True,
                        help="Debian snapshot date, YYYYMMDDTHHMMSSZ")
    parser.add_argument("--suite", default="12", choices=sorted(_GLIB_BY_SUITE),
                        help="Debian suite of the pinned base (12=bookworm, 13=trixie)")
    parser.add_argument("--execute", action="store_true",
                        help="actually run the plan in one-time containers on "
                             "the pinned base (Linux host only); default is a "
                             "dry run that creates nothing")
    args = parser.parse_args(argv)
    try:
        result = prepare(args.lock, wheelhouse=args.wheelhouse, debs=args.debs,
                         record=args.record, snapshot_date=args.snapshot_date,
                         suite=args.suite, execute=args.execute)
    except (BundleRefusal, OSError, ValueError, KeyError) as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

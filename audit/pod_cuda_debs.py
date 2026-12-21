"""Prepare only the external CUDA .deb bundle with Buildx."""

import argparse
import csv
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal
from audit import pod_cuda_bundles as bundles
from audit.pod_cuda_image import DEBS_SUMS_NAME, _select_debs

DEFAULT_SNAPSHOT = "20261218T000000Z"
DEFAULT_SUITE = "13"
SCHEMA = "pod-cuda-debs-record-v1"


def _dockerfile(base, suite, snapshot_date):
    glib = bundles._glib_package(suite)
    sources = bundles._sources_content(snapshot_date, suite)
    encoded_sources = shlex.quote(sources.replace("\n", r"\n"))
    download = bundles._download_debs_script(suite, glib)
    return (
        f"FROM {base} AS download\n"
        f"RUN mkdir -p /record /debs && printf '%b' {encoded_sources} "
        f"> /record/snapshot.sources && {download}\n"
        f"FROM {base} AS checked\n"
        "COPY --from=download /debs/ /debs/\n"
        # Match Dockerfile.cuda's offline checks; this stage has only the
        # authenticated downloads copied from the preceding stage.
        "RUN --network=none dpkg --unpack /debs/*.deb && "
        "dpkg --configure -a && "
        'audit_output="$(dpkg --audit)" && '
        'if [ -n "$audit_output" ]; then '
        """printf '%s\\n' "$audit_output" >&2; exit 1; fi && """
        "apt-get check\n"
        "FROM scratch\n"
        "COPY --from=checked /debs/ /\n"
    )


def _buildx_command(staging):
    # Buildx parses --output as CSV; quote the entire dest field if needed.
    output = io.StringIO()
    csv.writer(output).writerow(("type=local", f"dest={staging}"))
    args = ["docker", "buildx", "build", "--platform=linux/amd64",
            "--no-cache", "--provenance=false", "--sbom=false",
            "--output", output.getvalue().removesuffix("\r\n")]
    # Do not let Docker inject proxy build args from the client config.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY"):
        args.extend(("--build-arg", f"{name}=", "--build-arg", f"{name.lower()}="))
    return [*args, "-"]  # Dockerfile from stdin; no filesystem context.


def _run_buildx(command, dockerfile, staging):
    LowRamMonitor().preflight()
    subprocess.run(
        command, input=dockerfile.encode("ascii"), check=True, cwd=staging,
        env={**os.environ, "BUILDX_GIT_INFO": "0", "BUILDX_GIT_LABELS": "0"},
        stdout=sys.stderr,
    )


def prepare(*, debs, record, snapshot_date=DEFAULT_SNAPSHOT,
            suite=DEFAULT_SUITE, execute=False, runner=None):
    """Dry run by default; publish the debs first and the external pin last."""
    snapshot_date = bundles._validate_snapshot_date(snapshot_date)
    lock, _ = bundles.load_lock()
    dockerfile = _dockerfile(lock["base"], suite, snapshot_date)
    if not execute:
        return {
            "dry_run": True,
            "command": _buildx_command("<debs-staging>"),
            "stdin": dockerfile,
            "debs": str(debs), "record": str(record),
        }
    if runner is None and sys.platform != "linux":
        raise bundles.BundleRefusal("real preparation requires Linux with Buildx")
    bundles._assert_no_symlink_components(debs, "debs")
    bundles._assert_no_symlink_components(record, "record")
    debs, record = Path(debs).resolve(), Path(record).resolve()
    bundles._assert_disjoint([debs, record.parent])
    bundles._assert_absent(debs, "debs")
    bundles._assert_absent(record, "preparation record")
    debs.parent.mkdir(parents=True, exist_ok=True)
    record.parent.mkdir(parents=True, exist_ok=True)

    stage = Path(tempfile.mkdtemp(prefix=".debs-stage-", dir=debs.parent))
    identity = bundles._path_identity(stage)
    try:
        (runner or _run_buildx)(_buildx_command(stage), dockerfile, stage)
        bundles._require(bundles._path_identity(stage) == identity,
                         "deb staging directory identity changed")
        bundles._collect_debs(stage)
        digest = bundles._sha256_file(stage / DEBS_SUMS_NAME)
        packages = _select_debs(stage, digest)
        preparation = {
            "schema": SCHEMA, "base": lock["base"], "platform": "linux/amd64",
            "snapshot": {"date": snapshot_date, "suite": suite,
                         "sources": bundles._sources_content(snapshot_date, suite)},
            "debs": packages, "deb_sums_sha256": digest,
        }
        bundles._fsync_dir(stage)
        bundles._publish_dir(stage, debs)
        bundles._publish_record(record, preparation)
    finally:
        bundles._cleanup_staging_dir(stage, identity, debs.parent)
    return {"dry_run": False, "record": preparation}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debs", required=True, help="external deb bundle directory")
    parser.add_argument("--record", required=True, help="JSON pin outside the deb bundle")
    parser.add_argument("--snapshot-date", default=DEFAULT_SNAPSHOT)
    parser.add_argument("--suite", default=DEFAULT_SUITE, choices=("12", "13"))
    parser.add_argument("--execute", action="store_true", help="run Buildx on Linux")
    args = parser.parse_args(argv)
    try:
        result = prepare(**vars(args))
    except (OSError, ValueError, LowRamRefusal, subprocess.CalledProcessError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1
    print(json.dumps(result, sort_keys=True, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

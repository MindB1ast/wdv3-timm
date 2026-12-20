"""Synthetic same-account exposure only. Job containment is not access isolation.

One work deadline plus at most one bounded Job shutdown on failure. Assumes
responsive local file operations and OS calls. No transport or service is run.
"""

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack


ROLES = ("tag", "prepare", "search", "evaluate")
TIMEOUT = 20


def _identity(nonce):
    """Compare process TokenUser via a per-run digest, never print the SID."""
    api = ctypes.WinDLL("advapi32")
    user = ctypes.create_string_buffer(256)
    needed = ctypes.c_ulong()
    # GetCurrentProcessToken pseudo-handle, TokenUser starts with PSID.
    if not api.GetTokenInformation(ctypes.c_void_p(-4), 1, user, len(user),
                                   ctypes.byref(needed)):
        raise OSError("process token unavailable")
    sid = ctypes.c_void_p.from_buffer(user)
    if not sid.value or not api.IsValidSid(sid):
        raise OSError("invalid process identity")
    return hashlib.sha256(nonce + ctypes.string_at(sid, api.GetLengthSid(sid))).hexdigest()


def _local_temp():
    # Reject UNC, mapped drives and redirected ancestors before creating files.
    base = Path(os.environ["TEMP"])
    kernel = ctypes.WinDLL("kernel32")
    if (not base.is_absolute() or len(base.drive) != 2 or ".." in base.parts
            or kernel.GetDriveTypeW(base.anchor) != 3):  # DRIVE_FIXED
        raise OSError("local temporary directory required")
    for path in (*reversed(base.parents), base):
        if kernel.GetFileAttributesW(str(path)) & 0x400:  # reparse point or failure
            raise OSError("unsafe temporary directory")
    return base


def _targets(role):
    return (role, "manager", "extra", *(other for other in ROLES if other != role))


def _marker(nonce):
    return "WDV3_SYNTHETIC_" + nonce.hex().upper()


def _child():
    role, nonce_hex, parent, expected = json.load(sys.stdin)
    nonce = bytes.fromhex(nonce_hex)
    if (role not in ROLES or len(nonce) != 32 or _marker(nonce) in os.environ
            or _identity(nonce) != parent):
        return 2
    results = []
    for name in _targets(role):
        path = Path(f"{nonce.hex()}-{name}")
        try:
            with path.open("rb") as stream:
                data = stream.read(33)
        except PermissionError:
            results.append("denied")
        else:
            if hashlib.sha256(data).hexdigest() != expected[name]:
                return 2
            results.append("read")
    print(json.dumps(results))
    return 0


def _remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError
    return left


def _supervise(command, root, request, deadline, report):
    from audit.pod_stage_memory import _arm_job, _stop
    from manager.pod_local import _WindowsJob

    system = os.environ["SystemRoot"]
    env = dict(SystemRoot=system, WINDIR=system, TEMP=str(root), TMP=str(root))
    # File handles avoid pipe waits if a descendant inherits standard streams.
    with tempfile.TemporaryFile(dir=root) as source, tempfile.TemporaryFile(dir=root) as output:
        source.write(json.dumps(request).encode("ascii"))
        source.seek(0)
        _remaining(deadline)
        job = _WindowsJob()
        proc = None
        empty = False
        try:
            _arm_job(job)
            _remaining(deadline)
            report["cleanup"] = "unknown"
            proc = subprocess.Popen(
                command, cwd=root, env=env, close_fds=True,
                creationflags=0x00000004,  # CREATE_SUSPENDED, including venv redirector
                stdin=source, stdout=output, stderr=subprocess.DEVNULL,
            )
            job.attach(proc)  # Assign the original handle before resuming.
            status = proc.wait(timeout=_remaining(deadline))
            empty = job.active() == 0
            if not empty or status:
                raise ValueError("unexpected worker exit or descendant")
        finally:
            try:
                if proc is not None and not empty:
                    empty = _stop(job, proc)
                if empty:
                    report["cleanup"] = "confirmed"
            finally:
                job.close()
        _remaining(deadline)
        output.seek(0)
        raw = output.read(1025)
        if len(raw) > 1024:
            raise ValueError("oversized worker response")
        return json.loads(raw)


def _probe(root, role, nonce, identity, expected, deadline, report):
    command = [sys.executable, "-I", "-S", "-B", str(Path(__file__).absolute()), "--child"]
    reads = _supervise(command, root, [role, nonce.hex(), identity, expected], deadline, report)
    if (type(reads) is not list or len(reads) != len(_targets(role))
            or any(value not in ("read", "denied") for value in reads)):
        raise ValueError("invalid probe response")
    return reads


def _measure(report, deadline):
    nonce = secrets.token_bytes(32)
    identity = _identity(nonce)
    with ExitStack() as cleanup:
        marker = _marker(nonce)
        if marker in os.environ:
            raise ValueError("marker collision")
        os.environ[marker] = "synthetic"
        cleanup.callback(os.environ.pop, marker, None)
        root = Path(tempfile.mkdtemp(dir=_local_temp(), prefix="pod-canary-"))
        cleanup.callback(root.rmdir)
        expected = {}
        for name in (*ROLES, "manager", "extra"):
            path = root / f"{nonce.hex()}-{name}"
            data = secrets.token_bytes(32)
            with path.open("xb") as stream:
                cleanup.callback(path.unlink)
                stream.write(data)
            expected[name] = hashlib.sha256(data).hexdigest()
        for role in ROLES:
            control, manager, extra, *foreign = _probe(
                root, role, nonce, identity, expected, deadline, report)
            report["same_account_processes"] += 1
            report["parent_marker_absent"] += 1
            report["controls_read"] += control == "read"
            report["manager_read"] += manager == "read"
            report["extra_read"] += extra == "read"
            report["foreign_stores_read"] += foreign.count("read")


def audit(timeout=TIMEOUT):
    if not math.isfinite(timeout) or not 0 < timeout <= 120:
        raise ValueError("timeout must be in (0, 120]")
    deadline = time.monotonic() + timeout
    report = dict(status="unsupported", isolation_proven=False, same_account_processes=0,
                  cleanup="not_started", parent_marker_absent=0,
                  controls_read=0, manager_read=0, extra_read=0, foreign_stores_read=0)
    if sys.platform != "win32":
        return report
    try:
        _measure(report, deadline)
        _remaining(deadline)
    except (TimeoutError, subprocess.TimeoutExpired):
        report["status"] = "timeout"
    except Exception:
        report["status"] = "error"
    else:
        complete = (report["cleanup"] == "confirmed" and report["parent_marker_absent"] == 4
                    and report["same_account_processes"] == report["controls_read"]
                    == report["manager_read"] == report["extra_read"] == 4
                    and report["foreign_stores_read"] == 12)
        report["status"] = "same_account_exposure_reproduced" if complete else "inconclusive"
    if report["cleanup"] == "unknown":
        report["status"] = "unknown"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=TIMEOUT)
    args = parser.parse_args(argv)
    try:
        report = audit(args.timeout)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "same_account_exposure_reproduced" else 1


if __name__ == "__main__":
    raise SystemExit(_child() if sys.argv[1:] == ["--child"] else main())

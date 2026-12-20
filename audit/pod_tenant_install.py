"""One-shot offline install. Invoke the independently pinned file with -ISB."""

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import stat
import subprocess
import sys
import time


FILES = ("pod_cuda_image.py", "pod_cuda_linux.lock", "pod_standalone_bundle.py",
         "pod_standalone_models.py", "pod_tenant_install.py", "remote_package.py")
GIB = 1 << 30
RESERVE = 2 * GIB
SCHEMA = "pod-tenant-install-v1"


def _require(condition):
    if not condition:
        raise ValueError("refused")


def _host(seconds):
    _require(sys.platform == "linux" and platform.machine() == "x86_64"
             and sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 11)
             and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode
             and 0 < os.getuid() == os.geteuid() and os.getgid() == os.getegid()
             and 0 not in os.getgroups() and os.getgid() != 0)
    caps = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text(
        encoding="ascii", errors="replace").splitlines() if line.startswith("Cap"))
    _require(all(int(caps[key], 16) == 0 for key in ("CapEff", "CapPrm", "CapAmb")))
    libc, version = os.confstr("CS_GNU_LIBC_VERSION").split()
    _require(libc == "glibc" and tuple(map(int, version.split("."))) >= (2, 28))
    # -S on 3.11 hides a venv from sys.prefix.
    exe = Path(sys.executable)
    for folder in (exe.parent, exe.parent.parent):
        _require(not os.path.lexists(folder / "pyvenv.cfg"))
    import resource

    os.umask(0o077)
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    for name, cap in ((resource.RLIMIT_CORE, 0), (resource.RLIMIT_CPU, seconds),
                      (resource.RLIMIT_FSIZE, 4 * GIB), (resource.RLIMIT_NOFILE, 1024)):
        soft, hard = resource.getrlimit(name)
        limit = min(v for v in (soft, hard, cap) if v != resource.RLIM_INFINITY)
        resource.setrlimit(name, (limit, limit))


def _private(path):
    for parent in (*reversed(path.parents), path):
        info = parent.lstat()
        _require(stat.S_ISDIR(info.st_mode) and info.st_uid in (0, os.getuid())
                 and not info.st_mode & 0o022)
    _require(info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700)


def _exact(folder, names):
    missing = set(names)
    with os.scandir(folder) as entries:
        for entry in entries:
            missing.remove(entry.name)
    _require(not missing)


def _check_pin(check):
    _exact(check, ["audit"])
    folder = check / "audit"
    _private(folder)
    _exact(folder, FILES)
    digest = hashlib.sha256()
    for name in FILES:
        path = folder / name
        info = path.lstat()
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                 and info.st_uid == os.getuid() and not info.st_mode & 0o022
                 and 0 < info.st_size <= 2 << 20)
        pin = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update(f"{pin}  audit/{name}\n".encode("ascii"))
    return digest.hexdigest()


def _readonly(folder):
    pending = [folder]
    count = size = 0
    while pending:
        path = pending.pop()
        info = path.lstat()
        _require(info.st_uid in (0, os.getuid()) and not info.st_mode & 0o222)
        if stat.S_ISDIR(info.st_mode):
            with os.scandir(path) as entries:
                for entry in entries:
                    count += 1
                    _require(count <= 4096)
                    pending.append(Path(entry.path))
        else:
            size += info.st_size
            _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and size <= 16 * GIB)


def _space(root, minimum):
    fs = os.statvfs(root)
    _require(fs.f_bavail * fs.f_frsize >= minimum and fs.f_favail >= 1024)


def _remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError
    return left


def _leader_ok(pid, deadline):
    # Keep the leader waitable until the last possible group signal. Reaping
    # first could allow the numeric PGID to be reused by an unrelated job.
    while True:
        _remaining(deadline)
        event = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if event is not None:
            return event.si_code == os.CLD_EXITED and event.si_status == 0
        time.sleep(min(0.05, _remaining(deadline)))


def _cleanup(proc):
    end = time.monotonic() + 5
    signalled = True
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except (Exception, KeyboardInterrupt):
        signalled = False
    try:
        proc.wait(timeout=_remaining(end))
        while True:
            _remaining(end)
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                return signalled
            time.sleep(min(0.05, _remaining(end)))
    except (Exception, KeyboardInterrupt):
        return False


class _CleanupUnknown(Exception):
    pass


def _run(args, work, deadline):
    env = dict(PATH="/usr/bin:/bin", HOME=str(work), TMPDIR=str(work),
               PIP_CONFIG_FILE="/dev/null", HF_HUB_OFFLINE="1",
               YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    _remaining(deadline)
    proc = subprocess.Popen(args, cwd=work, env=env, start_new_session=True,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        _require(_leader_ok(proc.pid, deadline))
        remaining = _remaining(deadline)
    except ChildProcessError as exc:
        # Ownership no longer established: never signal a recycled PID.
        raise _CleanupUnknown from exc
    except (Exception, KeyboardInterrupt) as exc:
        if not _cleanup(proc):
            raise _CleanupUnknown from exc
        raise
    try:
        _require(proc.wait(timeout=min(remaining, 5)) == 0)
    except (Exception, KeyboardInterrupt) as exc:
        raise _CleanupUnknown from exc
    _remaining(deadline)


# Isolated Python never searches cwd. Bind the namespace explicitly so even
# a regular site package named audit cannot supersede the checked directory.
VERIFY = """
import sys, types
audit = types.ModuleType('audit')
audit.__path__ = [sys.argv[1]]
sys.modules['audit'] = audit
from audit import pod_standalone_bundle as code, pod_standalone_models as models
code.verify(sys.argv[2], expected_manifest_sha256=sys.argv[3])
models.verify(sys.argv[4], expected_manifest_sha256=sys.argv[5])
"""
RUNTIME = """
if sys.prefix != sys.argv[6] or sys.prefix == sys.base_prefix:
    raise ValueError
code.check_runtime()
"""
ORIGINS = """
from pathlib import Path

def origin(module, root, relative=None):
    path = Path(module.__file__).resolve(strict=True)
    if not path.is_file() or not path.is_relative_to(root):
        raise ValueError
    if relative is not None and path != root / relative:
        raise ValueError
"""
IMPORTS = ORIGINS + """
import sys, sysconfig
if sys.prefix != sys.argv[1] or sys.prefix == sys.base_prefix:
    raise ValueError
app = Path(sys.argv[2])
site = Path(sysconfig.get_path("purelib")).resolve(strict=True)
if not site.is_relative_to(Path(sys.prefix)):
    raise ValueError
sys.path.insert(0, sys.argv[2])
import cv2, fastapi, uvicorn, torch, torchvision, starlette.responses
import wdv3_server.standalone, wdv3_server.tenant_series, wdv3_server.inference_core
import Scripts.optimizer_executor, manager.optimizer_contract
from Scripts.optimizer_executor import _runtime
from manager.optimizer_contract import validate_profile
from starlette.responses import Response
for module in (cv2, fastapi, uvicorn, torch, torchvision, starlette.responses):
    origin(module, site)
for name in ("wdv3_server.standalone", "wdv3_server.tenant_series",
             "wdv3_server.inference_core", "Scripts.optimizer_executor",
             "manager.optimizer_contract"):
    origin(sys.modules[name], app, name.replace(".", "/") + ".py")
origin(_runtime, app, "comfy_persistent_runtime.py")
"""


def _venv_files(venv):
    _private(venv)
    _require(stat.S_ISDIR((venv / "bin").lstat().st_mode))
    for path in (venv / "bin/python", venv / "pyvenv.cfg"):
        info = path.lstat()
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.getuid())
    _require(os.access(venv / "bin/python", os.X_OK))


def _root(raw):
    _require(len(raw) <= 1024 and re.fullmatch(r"(/[A-Za-z0-9_][A-Za-z0-9_.-]*)+", raw))
    return Path(raw)


def _reason(exc):
    if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
        return "timeout"
    if isinstance(exc, KeyboardInterrupt):
        return "interrupted"
    return "refused"


def install(argv):
    stage = "arguments"
    try:
        raw, check_pin, code_pin, model_pin, duration = argv
        root = _root(raw)
        for pin in (check_pin, code_pin, model_pin):
            _require(re.fullmatch("[0-9a-f]{64}", pin))
        _require(re.fullmatch("[1-9][0-9]{0,3}", duration) and int(duration) <= 7200)
        deadline = time.monotonic() + int(duration)
        stage = "host"
        _host(int(duration))
        check = Path(__file__).parent.parent
        stage = "operator"
        _require(check.is_absolute() and Path(__file__) == check / "audit/pod_tenant_install.py"
                 and check != root and check not in root.parents and root not in check.parents)
        _private(check)
        _require(_check_pin(check) == check_pin)
        stage = "layout"
        _private(root)
        _exact(root, ("standalone", "models"))
        bundle, models = root / "standalone", root / "models"
        work, venv = root / ".install", root / "wdv3-venv"
        python = venv / "bin/python"
        # Exclusive, persistent claim. Never remove this on failure.
        _remaining(deadline)
        work.mkdir(mode=0o700)
        stage = "inputs"
        _readonly(bundle)
        _readonly(models)
        _space(root, 16 * GIB)
        verify = [check / "audit", bundle, code_pin, models, model_pin]
        base = [sys.executable, "-ISB"]
        isolated = [python, "-IB"]
        pip = [*isolated, "-m", "pip", "--disable-pip-version-check", "--no-input",
               "--no-cache-dir"]
        stage = "verify"
        _run([*base, "-c", VERIFY, *verify], work, deadline)
        stage = "venv"
        _remaining(deadline)
        venv.mkdir(mode=0o700)
        _run([*base, "-m", "venv", "--copies", "--without-pip", venv], work, deadline)
        _venv_files(venv)
        stage = "ensurepip"
        _run([*isolated, "-m", "ensurepip", "--default-pip"], work, deadline)
        stage = "install"
        _run([*pip, "install", "--no-index", "--no-deps", "--force-reinstall",
              "--only-binary=:all:", "--require-hashes", "--no-compile",
              "--find-links", bundle / "wheels", "-r", bundle / "requirements-cuda.lock"],
             work, deadline)
        stage = "pip_check"
        _space(root, RESERVE)
        _run([*pip, "check"], work, deadline)
        stage = "runtime"
        _require(_check_pin(check) == check_pin)
        _run([*isolated, "-c", VERIFY + RUNTIME, *verify, venv], work, deadline)
        stage = "imports"
        _run([*isolated, "-c", IMPORTS, venv, bundle / "app"], work, deadline)
        stage = "final"
        _venv_files(venv)
        _readonly(bundle)
        _readonly(models)
        _require(_check_pin(check) == check_pin)
        _run([*base, "-c", VERIFY, *verify], work, deadline)
        _space(root, RESERVE)
        _remaining(deadline)
        return dict(schema=SCHEMA, ok=True, check_sha256=check_pin,
                    standalone_sha256=code_pin, models_sha256=model_pin,
                    python="3.11", cuda="12.6", runtime_checked=True, imports_checked=True)
    except _CleanupUnknown as exc:
        return dict(schema=SCHEMA, ok=False, stage=stage, reason=_reason(exc.__cause__),
                    cleanup_confirmed=False, retryable=False)
    except (Exception, KeyboardInterrupt) as exc:
        return dict(schema=SCHEMA, ok=False, stage=stage, reason=_reason(exc), retryable=False)


def main(argv):
    receipt = install(argv)
    # No buffered stdout to flush again during interpreter shutdown.
    try:
        line = (json.dumps(receipt, sort_keys=True) + "\n").encode("ascii")
        if os.write(1, line) != len(line):
            return 2
    except (OSError, KeyboardInterrupt):
        return 2
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

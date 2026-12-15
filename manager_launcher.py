"""Dependency-free entry point shared by Windows, CLI and the local ComfyUI bridge."""

import argparse
import hashlib
import os
import subprocess
import sys
import venv
from pathlib import Path

from manager.locking import locked

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv-manager"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
LOCK = ROOT / "manager/requirements.txt"


def install():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Python 3.12 is required. Run: uv python install 3.12")
    marker = ENV / ".manager-installed"
    fingerprint = hashlib.sha256(LOCK.read_bytes() + sys.version.encode()).hexdigest()
    verify = """import sys,importlib.metadata as m
from pathlib import Path
import fastapi,uvicorn,httpx,PIL
if sys.version_info[:2]!=(3,12) or sys.prefix==sys.base_prefix:sys.exit(1)
for line in Path('manager/requirements.txt').read_text().splitlines():
    name,version=line.split('==')
    if m.version(name)!=version:sys.exit(1)
"""
    if (
        PYTHON.is_file()
        and (ENV / "pyvenv.cfg").is_file()
        and subprocess.run(
            [PYTHON, "-B", "-c", verify], cwd=ROOT, check=False, capture_output=True
        ).returncode
        == 0
    ):
        if not marker.exists() or marker.read_text() != fingerprint:
            marker.write_text(fingerprint)
        return False
    print("Installing WDV3 Manager dependencies...", flush=True)
    if ENV.exists() and not (ENV / "pyvenv.cfg").exists() and any(ENV.iterdir()):
        raise RuntimeError(f"Expected a virtual environment at {ENV}")
    marker.unlink(missing_ok=True)
    if (
        not PYTHON.is_file()
        or subprocess.run(
            [
                PYTHON,
                "-c",
                "import sys;sys.exit(sys.version_info[:2]!=(3,12) or sys.prefix==sys.base_prefix)",
            ],
            check=False,
        ).returncode
    ):
        venv.EnvBuilder(with_pip=True).create(ENV)
    subprocess.run([PYTHON, "-m", "ensurepip", "--upgrade"], check=True)
    subprocess.run(
        [
            PYTHON,
            "-m",
            "pip",
            "--disable-pip-version-check",
            "install",
            "--only-binary=:all:",
            "-r",
            LOCK,
        ],
        check=True,
    )
    subprocess.run([PYTHON, "-m", "pip", "check"], check=True)
    marker.write_text(fingerprint)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--install", action="store_true")
    args, rest = parser.parse_known_args()
    os.chdir(ROOT)
    for var in (
        "PYTHONHOME",
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "PIP_TARGET",
        "PIP_PREFIX",
        "PIP_USER",
    ):
        os.environ.pop(var, None)
    with locked(ROOT / ".manager-install.lock", 240):
        install()
    return subprocess.call(
        [
            PYTHON,
            "-B",
            "-m",
            "manager",
            "--install" if args.install else "--launch",
            *rest,
        ]
    )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(
            f"WDV3 Manager: {exc}. Check Python 3.12, network and permissions, then retry."
        )

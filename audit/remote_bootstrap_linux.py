"""Standalone stdin payload; remote_bootstrap.script appends main(plan)."""

import hashlib
import io
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tempfile
import urllib.request
import zipfile


_PROBE = r"""
import importlib
from importlib import metadata
import json
from pathlib import Path
import platform
import sys

def require(ok, code):
    if not ok:
        sys.exit(code)

data = json.loads(sys.argv[1])
root = Path.cwd() / data["python"]
venv = root.parent.parent
require(platform.python_version() == data["python_version"] and
        Path(sys.executable) == root and Path(sys.prefix) == venv and
        Path(sys.base_prefix).resolve().is_relative_to(venv / ".managed"), 21)
for name, version in data["versions"].items():
    dist = metadata.distribution(name)
    require(dist.version == version and
            dist.locate_file("").resolve().is_relative_to(venv), 22)
    files = dist.files
    require(files and all(f.locate().is_file() for f in files if f.suffix != ".pyc"), 22)
aliases = {"pillow": "PIL"}
for name in data["direct"]:
    module = importlib.import_module(aliases.get(name, name.replace("-", "_")))
    require(Path(module.__file__).resolve().is_relative_to(venv), 23)

import torch, torchvision
require(torch.__version__ == data["versions"]["torch"] and
        torchvision.__version__ == data["versions"]["torchvision"] and
        torch.version.cuda == data["cuda"] and torch.cuda.is_available() and
        torch.cuda.device_count() == 1, 24)
x = torch.arange(16, device="cuda").reshape(4, 4)
require(x.device.type == "cuda" and (x.flip(1) * x).sum().item() == 1200, 25)
torch.cuda.synchronize()
"""


def _extract_uv(data, wheel, path):
    if hashlib.sha256(wheel).hexdigest() != data["uv_sha256"]:
        raise SystemExit("uv checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
        binary = archive.read("uv-" + data["uv_version"] + ".data/scripts/uv")
    with path.open("xb") as stream:
        stream.write(binary)
    path.chmod(0o700)


def _download_uv(data, path):
    url = data["sources"]["uv"]
    with urllib.request.urlopen(url, timeout=45) as response:
        if response.geturl() != url:
            raise SystemExit("unexpected uv redirect")
        _extract_uv(data, response.read(24 * 1024**2), path)


def _run(args, env, phase):
    result = subprocess.run(args, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode:
        raise SystemExit(phase + " failed (exit %d)" % result.returncode)


def _install(data, root, work, env):
    uv = work / "uv"
    _download_uv(data, uv)
    cmd = [str(uv), "--no-config", "--no-progress"]
    env = dict(env, UV_PYTHON_INSTALL_DIR=str(root / ".managed"),
               UV_CACHE_DIR=str(work / "cache"), UV_HTTP_RETRIES="0")
    _run(cmd + ["venv", "--managed-python", "--python", data["python_version"],
                "--allow-existing", str(root)], env, "managed Python")
    python = str(Path.cwd() / data["python"])
    wheels = data["sources"]["cu126"]
    install = cmd + ["pip", "install", "--python", python, "--no-python-downloads",
                     "--only-binary", ":all:", "--no-deps"]
    requirements = work / "cu126.txt"
    with requirements.open("x", encoding="ascii") as stream:
        for name, url in wheels.items():
            wheel, digest = url.split("#sha256=")
            stream.write(f"{name} @ {wheel} --hash=sha256:{digest}\n")
    _run(install + ["--no-index", "--require-hashes", "-r", str(requirements)],
         env, "cu126 installation")
    pins = [f"{name}=={version}" for name, version in data["versions"].items()
            if name not in wheels]
    _run(install + ["--default-index", data["sources"]["pypi"], *pins], env, "PyPI installation")
    _run(cmd + ["--offline", "pip", "check", "--python", python], env, "dependency check")


def _environment_base():
    base = Path.cwd() / ".wdv3-env"
    base.mkdir(mode=0o700, exist_ok=True)
    if base.is_symlink() or base.stat().st_uid != os.getuid() or base.stat().st_mode & 0o022:
        raise SystemExit("unsafe environment directory")
    return base


def _prepare(data):
    key = data["recipe_sha256"]
    base = _environment_base()
    root = base / key
    python = root / "bin/python"
    marker = root / ".ready"
    try:
        root.mkdir(mode=0o700)
        reused = False
    except FileExistsError:
        reused = True
        if (root.is_symlink() or marker.is_symlink() or not marker.is_file()
                or marker.stat().st_size != len(key)
                or marker.read_bytes() != key.encode()):
            raise SystemExit("incomplete environment")

    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp)
        env = dict(HOME=tmp, TMPDIR=tmp, PATH="/usr/bin:/bin", LANG="C.UTF-8",
                   HF_HUB_OFFLINE="1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                   YOLO_CONFIG_DIR=tmp, MPLCONFIGDIR=tmp)
        for name in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"):
            if name in os.environ:
                env[name] = os.environ[name]
        if not reused:
            _install(data, root, work, env)
        managed = root / ".managed"
        if (managed.is_symlink() or not managed.is_dir() or python.parent.is_symlink()
                or not (root / "pyvenv.cfg").is_file()
                or not python.is_file() or managed not in python.resolve().parents):
            raise SystemExit("invalid managed interpreter")
        _run([str(python), "-I", "-B", "-c", _PROBE, json.dumps(data)], env,
             "runtime probe")
    if not reused:
        with marker.open("xb") as stream:
            stream.write(key.encode())
    return dict(ready=True, recipe_sha256=key, python=data["python"], reused=reused)


def _expired(*_):
    raise SystemExit("bootstrap timeout")


def main(data):
    try:
        if (sys.platform != "linux" or platform.machine() != "x86_64"
                or not sys.flags.isolated or Path.cwd() != Path.home().resolve()):
            raise SystemExit("requires isolated Linux x86_64 in HOME")
        os.umask(0o077)
        signal.signal(signal.SIGALRM, _expired)
        signal.alarm(data["timeout_s"])
        print(json.dumps(_prepare(data)))
    except Exception:
        raise SystemExit("bootstrap I/O or installation error") from None

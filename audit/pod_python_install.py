"""Offline installer, distributed as install.py. Verify the script before running.

Linux x86_64, glibc >= 2.28, unprivileged user, system Python >= 3.10:
python3 -ISB /path/to/pack/install.py --manifest-sha256 HEX --output "$HOME/runtime"
Use a trusted Linux parent and a fresh name. Allow space for a temporary copy
of all wheels. Append --cuda-smoke to require a working NVIDIA device.
On success use "$HOME/runtime/venv/bin/python" directly; do not move the tree.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile


LOCK = "requirements-cuda.lock"
BASE = {"python.tar.gz", LOCK, "install.py"}
HEX = r"[0-9a-fA-F]{64}"
PIN = re.compile(r"([a-z0-9]+(?:-[a-z0-9]+)*)==([0-9][a-z0-9.+]*) --hash=sha256:(" + HEX + ")")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_host():
    require(sys.version_info >= (3, 10) and sys.platform == "linux"
            and os.uname().machine == "x86_64" and sys.maxsize > 2**32,
            "requires Linux x86_64 and Python 3.10+")
    require(os.getuid() == os.geteuid() != 0, "requires an unprivileged user")
    libc = re.fullmatch(r"glibc (\d+)\.(\d+)", os.confstr("CS_GNU_LIBC_VERSION") or "")
    require(libc and tuple(map(int, libc.groups())) >= (2, 28), "requires glibc >= 2.28")


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate manifest key")
    return obj


def directory(path):
    require(".." not in path.parts and path.resolve(strict=True) == path
            and stat.S_ISDIR(path.lstat().st_mode), "expected a real directory without links")


def regular(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "expected a regular pack file")


def manifest(pack, expected):
    directory(pack)
    path = pack / "manifest.json"
    regular(path)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected.lower(), "manifest hash mismatch")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    require(isinstance(data, dict) and data.keys() == {"schema", "release_sha256", "files"}
            and data["schema"] == "wdv3-python-cu126-v1"
            and isinstance(data["release_sha256"], str)
            and re.fullmatch(HEX, data["release_sha256"]), "invalid manifest")
    files = data["files"]
    require(isinstance(files, dict) and BASE < files.keys(), "missing pack components")
    wheels = files.keys() - BASE
    require(all(re.fullmatch(r"wheels/[A-Za-z0-9][A-Za-z0-9_.+-]*\.whl", w) for w in wheels)
            and all(isinstance(h, str) and re.fullmatch(HEX, h) for h in files.values()),
            "invalid filename or digest")
    directory(pack / "wheels")
    require({p.name for p in pack.iterdir()} == BASE | {"manifest.json", "wheels"}
            and {"wheels/" + p.name for p in (pack / "wheels").iterdir()} == wheels,
            "unexpected or missing pack entries")
    return data


def stage_pack(pack, stage, files):
    (stage / "wheels").mkdir()
    for name, digest in files.items():
        regular(pack / name)
        sha = hashlib.sha256()
        with (pack / name).open("rb") as src, (stage / name).open("xb") as dst:
            while block := src.read(1024 * 1024):
                sha.update(block)
                dst.write(block)
        require(sha.hexdigest() == digest.lower(), "pack file hash mismatch")

    # --no-index alone still allows URLs and nested requirement files.
    remaining = files.keys() - BASE
    seen = set()
    for line in (stage / LOCK).read_text(encoding="ascii").splitlines():
        pin = PIN.fullmatch(line)
        require(pin and pin[1] not in seen, "invalid or duplicate lock pin")
        seen.add(pin[1])
        prefix = "wheels/" + pin[1].replace("-", "_") + "-" + pin[2] + "-"
        matches = [w for w in remaining if w.lower().startswith(prefix)
                   and files[w].lower() == pin[3].lower()]
        require(len(matches) == 1, "missing or ambiguous locked wheel")
        remaining.remove(matches[0])
    require(not remaining, "unlocked wheels")


def link_target(path, target):
    # Canonicalize before creating links: never interpret '..' through a link.
    require(target and not target.startswith("/") and "\\" not in target, "unsafe link")
    parts = list(path.parent.parts)
    for part in target.split("/"):
        if part == "..":
            require(len(parts) > 1, "link escapes python/")
            parts.pop()
        elif part not in ("", "."):
            parts.append(part)
    return os.path.relpath(Path(*parts), path.parent)


def unpack(archive, output):
    """Extract only into the fresh private tree. No tar metadata or link traversal."""
    seen = set()
    links = {}
    with tarfile.open(archive, "r|gz") as stream:
        for item in stream:
            parts = item.name.split("/")
            require(parts[0] == "python" and not {"", ".", ".."}.intersection(parts)
                    and "\\" not in item.name and item.name not in seen, "unsafe archive path")
            seen.add(item.name)
            path = Path(*parts)
            dest = output / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            if item.isdir():
                dest.mkdir(exist_ok=True)
            elif item.issym():
                links[dest] = link_target(path, item.linkname)
            elif item.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and not item.sparse:
                with stream.extractfile(item) as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                dest.chmod(0o700 if item.mode & 0o111 else 0o600)
            else:
                raise ValueError("unsupported tar entry")
    # Any member below a symlink already created a directory at that name;
    # symlink_to fails rather than replacing it.
    for dest, target in links.items():
        dest.symlink_to(target)
    for dest in links:
        require(dest.resolve().is_relative_to(output / "python"), "unsafe resolved link")
    exe = output / "python/bin/python3.11"
    require(stat.S_ISREG(exe.lstat().st_mode) and os.access(exe, os.X_OK), "missing Python")
    return exe


PROBE = """
import sys
if sys.version_info[:2] != (3, 11) or sys.prefix == sys.base_prefix:
    raise RuntimeError("expected Python 3.11 venv")
import fastapi, timm, torch, torchvision
if (torch.__version__, torchvision.__version__, torch.version.cuda) != (
        "2.7.1+cu126", "0.22.1+cu126", "12.6"):
    raise RuntimeError("unexpected torch/torchvision/CUDA versions")
if sys.argv[1] == "cuda":
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    a = torch.tensor([[1., 2.], [3., 4.]], device="cuda:0")
    result = torch.mm(a, a)
    torch.cuda.synchronize(0)
    if not result.is_cuda or result.cpu().tolist() != [[7., 10.], [15., 22.]]:
        raise RuntimeError("CUDA matrix check failed")
"""


def setup(exe, output, stage, cuda):
    env = {"HOME": str(stage), "TMPDIR": str(stage), "PATH": "/usr/bin:/bin",
           "LANG": "C.UTF-8", "PIP_CONFIG_FILE": os.devnull, "PIP_NO_INDEX": "1",
           "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_CACHE_DIR": "1",
           "HF_HUB_OFFLINE": "1"}

    def run(python, *args):
        subprocess.run([python, "-IB", *args], env=env, cwd=stage, check=True,
                       stdin=subprocess.DEVNULL)

    venv = output / "venv"
    run(exe, "-m", "venv", "--copies", venv)
    python = venv / "bin/python"
    run(python, "-m", "pip", "install", "--no-deps", "--require-hashes", "--no-index",
        "--no-cache-dir", "--only-binary=:all:", "--find-links", "wheels", "-r", LOCK)
    run(python, "-m", "pip", "check")
    run(python, "-c", PROBE, "cuda" if cuda else "imports")


def install(pack, digest, output, cuda):
    data = manifest(pack, digest)
    output = output.absolute()
    directory(output.parent)
    require(not output.is_relative_to(pack), "output inside pack")
    output.mkdir(mode=0o700)
    try:
        info = output.lstat()
        require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700,
                "private Linux output required")
        with tempfile.TemporaryDirectory(dir=output) as temp:
            stage = Path(temp)
            stage_pack(pack, stage, data["files"])
            exe = unpack(stage / "python.tar.gz", output)
            setup(exe, output, stage, cuda)
    except BaseException:
        shutil.rmtree(output)
        raise
    return {"release_sha256": data["release_sha256"], "imports": "passed",
            "cuda_smoke": "passed" if cuda else "unverified"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuda-smoke", action="store_true")
    args = parser.parse_args()
    check_host()
    os.umask(0o077)
    script = Path(__file__).absolute()
    require(script.name == "install.py", "run the packaged install.py")
    print(json.dumps(install(script.parent, args.manifest_sha256, args.output, args.cuda_smoke)))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as exc:
        sys.exit(f"installation failed: {exc}")

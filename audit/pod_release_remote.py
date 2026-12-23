from __future__ import annotations
import argparse
from contextlib import contextmanager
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
import time
import uuid

IMAGE = Path("/usr/local")
HEX = re.compile(r"[0-9a-f]{64}")
MAX_RUNTIME_BYTES = 4 << 30
MAX_RUNTIME_FILES = 100_000
GENERATED = ("python", "venv", ".unpack")
REQUIRED = {"python.tar.gz", "requirements-cuda.lock"}


def required(manifest):
    return REQUIRED if "python.tar.gz" in manifest else {"requirements-cuda.lock"}

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def relname(name):
    if (not isinstance(name, str) or not name
            or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", n)
                   or n in (".", "..") for n in name.split("/"))):
        raise ValueError(f"unsafe relative path: {name!r}")
    return name

def manifest_check(m, pin):
    if not isinstance(pin, str) or not HEX.fullmatch(pin):
        raise ValueError("invalid pin")
    if not isinstance(m, dict) or hashlib.sha256(canonical(m)).hexdigest() != pin:
        raise ValueError("manifest pin mismatch")
    for p, h in m.items():
        relname(p)
        if p not in required(m) and not p.startswith(("app/", "models/")):
            raise ValueError(f"unexpected payload path: {p}")
        if ".cache" in p.split("/") or "__pycache__" in p.split("/"):
            raise ValueError(f"cache is not deploy payload: {p}")
        if not isinstance(h, str) or not HEX.fullmatch(h):
            raise ValueError("invalid file digest")
    if not (required(m) <= m.keys() and any(p.startswith("app/") for p in m)
            and any(p.startswith("models/") for p in m)):
        raise ValueError("incomplete release manifest")

def strict_file(root, name):
    p = root
    for part in relname(name).split("/"):
        p = p / part
        if p.is_symlink():
            raise ValueError(f"link in payload: {p}")
    if not stat.S_ISREG(p.stat().st_mode):
        raise ValueError(f"not regular file: {p}")
    return p

def tree_payload(r, m):
    actual = set(required(m))
    # Reject unexpected root entries as well. Manifest is checked independently.
    allowed_root = {*actual, "app", "models", "manifest.json", "READY", *GENERATED}
    for p in r.iterdir():
        if p.name not in allowed_root or p.is_symlink():
            raise ValueError(f"unexpected release entry: {p}")
    for ns in ("app", "models"):
        folder = r / ns
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError(f"missing content directory: {ns}")
        for p in folder.rglob("*"):
            if p.is_symlink():
                raise ValueError(f"link in tree: {p}")
            if p.is_file():
                actual.add(p.relative_to(r).as_posix())
            elif not p.is_dir():
                raise ValueError(f"special file: {p}")
    if actual != set(m):
        raise ValueError("payload inventory mismatch")
    for name, wanted in m.items():
        if sha(strict_file(r, name)) != wanted:
            raise ValueError(f"payload SHA mismatch: {name}")

def unpack_python(r):
    dest = r / ".unpack"
    dest.mkdir(mode=0o700)  # fresh; no following existing directory
    with tarfile.open(r / "python.tar.gz", "r:gz") as t:
        members = []
        seen = set()
        total = 0
        # validate the entire list before extracting a single member
        for member in t:
            name = member.name.rstrip("/")
            if not (name == "python" or name.startswith("python/")):
                raise ValueError("archive root must be python/")
            if name in seen or not (member.isdir() or member.isreg() or member.issym()):
                raise ValueError("duplicate or non-regular archive member")
            if member.issym() and member.linkname.startswith("/"):
                raise ValueError("absolute archive link")
            if member.size < 0:
                raise ValueError("invalid archive size")
            seen.add(name)
            total += member.size
            if len(seen) > MAX_RUNTIME_FILES or total > MAX_RUNTIME_BYTES:
                raise ValueError("archive expansion limit")
            members.append(member)
        if "python/bin/python3.11" not in seen:
            raise ValueError("missing Python interpreter")
        # The pinned distribution includes relative links such as bin/python.
        t.extractall(dest, members=members, filter="data")
    exe = strict_file(dest, "python/bin/python3.11")
    if not os.access(exe, os.X_OK):
        raise ValueError("Python binary not executable")
    os.rename(dest / "python", r / "python")
    dest.rmdir()

def env_for(root, r):
    # No inherited PYTHONPATH/PIP_*; trusted system dynamic loader/Image.
    return {**{k: os.environ[k] for k in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")
               if k in os.environ}, "PATH": "/usr/bin:/bin", "HOME": str(root / "home"),
            "TMPDIR": str(root / "tmp"), "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1", "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1", "YOLO_OFFLINE": "true",
            "YOLO_AUTOINSTALL": "false"}

def run(argv, env, cwd, timeout=1800):
    subprocess.run([str(x) for x in argv], env=env, cwd=cwd,
                   check=True, timeout=timeout, stdout=sys.stderr, stdin=subprocess.DEVNULL)

def timed(times, phase, func, *args):
    start = time.monotonic()
    try:
        return func(*args)
    finally:
        times[phase] = round(time.monotonic() - start, 3)


def install(root, r):
    times = {}
    start = time.monotonic()
    unpack_python(r)
    p = r / "python/bin/python3.11"
    env = env_for(root, r)
    run([p, "-I", "-B", "-c",
         "import sys,platform; assert platform.python_implementation()=='CPython' and sys.version_info[:2]==(3,11)"],
        env, r, 30)
    # Venv MUST be constructed in the final release directory (absolute shebangs).
    run([p, "-I", "-B", "-m", "venv", "--copies", r / "venv"], env, r)
    times["python_venv_s"] = round(time.monotonic() - start, 3)
    v = r / "venv/bin/python"
    timed(times, "pip_install_s", run, [v, "-B", "-m", "pip", "--isolated", "--disable-pip-version-check",
         "--no-input", "--no-cache-dir", "install", "--require-hashes",
         "--only-binary=:all:", "--extra-index-url",
         "https://download.pytorch.org/whl/cu126", "-r", r / "requirements-cuda.lock"],
        env, r)
    timed(times, "pip_check_s", run, [v, "-B", "-m", "pip", "--isolated", "check"], env, r)
    return times

def probe(root, r, owner):
    # Runtime proof, not just device enumeration or a CPU import.
    code = ("import sys,torch;"
            "from wdv3_server.inference import Inference;"
            "from audit.pod_batch_worker import baseline_profile;"
            "from pathlib import Path;"
            "baseline_profile(Path('../models'));"
            "assert sys.version_info[:2]==(3,11) and torch.version.cuda=='12.6';"
            "assert torch.cuda.is_available() and torch.cuda.device_count()==1;"
            "x=torch.ones(8,device='cuda');"
            "assert (x+x).sum().item()==16;"
            "torch.cuda.synchronize();"
            "print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))")
    exe = IMAGE / "bin/python3.11" if owner == IMAGE else owner / "venv/bin/python"
    if owner != IMAGE:
        code = "import sys; assert sys.version_info[:3]==(3,11,17);" + code
    run([exe, "-B", "-c", code], env_for(root,r), r / "app", 120)


def image_sha(manifest):
    lock = strict_file(IMAGE, "share/wdv3/requirements-cuda.lock")
    if sha(lock) != manifest["requirements-cuda.lock"]:
        raise ValueError("runtime lock mismatch")
    exe = strict_file(IMAGE, "bin/python3.11")
    check = """import sys, importlib.metadata as md
if sys.version_info[:2] != (3, 11): raise SystemExit('wrong runtime Python')
for line in open(sys.argv[1], encoding='ascii'):
    name, version = line.split()[0].split('==')
    if md.version(name) != version: raise SystemExit('runtime version mismatch: ' + name)
"""
    run([exe, "-I", "-B", "-c", check, lock], {"PATH": "/usr/bin:/bin"}, IMAGE, 60)
    return hashlib.sha256(canonical([sha(exe), built_sha(IMAGE)])).hexdigest()

def built_sha(r):
    rows = []
    for ns in (("lib/python3.11",) if r == IMAGE else ("python", "venv")):
        base = r / ns
        if not base.is_dir() or base.is_symlink():
            raise ValueError(f"missing generated tree: {ns}")
        for p in sorted(base.rglob("*")):
            rel = p.relative_to(r).as_posix()
            if p.is_symlink():
                target = os.readlink(p)
                resolved = p.resolve(strict=True)
                if not resolved.is_relative_to(r.resolve()):
                    raise ValueError(f"external generated link: {rel}")
                rows.append([rel, "link", target])
            elif p.is_file():
                rows.append([rel, stat.S_IMODE(p.stat().st_mode), sha(p)])
            elif p.is_dir():
                rows.append([rel, "dir", stat.S_IMODE(p.stat().st_mode)])
            else:
                raise ValueError(f"special generated file: {rel}")
    return hashlib.sha256(canonical(rows)).hexdigest()

def sync_dir(p):
    fd = os.open(p, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def atomic_bytes(p, raw):
    name = p.parent / ".release-stage"
    fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, p)
        sync_dir(p.parent)
    finally:
        name.unlink(missing_ok=True)

def current_target(root):
    p = root / "current"
    if p.is_symlink():
        target = p.resolve(strict=True)
        if target.parent != (root / "releases").resolve() or not HEX.fullmatch(target.name):
            raise ValueError("unexpected current target")
        return target
    if p.exists():
        raise ValueError("current must be a symlink")
    return None

def switch(root, r):
    tmp = root / (".current-" + uuid.uuid4().hex)
    os.symlink(str(r), tmp, target_is_directory=True)
    try:
        os.replace(tmp, root / "current")
        sync_dir(root)
    finally:
        tmp.unlink(missing_ok=True)

def release_manifest(r):
    data = json.loads(strict_file(r, "manifest.json").read_bytes(), object_pairs_hook=unique_mapping)
    manifest_check(data, r.name)
    return data


def environment(r, manifest):
    """Resolve at most one hop to the immutable original venv, including legacy READY."""
    receipt = json.loads(strict_file(r, "READY").read_bytes(), object_pairs_hook=unique_mapping)
    if "python.tar.gz" not in manifest:
        built = image_sha(manifest)
        if receipt != dict(pin=r.name, built_sha=built, environment="image"):
            raise ValueError("runtime drift")
        return IMAGE, built
    pin = receipt.get("environment", r.name)
    if not isinstance(pin, str) or not HEX.fullmatch(pin):
        raise ValueError("invalid environment owner")
    owner = r.parent / pin
    expected = {"pin": r.name, "built_sha": receipt["built_sha"]}
    if owner != r:
        if owner.resolve() != owner or any(os.path.lexists(r / ns) for ns in GENERATED):
            raise ValueError("ambiguous environment owner")
        original = release_manifest(owner)
        if any(original[name] != manifest[name] for name in REQUIRED):
            raise ValueError("incompatible environment")
        base = json.loads(strict_file(owner, "READY").read_bytes(), object_pairs_hook=unique_mapping)
        if base != {"pin": pin, "built_sha": receipt["built_sha"]}:
            raise ValueError("invalid base environment")
        expected["environment"] = pin
    if receipt != expected or built_sha(owner) != receipt["built_sha"]:
        raise ValueError("READY or installed environment drift")
    return owner, receipt["built_sha"]


def check_inactive(r, prev):
    if prev is None:
        return
    if prev == r:
        raise ValueError("incomplete active release")
    receipt = json.loads(strict_file(prev, "READY").read_bytes(), object_pairs_hook=unique_mapping)
    if receipt.get("environment") == r.name:
        raise ValueError("active environment owner is incomplete")


@contextmanager
def locked(root):
    import fcntl
    fd = os.open(root / "deploy.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield

def recover(r):
    """Only under deploy.lock, for an inactive release without READY."""
    stage = r / ".release-stage"
    if stage.is_symlink() or (stage.exists() and not stage.is_file()):
        raise ValueError("unexpected marker stage")
    stage.unlink(missing_ok=True)
    for name in GENERATED:
        p = r / name
        if p.is_symlink() or (p.exists() and not p.is_dir()):
            raise ValueError(f"unexpected generated path: {name}")
        if p.exists():
            shutil.rmtree(p)


def activate(root, pin, manifest, *, verify_only=False):
    if not root.is_absolute() or root.resolve() != root or root.is_symlink():
        raise ValueError("root must be an absolute trusted directory")
    manifest_check(manifest, pin)
    releases = root / "releases"
    if releases.is_symlink() or not releases.is_dir():
        raise ValueError("missing releases directory")
    r = releases / pin
    if r.is_symlink() or not r.is_dir():
        raise ValueError("release directory must be pre-staged")
    # one root-wide lock even for two different pins
    with locked(root):
        times = {}
        prev = current_target(root)
        timed(times, "payload_sha_s", tree_payload, r, manifest)
        for name in ("home", "tmp"):
            p = root / name
            if p.is_symlink():
                raise ValueError("unsafe runtime directory")
            p.mkdir(exist_ok=True, mode=0o700)
            if not p.is_dir():
                raise ValueError("runtime directory is a file")
        marker = r / "READY"
        if marker.exists():
            # No reinstall on reuse. A corrupted READY is an error, not
            # permission to erase a possibly active environment.
            release_manifest(r)
            owner, _ = timed(times, "environment_sha_s", environment, r, manifest)
            timed(times, "cuda_probe_s", probe, root, r, owner)
        elif verify_only:
            raise ValueError("release is not READY")
        else:
            check_inactive(r, prev)
            # Failed earlier installation: remove only the known generated paths,
            # never app/models/tar/lock, never root/out or another release.
            recover(r)
            previous = release_manifest(prev) if prev else {}
            if prev and all(previous.get(k) == manifest.get(k) for k in REQUIRED):
                owner, built = timed(times, "environment_sha_s", environment, prev, previous)
            elif "python.tar.gz" not in manifest:
                owner = IMAGE
                built = timed(times, "environment_sha_s", image_sha, manifest)
            else:
                owner = r
                times.update(timed(times, "install_s", install, root, r) or {})
                built = timed(times, "environment_sha_s", built_sha, r)
            timed(times, "cuda_probe_s", probe, root, r, owner)
            timed(times, "post_probe_sha_s", tree_payload, r, manifest)
            atomic_bytes(r / "manifest.json", canonical(manifest))
            receipt = {"pin": pin, "built_sha": built}
            if owner != r:
                receipt["environment"] = "image" if owner == IMAGE else owner.name
            atomic_bytes(marker, canonical(receipt))
        status = dict(pin=pin, environment="image" if owner == IMAGE else owner.name, times=times)
        if verify_only:
            return dict(status, active=current_target(root) == r, verified=True)
        # Last semantic mutation. Pre-existing version remains available until this.
        if prev != r:
            switch(root, r)
        return dict(status, active=True, previous=prev.name if prev else None)

def unique_mapping(pairs):
    result = {}
    for k,v in pairs:
        if k in result:
            raise ValueError(f"duplicate manifest key: {k}")
        result[k] = v
    return result

def workspace(base):
    parent = Path(base) if base else Path.home()
    root = parent / "wdv3"
    if (not parent.is_absolute() or not parent.is_dir() or root.resolve() != root
            or not re.fullmatch(r"/[A-Za-z0-9_./-]+", str(root))):
        raise ValueError("use an existing canonical absolute base directory")
    if root.exists() and (not root.is_dir() or root.stat().st_uid != os.geteuid()
                          or root.stat().st_mode & 0o077):
        raise ValueError("wdv3 directory must be private and owned by the SSH user")
    return root


def diagnose(root):
    import platform
    directory = root if root.exists() else root.parent
    tools = ("flock", "timeout", "stat", "sha256sum", "env", "mkdir", "rm")
    missing = [tool for tool in tools if not shutil.which(tool)]
    writable = os.access(directory, os.W_OK | os.X_OK)
    gpu = []
    if shutil.which("nvidia-smi"):
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
                                     "--format=csv,noheader,nounits"], capture_output=True,
                                    text=True, timeout=10, check=True)
            gpu = result.stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            pass
    ram = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, _, value = line.partition(":")
        if name in ("MemTotal", "MemAvailable"):
            ram[name] = int(value.split()[0]) * 1024
    active = current_target(root)
    lock = IMAGE / "share/wdv3/requirements-cuda.lock"
    return dict(root=str(root), uid=os.geteuid(), python=sys.version.split()[0],
                arch=platform.machine(), writable=writable, missing=missing,
                disk_free=shutil.disk_usage(directory).free, ram_bytes=ram,
                gpu_name_total_free_mib_driver=gpu or None,
                active=active.name if active else None, image_lock=sha(lock) if lock.is_file() else None,
                ready=platform.machine() == "x86_64" and writable and not missing)


def cli():
    if (sys.version_info < (3, 11) or not hasattr(hashlib, "file_digest")
            or not hasattr(tarfile, "data_filter")):
        raise SystemExit(f"requires Python 3.11+ with tar data filter, got {sys.version}")
    p = argparse.ArgumentParser()
    p.add_argument("--base")
    p.add_argument("mode", choices=("activate", "verify", "prepare", "doctor"))
    p.add_argument("pin", nargs="?")
    a = p.parse_args()
    root = workspace(a.base)
    if a.mode == "doctor":
        print(json.dumps(diagnose(root)))
        return
    m = json.load(sys.stdin, object_pairs_hook=unique_mapping)
    if m is None and a.mode == "verify" and HEX.fullmatch(a.pin):
        r = root / "releases" / a.pin
        if r.resolve() != r:
            raise ValueError("linked release")
        m = json.loads(strict_file(r, "manifest.json").read_bytes(), object_pairs_hook=unique_mapping)
    manifest_check(m, a.pin)
    os.umask(0o077)
    if a.mode == "prepare":
        print(json.dumps(prepare(root, a.pin, m)))
        return
    print(json.dumps(activate(root, a.pin, m, verify_only=a.mode=="verify")))


def prepare(root, pin, manifest):
    manifest_check(manifest, pin)
    r = root / "releases" / pin
    if r.resolve() != r:
        raise ValueError("linked release")
    r.mkdir(parents=True, mode=0o700, exist_ok=True)
    with locked(root):
        if (r / "READY").exists():
            return {"reuse": True}
        prev = current_target(root)
        check_inactive(r, prev)
        recover(r)
        previous = release_manifest(prev) if prev else {}
        image_mode = "python.tar.gz" not in manifest
        if image_mode and sha(strict_file(IMAGE, "share/wdv3/requirements-cuda.lock")) != manifest["requirements-cuda.lock"]:
            raise ValueError("runtime lock mismatch")
        warm = image_mode or (prev and all(previous.get(k) == manifest[k] for k in REQUIRED))
        if shutil.disk_usage(root).free < ((1 if warm else 12) << 30):
            raise OSError("insufficient free disk for release")
        missing = []
        reused = 0
        for name, digest in manifest.items():
            path = r / name
            if path.resolve() != path:
                raise ValueError("linked payload")
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and sha(strict_file(r, name)) == digest:
                reused += path.stat().st_size
            elif previous.get(name) == digest:
                src = strict_file(prev, name)
                # Never modify the previous release, even after an interrupted copy.
                with src.open("rb") as inp, tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
                    tmp = Path(out.name)
                    try:
                        shutil.copyfileobj(inp, out, length=1 << 20)
                        out.flush()
                        if sha(tmp) != digest:
                            raise ValueError("reused payload SHA mismatch")
                        os.replace(tmp, path)
                        reused += path.stat().st_size
                    finally:
                        tmp.unlink(missing_ok=True)
            else:
                missing.append(name)
        return dict(reuse=False, missing=missing, reused_bytes=reused)

if __name__ == "__main__":
    cli()

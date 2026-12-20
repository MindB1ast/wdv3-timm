"""Pinned SSH delivery of a trusted remote_package receipt. No model execution."""
import argparse
import asyncio
import base64
import getpass
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryFile
import warnings

from .remote_package import CODE, LIMITS, canonical, regular
from . import remote_package
from .remote_rental import GPU, Rental, digest


def interpreter(receipt):
    if "installation" not in receipt:
        return "python3"
    installation = receipt["installation"]
    recipe = installation["recipe_sha256"]
    if (not re.fullmatch("[0-9a-f]{64}", recipe)
            or installation["python"] != f".wdv3-env/{recipe}/bin/python"):
        raise ValueError("invalid installation interpreter")
    return installation["python"]


def command(script, python="python3"):
    if python != "python3" and not re.fullmatch(r"\.wdv3-env/[0-9a-f]{64}/bin/python", python):
        raise ValueError("invalid interpreter")
    encoded = base64.b64encode(script.encode()).decode()
    return f"""{python} -I -B -c "import base64;exec(base64.b64decode('{encoded}'))" """.strip()


HASH_SCRIPT = """
import hashlib, json, pathlib, sys, os, stat
root = pathlib.Path.cwd().resolve()
result = {}
names = json.load(sys.stdin)
if isinstance(names, dict):
    _, checked = verified_sources(names['root'], names['code'])
    result = {names['root'] + '/code/' + name: hashlib.sha256(raw).hexdigest()
              for name, raw in checked.items()}
    names = []
for name in names:
    p = root / name
    if p.resolve() != p or p.is_symlink():
        raise ValueError('linked destination')
    if p.exists():
        info = p.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError('not an independent file')
        with p.open('rb') as f:
            if not os.path.samestat(info, os.fstat(f.fileno())):
                raise ValueError('file replaced')
            result[name] = hashlib.file_digest(f, 'sha256').hexdigest()
print(json.dumps(result))
"""

# Sent as isolated Python, never imported from the previous package. Linux
# directory descriptors pin both parents throughout the copy and publication.
REUSE_SCRIPT = r"""
import hashlib, json, os, re, stat, sys, tempfile
from contextlib import contextmanager
from pathlib import Path

def require(ok):
    if not ok:
        raise ValueError('unsafe pilot reuse')

@contextmanager
def parent(path, create=False):
    directory = Path.cwd()
    fd = None
    try:
        for part in path.parent.parts:
            child = directory / part
            if create:
                child.mkdir(mode=0o700, exist_ok=True)
            info = child.lstat()
            require(stat.S_ISDIR(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 1024)
            if sys.platform == 'linux':
                new = os.open(child, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                if fd is not None:
                    os.close(fd)
                fd = new
                directory = Path('/proc/self/fd') / str(fd)
                require(os.path.samestat(info, os.fstat(fd)))
            else:
                directory = child
        yield directory / path.name
    finally:
        if fd is not None:
            os.close(fd)

def identity(path, stream):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
            and os.path.samestat(info, os.fstat(stream.fileno())))
    return info

@contextmanager
def source(path):
    with parent(path) as src:
        info = src.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
        with os.fdopen(os.open(src, flags), 'rb') as stream:
            require(os.path.samestat(info, identity(src, stream)))
            yield stream
            require(os.path.samestat(info, identity(src, stream)))

def reuse(data):
    old, new, files = data['previous_plan_sha256'], data['plan_sha256'], data['files']
    require(old != new and all(re.fullmatch('[a-f0-9]{64}', p) for p in (old, new)))
    previous, current = Path('wdv3-' + old), Path('wdv3-' + new)
    for name in files:
        require(re.fullmatch(r'(models|inputs)/[\w.-]+(?:/[\w.-]+)*', name)
                and not set(name.split('/')) & {'.', '..'})
    try:
        with source(previous / 'plan.json') as f:
            raw = f.read(1024 * 1024)
            require(not f.read(1) and hashlib.sha256(raw).hexdigest() == old)
    except FileNotFoundError:
        return []
    plan = json.loads(raw)
    require(plan['kind'] == 'pilot' and plan['schema'] == 'wdv3-remote-v1')
    copied = []
    for name, pin in files.items():
        if plan['files'].get(name) != pin:
            continue
        with parent(current / name, True) as dest:
            if os.path.lexists(dest):
                info = dest.lstat()
                require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
                continue
            fd, temp = tempfile.mkstemp(dir=dest.parent, prefix='.reuse-')
            try:
                with os.fdopen(fd, 'w+b') as out:
                    try:
                        with source(previous / name) as src:
                            require(os.fstat(src.fileno()).st_size == pin['bytes'])
                            left = pin['bytes']
                            while left:
                                block = src.read(min(left, 1024 * 1024))
                                require(block)
                                left -= out.write(block)
                            require(not src.read(1))
                    except FileNotFoundError:
                        continue
                    out.flush()
                    out.seek(0)
                    require(hashlib.file_digest(out, 'sha256').hexdigest() == pin['sha256'])
                    info = identity(Path(temp), out)
                    require(info.st_size == pin['bytes'])
                    os.fsync(out.fileno())
                require(not os.path.lexists(dest) and os.path.samestat(info, os.lstat(temp)))
                os.replace(temp, dest)
                require(os.path.samestat(info, dest.lstat()) and dest.lstat().st_nlink == 1)
                copied.append(name)
            finally:
                Path(temp).unlink(missing_ok=True)
    return copied

print(json.dumps(reuse(json.load(sys.stdin))))
"""


def reuse_terms(previous, current, plan):
    if (plan["kind"] != "pilot" or previous == current
            or not re.fullmatch("[a-f0-9]{64}", previous)):
        raise ValueError("invalid previous pilot")
    files = {k: v for k, v in plan["files"].items() if k.startswith(("models/", "inputs/"))}
    return dict(previous_plan_sha256=previous, plan_sha256=current, files=files,
                script_sha256=hashlib.sha256(REUSE_SCRIPT.encode()).hexdigest())

SYNTHETIC_SCRIPT = """
import hashlib, json, struct, sys
pixels = bytes.fromhex(json.load(sys.stdin))
if len(pixels) != 4*4*3:
    raise ValueError('bad synthetic image')
crop = pixels[15:21] + pixels[27:33]
print(json.dumps(hashlib.sha256(crop).hexdigest()))
"""
SYNTHETIC = command(SYNTHETIC_SCRIPT)

CODE_GUARD = r"""
import hashlib, json, os, stat, sys, pathlib, importlib.util
def verified_sources(base, pins=None):
    base = pathlib.Path(base).absolute()
    if base.resolve(strict=True) != base:
        raise ValueError('linked root')
    if pins is None:
        manifest = base / 'plan.json'
        if manifest.is_symlink() or not manifest.is_file():
            raise ValueError('linked manifest')
        raw = manifest.read_bytes()
        if base.name != 'wdv3-' + hashlib.sha256(raw).hexdigest():
            raise ValueError('wrong plan')
        pins = {k[5:]:v for k,v in json.loads(raw)['files'].items() if k.startswith('code/')}
    code = base / 'code'
    allowed = {p for name in pins for p in pathlib.Path(name).parents}
    sources = {}
    def visit(folder):
        if folder.is_symlink() or folder.relative_to(code) not in allowed:
            raise ValueError('unexpected code directory')
        for path in folder.iterdir():
            name = path.relative_to(code).as_posix()
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                visit(path)
                continue
            if name not in pins or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError('unexpected code file')
            pin = pins[name]
            with path.open('rb') as f:
                if not os.path.samestat(info, os.fstat(f.fileno())):
                    raise ValueError('code changed')
                raw = f.read(pin['bytes'] + 1)
            if len(raw) != pin['bytes'] or hashlib.sha256(raw).hexdigest() != pin['sha256']:
                raise ValueError('code checksum mismatch')
            sources[name] = raw
    visit(code)
    if not pins or sources.keys() != pins.keys():
        raise ValueError('missing code')
    return code, sources

def use_verified_code(base):
    code, sources = verified_sources(base)
    # Keep the original __file__ for CUDA's root checks, but compile only
    # verified bytes. Never put the mutable tree or its pycache on sys.path.
    modules = {name[:-3].replace('/', '.'):raw for name,raw in sources.items() if name.endswith('.py')}
    namespaces = {name.split('.')[0] for name in modules if '.' in name}
    class Loader:
        def find_spec(self, fullname, path=None, target=None):
            name = fullname.removeprefix('_wdv3_backend.')
            if name in namespaces:
                return importlib.util.spec_from_loader(fullname, self, is_package=True)
            if name in modules:
                return importlib.util.spec_from_loader(fullname, self, is_package=False)
            if fullname.startswith('_wdv3_backend.'):
                raise ModuleNotFoundError(fullname)
        def create_module(self, spec):
            return None
        def exec_module(self, module):
            name = module.__name__.removeprefix('_wdv3_backend.')
            if name in namespaces:
                name += '.__init__'
            if name in modules:
                module.__file__ = str(code / (name.replace('.', '/') + '.py'))
                exec(compile(modules[name], module.__file__, 'exec'), module.__dict__)
    sys.meta_path.insert(0, Loader())
"""

HASH_SCRIPT = CODE_GUARD + HASH_SCRIPT
HASH = command(HASH_SCRIPT)


def probe_input(root, files):
    return dict(root=root, code={k[5:]: v for k, v in files.items() if k.startswith("code/")})


PROBE_SCRIPT = CODE_GUARD + """
import importlib.metadata as md, json, os, platform, subprocess, sys
from pathlib import Path
import tempfile
request = json.load(sys.stdin)
_, sources = verified_sources(request['root'], request['code'])
scratch = tempfile.TemporaryDirectory()
root = Path(scratch.name)
for name, raw in sources.items():
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
os.environ.update(HF_HUB_OFFLINE='1', YOLO_OFFLINE='true')
versions = {}
for row in (root / 'audit/remote_package_linux.lock').read_text().splitlines():
    if row and not row.startswith('#'):
        name, pin = row.split('==')
        versions[name] = md.version(name)
        if versions[name] != pin:
            raise ValueError(name)
subprocess.run([sys.executable, '-I', '-B', 'audit/remote_package_import.py'],
               cwd=root, check=True, stdout=subprocess.DEVNULL, timeout=90)
import torch, psutil
v = torch.arange(16, device='cuda').reshape(4,4)
print(json.dumps(dict(platform=sys.platform, python='%s.%s'%sys.version_info[:2],
    cuda=torch.version.cuda, arch=platform.machine(), versions=versions,
    gpu=torch.cuda.get_device_name(), devices=torch.cuda.device_count(),
    vram_mib=torch.cuda.get_device_properties(0).total_memory//2**20,
    ram_mib=psutil.virtual_memory().total//2**20,
    synthetic=int((v.flip(1)*v).sum().item()), device=v.device.type)))
"""
PROBE = command(PROBE_SCRIPT)

# Apply the 5.2 operator's Linux restrictions before any imports from a cohort bundle.
COHORT_SANDBOX = r"""
import ctypes as C, errno, os, socket, sys
def restrict_network():
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise RuntimeError("sandbox_platform")
    lib = C.CDLL("libseccomp.so.2")
    class Compare(C.Structure):
        _fields_ = [("arg",C.c_uint),("op",C.c_int),("mask",C.c_uint64),("value",C.c_uint64)]
    lib.seccomp_init.argtypes = [C.c_uint32]
    lib.seccomp_init.restype = C.c_void_p
    lib.seccomp_rule_add_array.argtypes = [C.c_void_p,C.c_uint32,C.c_int,C.c_uint,C.POINTER(Compare)]
    lib.seccomp_syscall_resolve_name.argtypes = [C.c_char_p]
    lib.seccomp_load.argtypes = lib.seccomp_release.argtypes = [C.c_void_p]
    lib.seccomp_release.restype = None
    ctx = lib.seccomp_init(0x7fff0000)
    if not ctx:
        raise RuntimeError("sandbox_init")
    try:
        for name,family in [(b"socket",socket.AF_INET),(b"socket",socket.AF_INET6),
                            (b"io_uring_setup",None)]:
            nr = lib.seccomp_syscall_resolve_name(name)
            cmp = Compare(0,7,0xffffffff,family) if family is not None else None
            if nr < 0 or lib.seccomp_rule_add_array(ctx,0x50000|errno.EPERM,nr,int(cmp is not None),
                                                  C.byref(cmp) if cmp is not None else None):
                raise RuntimeError("sandbox_rule")
        if lib.seccomp_load(ctx):
            raise RuntimeError("sandbox_load")
    finally:
        lib.seccomp_release(ctx)
    for family in (socket.AF_INET, socket.AF_INET6):
        for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
            try:
                socket.socket(family,kind).close()
            except PermissionError as exc:
                if exc.errno == errno.EPERM:
                    continue
            raise RuntimeError("sandbox_test")
    os.environ.update(HF_HUB_OFFLINE="1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
restrict_network()
"""


MAX_POLLS = 32
MAX_RECOVERIES = 2
FREE_SCRIPT = "import json,shutil; print(json.dumps(shutil.disk_usage('.').free))"


def capacity(plan):
    # One journal read per poll plus at most one by the importer, final pair,
    # two reconnects. A broken read can lose one in-flight object per connection.
    records = plan["limits"]["max_model_calls"] - 5
    log, obj = 2 << 20, 4 << 20
    download = ((2*(MAX_POLLS+1) + MAX_RECOVERIES)*(log+1)
                + (records + MAX_RECOVERIES)*(obj+1))
    payload = sum(v["bytes"] for k, v in plan["files"].items() if k != "plan.json")
    payload += len(canonical(dict(plan, files={k:v for k,v in plan["files"].items() if k != "plan.json"})))
    # Reserve room for evidence/SQLite and the largest temporary copy.
    return dict(download=download, payload=payload, disk=2*payload + records*obj + log + (512 << 20))


def check_capacity(free, budget, needed):
    if (type(free) is not int or min(free, budget["disk_bytes"]) < needed["disk"]
            or budget["download_bytes"] < needed["download"]
            or budget["upload_bytes"] < needed["payload"]):
        raise PermissionError("insufficient free disk or transfer budget")


def cohort_terms(plan):
    return dict(campaign_sha256=remote_package.campaign(plan), batch=plan["batch"],
                frames=len(plan["frames"]), compute_limits=plan["limits"],
                sandbox_sha256=hashlib.sha256(COHORT_SANDBOX.encode()).hexdigest(),
                capacity=capacity(plan))


DEFAULT_HOST_KEY = "ssh-ed25519"
# The SHA-256 fingerprint does not encode the key type. Offer only signatures
# for the independently identified host key, before public-key authentication.
HOST_KEY_ALGS = {
    DEFAULT_HOST_KEY: ("ssh-ed25519",),
    "ssh-ed448": ("ssh-ed448",),
    "ecdsa-sha2-nistp256": ("ecdsa-sha2-nistp256",),
    "ecdsa-sha2-nistp384": ("ecdsa-sha2-nistp384",),
    "ecdsa-sha2-nistp521": ("ecdsa-sha2-nistp521",),
    "ssh-rsa": ("rsa-sha2-512", "rsa-sha2-256"),
}


def pinned_connection(target, key, encrypted_key=False):
    import asyncssh

    fingerprint = target["fingerprint"]
    algorithm = target.get("host_key_algorithm", DEFAULT_HOST_KEY)
    if algorithm not in HOST_KEY_ALGS:
        raise ValueError("unsupported host key algorithm")

    class Pinned(asyncssh.SSHClient):
        def validate_host_public_key(self, host, addr, port, public):
            return public.get_fingerprint("sha256") == fingerprint

    if encrypted_key:
        raw = regular(key).read_bytes()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                key = asyncssh.import_private_key(raw, getpass.getpass("SSH key passphrase: "))
        except Exception:
            raise PermissionError("secure SSH key unlock failed") from None
    return asyncssh.connect(
        target["host"], target["port"], username=target["user"], config=None, client_factory=Pinned,
        server_host_key_algs=list(HOST_KEY_ALGS[algorithm]),
        known_hosts=asyncssh.import_known_hosts(""), client_keys=[key],
        agent_path=None, agent_forwarding=False, preferred_auth="publickey",
        connect_timeout=15, keepalive_interval=15, keepalive_count_max=2,
    )


async def approved(callback, terms):
    packet = json.loads(canonical(terms))
    if inspect.iscoroutinefunction(callback):
        value = callback(packet)
    else:
        # A legacy callback may be a factory returning a coroutine. If the
        # caller is cancelled during the thread handoff, discard it unstarted.
        pending = asyncio.create_task(asyncio.to_thread(callback, packet))
        try:
            value = await asyncio.shield(pending)
        except asyncio.CancelledError:
            def discard(task):
                if not task.cancelled() and task.exception() is None:
                    result = task.result()
                    if inspect.iscoroutine(result):
                        result.close()
            pending.add_done_callback(discard)
            raise
    if inspect.isawaitable(value):
        value = await value
    return value is True


def installation_terms(rental, target, files, *, require_reused=False):
    from . import remote_bootstrap, remote_bootstrap_reuse

    plan = json.loads(canonical(remote_bootstrap.plan()))
    interpreter({"installation": plan})
    lock = files["code/audit/remote_package_linux.lock"]["sha256"]
    if plan.get("lock_sha256", lock) != lock:
        raise ValueError("installation lock differs from package")
    script = remote_bootstrap_reuse.script(plan) if require_reused else remote_bootstrap.script()
    raw = script.encode()
    if (not raw or any(type(plan[k]) is not int or plan[k] <= 0
                       for k in ("download_bytes", "timeout_s"))):
        raise ValueError("invalid installation plan")
    bundle_bytes = sum(f["bytes"] for f in files.values())
    terms = rental.installation_limits(target, plan["download_bytes"] + len(raw) + bundle_bytes,
                                       plan["timeout_s"])
    return dict(**target, phase="install", bootstrap=plan, limits=terms, require_reused=require_reused,
                script_sha256=hashlib.sha256(raw).hexdigest()), script


async def install(conn, rental, target, files, approve, *, require_reused=False):
    import asyncssh

    terms, script = installation_terms(rental, target, files, require_reused=require_reused)
    if not await approved(approve, terms):
        raise PermissionError("installation not approved")
    binding = rental.destination(target["host"], target["port"], target["user"])
    if (any(target[k] != v for k, v in binding.items())
            or installation_terms(rental, target, files, require_reused=require_reused) != (terms, script)):
        raise PermissionError("installation terms changed")
    plan = terms["bootstrap"]
    rental.installation_limits(target, terms["limits"]["upload_bytes"], plan["timeout_s"],
                               reserve=terms["limits"])
    async with asyncio.timeout(plan["timeout_s"]):
        async with conn.create_process("python3 -I -B -", stderr=asyncssh.DEVNULL,
                                       encoding=None) as process:
            process.stdin.write(script.encode())
            process.stdin.write_eof()
            try:
                await process.stdout.readexactly(1025)
            except asyncio.IncompleteReadError as exc:
                raw = exc.partial
            else:
                raise ValueError("oversized installation reply")
            await process.wait_closed()
            if process.exit_status != 0:
                raise ValueError("remote installation failed")
    result = json.loads(raw.decode("utf-8"))
    if (len(raw.splitlines()) != 1 or not isinstance(result, dict)
            or result.get("ready") is not True or type(result.get("reused")) is not bool
            or (require_reused and not result["reused"])
            or set(result) != {"ready", "reused", "recipe_sha256", "python"}
            or result["recipe_sha256"] != plan["recipe_sha256"] or result["python"] != plan["python"]):
        raise ValueError("invalid installation reply")
    if (rental.destination(target["host"], target["port"], target["user"]) != binding
            or rental.clock() >= terms["limits"]["prepare_deadline"]):
        raise PermissionError("rental changed or installation expired")
    return dict(**result, approval_sha256=digest(terms))


def manifest(directory, pin):
    raw = regular(directory / "plan.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("unapproved manifest")
    plan = json.loads(raw)
    if canonical(plan) != raw or plan["device"] != "cuda":
        raise ValueError("unexpected plan")
    if plan["kind"] != "cohort" and (plan["schema"] != "wdv3-remote-v1" or plan["limits"] != LIMITS):
        raise ValueError("unexpected plan")
    if plan["kind"] != "code":
        remote_package.operation(plan)
    code = {"code/" + name for name in CODE}
    inputs = {"inputs/" + f["id"] for f in plan.get("frames", [])}
    if len(inputs) != (0 if plan["kind"] == "code" else len(plan["frames"])):
        raise ValueError("unexpected frame count")
    files = plan["files"]
    if not (code | inputs) <= files.keys():
        raise ValueError("incomplete package")
    for name in files:
        if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*", name) or set(name.split("/")) & {".", ".."}:
            raise ValueError("unsafe path")
        if name not in code | inputs and not (plan["kind"] != "code" and name.startswith("models/")):
            raise ValueError("unexpected entry")
        with regular(directory / name).open("rb") as stream:
            if (not os.path.samestat(os.fstat(stream.fileno()), regular(directory / name).stat())
                    or os.fstat(stream.fileno()).st_size != files[name]["bytes"]
                    or hashlib.file_digest(stream, "sha256").hexdigest() != files[name]["sha256"]):
                raise ValueError("file changed")
    return plan, code


async def query(conn, cmd, data):
    reply = await conn.run(cmd, input=json.dumps(data), check=True, timeout=180)
    return json.loads(reply.stdout)


async def sync(conn, sftp, directory, root, files, names, python="python3", *, copied=()):
    targets = {root + "/" + name: name for name in sorted(names)}
    hash_command = command(HASH_SCRIPT, python)
    stored = await query(conn, hash_command, list(targets))
    sent = []
    for dest, name in targets.items():
        expected = files[name]["sha256"]
        if stored.get(dest) == expected:
            continue
        if name in copied:
            raise ValueError("pilot copy changed before delivery")
        await sftp.makedirs(dest.rsplit("/", 1)[0], exist_ok=True)
        tmp = dest + ".part-" + os.urandom(8).hex()
        checksum = hashlib.sha256()
        path = regular(directory / name)
        with path.open("rb") as stream, TemporaryFile() as sealed:
            if not os.path.samestat(os.fstat(stream.fileno()), regular(path).stat()):
                raise ValueError("source changed")
            for block in iter(lambda: stream.read(1024**2), b""):
                checksum.update(block)
                sealed.write(block)
            if checksum.hexdigest() != expected:
                raise ValueError("changed package")
            sealed.seek(0)
            sent_hash = hashlib.sha256()
            async with sftp.open(tmp, "xb") as out:
                while block := sealed.read(1024**2):
                    sent_hash.update(block)
                    await out.write(block)
            if sent_hash.hexdigest() != expected:
                raise ValueError("source changed during upload")
        if (await query(conn, hash_command, [tmp])).get(tmp) != expected:
            raise ValueError("remote checksum mismatch")
        await sftp.posix_rename(tmp, dest)
        sent.append(name)
    final = probe_input(root, files) if any(n.startswith("code/") for n in targets.values()) else list(targets)
    if targets and await query(conn, hash_command, final) != {
            dest: files[name]["sha256"] for dest, name in targets.items()}:
        raise ValueError("final remote checksum mismatch")
    return sent


def check_runtime(plan, runtime, lock):
    pins = dict(row.split("==") for row in regular(lock).read_text().splitlines()
                if row and not row.startswith("#"))
    if (any(runtime[k] != value for k, value in plan["runtime"].items())
            or runtime["versions"] != pins or runtime["arch"] != "x86_64"
            or runtime["device"] != "cuda" or runtime["devices"] != 1
            or runtime["vram_mib"] < LIMITS["vram_mib"] or runtime["ram_mib"] < LIMITS["ram_mib"]
            or runtime["synthetic"] != sum(i*(i ^ 3) for i in range(16))):
        raise ValueError("remote environment or synthetic check failed")


async def deliver(directory, plan_sha256, *, host, port, user, key, fingerprint, approve,
                   rental, job=None, approve_install=None, encrypted_key=False,
                   host_key_algorithm=DEFAULT_HOST_KEY, reuse_plan_sha256=None, require_reused=False,
                   on_reserved=None):
    """approve(receipt) must explicitly bind the destination, runtime and plan."""
    directory = Path(directory)
    if type(require_reused) is not bool or (require_reused and approve_install is None):
        raise PermissionError("reuse requires explicit environment approval")
    plan, code = manifest(directory, plan_sha256)
    # The pinned manifest is itself uploaded and charged, but never describes itself.
    files = plan["files"] | {"plan.json": dict(sha256=plan_sha256, bytes=len(canonical(plan)))}
    if plan["kind"] == "cohort" and not require_reused:
        raise PermissionError("cohort requires verified existing installation")
    reuse = (reuse_terms(reuse_plan_sha256, plan_sha256, plan)
             if reuse_plan_sha256 is not None else None)
    root = "wdv3-" + plan_sha256
    binding = rental.destination(host, port, user)
    target = dict(**binding, host=host, port=port, user=user, fingerprint=fingerprint,
                   host_key_algorithm=host_key_algorithm, plan_sha256=plan_sha256, root=root)
    if plan["kind"] == "cohort":
        from .cohort_registry import delivery
        remote_package.verify_before_delivery(directory, plan_sha256, job)
        target["registry_sha256"] = delivery(job, plan, plan_sha256, binding, reserve=True)
        if on_reserved is not None:
            on_reserved(target["registry_sha256"])
        target.update(cohort_terms(plan))

    def verify_current():
        if plan["kind"] in ("pilot", "cohort"):
            verify = getattr(remote_package, "verify_before_delivery", None)
            if not callable(verify) or not isinstance(job, dict):
                raise PermissionError("current local search verification required")
            if verify(directory, plan_sha256, job) is not True:
                raise PermissionError("search verification failed")
        manifest(directory, plan_sha256)
        if rental.destination(host, port, user) != binding:
            raise PermissionError("rental generation changed")
        if plan["kind"] == "cohort" and delivery(job, plan, plan_sha256, binding) != target["registry_sha256"]:
            raise PermissionError("changed campaign")

    async def authorize(phase, runtime):
        terms = dict(**target, phase=phase, runtime=runtime)
        if phase == "pilot" and reuse:
            terms["reuse"] = reuse
        if not await approved(approve, terms):
            raise PermissionError("transfer not approved")
        verify_current()
        return terms

    await authorize("code", plan["runtime"])
    async with pinned_connection(target, key, encrypted_key) as conn, conn.start_sftp_client() as sftp:
        if rental.destination(host, port, user) != binding:
            raise PermissionError("rental changed during connection")
        if plan["kind"] == "cohort":
            free = await query(conn, command(FREE_SCRIPT), {})
            needed = target["capacity"]
            with rental.locked() as state:
                budget = state["quote"]["plan"]
                check_capacity(free, budget, needed)
            target["free_bytes"] = free
        if approve_install is not None:
            target["installation"] = await install(conn, rental, target, files, approve_install,
                                                   require_reused=require_reused)
            verify_current()
        python = interpreter(target)
        sent = await sync(conn, sftp, directory, root, files, code, python)
        sandbox = COHORT_SANDBOX if plan["kind"] == "cohort" else ""
        runtime = await query(conn, command(sandbox + PROBE_SCRIPT, python), probe_input(root, files))
        check_runtime(plan, runtime, directory / "code/audit/remote_package_linux.lock")
        slug = rental.approved_gpu(binding).lower()
        model = runtime["gpu"].lower().removeprefix("nvidia ").removeprefix("geforce ")
        if re.sub(r"-\d+gb$", "", slug) != "-".join(model.split()):
            raise ValueError("GPU model differs from approved rental")
        pixels = os.urandom(48)
        expected = bytes(pixels[3*(4*y+x)+c] for y in (1, 2) for x in (1, 2) for c in range(3))
        if await query(conn, command(SYNTHETIC_SCRIPT, python), pixels.hex()) != hashlib.sha256(expected).hexdigest():
            raise ValueError("synthetic crop mismatch")
        receipt = await authorize(plan["kind"], runtime)
        copied = []
        if reuse:
            copied = await query(conn, command(REUSE_SCRIPT, python), reuse)
            if (not isinstance(copied, list) or not set(copied) <= reuse["files"].keys()
                    or len(copied) != len(set(copied))):
                raise ValueError("unexpected reuse result")
            if rental.destination(host, port, user) != binding:
                raise PermissionError("rental changed during reuse")
        sent += await sync(conn, sftp, directory, root, files,
                           files.keys() - code - {"plan.json"}, python, copied=copied)
        sent += await sync(conn, sftp, directory, root, files, {"plan.json"}, python)
        if rental.destination(host, port, user) != binding:
            raise PermissionError("rental changed during delivery")
        return dict(**receipt, sent=sent, approval_sha256=digest(receipt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("plan_sha256")
    for name in ("host", "user", "key", "fingerprint"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host-key-algorithm", choices=HOST_KEY_ALGS, default=DEFAULT_HOST_KEY)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--reuse-plan-sha256")
    parser.add_argument("--encrypted-key", action="store_true")
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--require-reused", action="store_true")
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    output = vars(args).pop("receipt")

    def approve(receipt, action="transfer"):
        print(json.dumps(receipt, indent=2))
        expected = action + " " + digest(receipt)
        return input("Confirm exact destination and phase by typing " + expected + ": ") == expected

    if args.job:
        args.job = json.loads(regular(args.job).read_bytes())
    plan, _ = manifest(Path(args.directory), args.plan_sha256)
    if plan["kind"] == "cohort" or (args.job and "batch" in args.job):
        raise PermissionError("cohort delivery requires run_batch")
    rental = Rental(GPU())
    with rental.locked() as initial:
        expected = Rental._binding(initial)
    with rental.guard(expected=expected):
        if vars(args).pop("install"):
            args.approve_install = lambda terms: approve(terms, "install")
        args.key = str(regular(args.key))
        receipt = asyncio.run(deliver(**vars(args), approve=approve, rental=rental))
        with output.open("xb") as stream:
            stream.write(canonical(receipt))
        print(json.dumps(receipt, indent=2))
        input("Receipt available to local controller. Enter to stop rental: ")


if __name__ == "__main__":
    main()

"""Operator-only pre-launch observation, never an installation or rental grant.

Requires the installer's exclusive account, trusted OS/driver, visible cgroup
hierarchy and out-of-band .wdv3-volume inventory. The receipt is historical:
it cannot authenticate the installed venv. Only attest_sealed checks the
process-local install ACK and measures the tree again. Never accept a saved
result from either path as authorization.

Synchronize UTC within one second. Require an independent external guard
limiting the lifetime and resources of the whole remote process tree. Local
SSH kill/reap on disconnect does not confirm remote termination or reap.
Spawn and uninterruptible I/O can outlast timers; reconcile before reuse.
"""
import inspect
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import stat
import sys
import time

from manager.pod_client import Session
from manager.pod_transport import unique
from wdv3_server.contract import digest, is_hex, require
from wdv3_server.manifest import Memory
from wdv3_server.receipts import Environment
from wdv3_server.runtime import _mount
from . import pod_tenant_delivery as delivery, pod_tenant_install as install
from . import pod_tenant_install_ssh as installer, pod_tenant_transfer as transfer
from .pod_deploy_tenant import TenantPython, launch_manifest, setup_budget
from .pod_session import Portion, Series
from .pod_session_limits import check_cuda_series, exchange
from .pod_tenant_ssh import _validate
from .pod_tenant_install import VERIFY, _check_pin, _private, _readonly, _venv_files
from .pod_tenant_venv import VENV_DIGEST_SOURCE, venv_digest
from .remote_rental import identifier, number


_TTL = 30
_LIMIT = 4096
_COMMAND = 24576


def budget(config):
    """Total setup reservation including one additional operator SSH exchange."""
    up, down = setup_budget(config)
    send, receive = exchange(_COMMAND + _LIMIT)
    return up + send, down + receive


# The following functions also run under /usr/bin/python3.11 -ISB. Send the
# operator's own source, never import a collector from the installation.
def _ram(proc=Path("/proc"), root=Path("/sys/fs/cgroup")):
    from pathlib import PurePosixPath

    info = (proc / "meminfo").read_text("ascii")
    available, = re.findall(r"^MemAvailable:\s*([0-9]+) kB$", info, re.M)
    free = int(available) * 1024
    member, = (proc / "self/cgroup").read_text("ascii").splitlines()
    # Membership is Linux syntax even when the fixture lives on Windows.
    logical = PurePosixPath(member[3:])
    require(member.startswith("0::/") and logical.anchor == "/" and str(logical) == member[3:])
    parts = logical.parts[1:]
    require(all(part not in (".", "..") and part.isprintable() and not part.endswith((" ", "."))
                and "\\" not in part and ":" not in part for part in parts))
    directory = root.joinpath(*parts)
    require(directory.is_relative_to(root) and directory.resolve(strict=True) == directory)
    while True:
        # A true v2 hierarchy root has no memory controller files. Only
        # accept this exception above an observed leaf, never at the leaf.
        if directory == root and member != "0::/":
            names = os.listdir(root)
            if "memory.max" not in names:
                require("memory" in (root / "cgroup.controllers").read_text("ascii").split()
                        and "memory.current" not in names)
                break
        cap = (directory / "memory.max").read_text("ascii").strip()
        used = (directory / "memory.current").read_text("ascii").strip()
        require(re.fullmatch("[0-9]+", used))
        if cap != "max":
            require(re.fullmatch("[0-9]+", cap))
            free = min(free, max(0, int(cap) - int(used)))
        if directory == root:
            break
        directory = directory.parent
    require((proc / "self/cgroup").read_text("ascii").splitlines() == [member])
    return free


def _cuda():
    # Same cleared environment as TenantSSHServer. Refuse ambiguous ordinal
    # selection; measure inside the primary context, not via a host GPU index.
    import ctypes as c

    driver = c.CDLL("libcuda.so.1")
    count, device, ctx = c.c_int(), c.c_int(), c.c_void_p()
    require(driver.cuInit(0) == 0 and driver.cuDeviceGetCount(c.byref(count)) == 0
            and count.value == 1 and driver.cuDeviceGet(c.byref(device), 0) == 0)
    uuid = (c.c_ubyte * 16)()
    require(driver.cuDeviceGetUuid_v2(c.byref(uuid), device) == 0 and any(uuid))
    require(driver.cuDevicePrimaryCtxRetain(c.byref(ctx), device) == 0 and ctx.value)
    try:
        free, total = c.c_size_t(), c.c_size_t()
        require(driver.cuCtxSetCurrent(ctx) == 0
                and driver.cuMemGetInfo_v2(c.byref(free), c.byref(total)) == 0
                and 0 < free.value <= total.value)
        return dict(gpu=bytes(uuid).hex(), free_vram=free.value, total_vram=total.value)
    finally:
        require(driver.cuDevicePrimaryCtxRelease_v2(device) == 0)


def _mount_id(path):
    fd = os.open(path, os.O_PATH | os.O_NOFOLLOW)
    try:
        return _mount(fd)
    finally:
        os.close(fd)


def _identity(root, state, volume):
    import pwd

    uid = os.getuid()
    require(sys.platform == "linux" and 0 < uid and os.getresuid() == (uid,) * 3
            and os.getgid() > 0 and os.getresgid() == (os.getgid(),) * 3
            and 0 not in os.getgroups())
    status = Path("/proc/self/status").read_text("ascii")
    for key in ("CapEff", "CapPrm", "CapAmb", "CapInh"):
        value, = re.findall(r"^" + key + r":\s*([0-9a-fA-F]+)$", status, re.M)
        require(int(value, 16) == 0)
    require(volume in root.parents and volume.resolve(strict=True) == volume
            and volume.is_mount() and volume.stat().st_uid == 0)
    marker = volume / ".wdv3-volume"
    info = marker.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_uid == 0 and info.st_nlink == 1
            and not info.st_mode & 0o222 and info.st_size <= 66)
    mount = _mount_id(volume)
    for folder in (root.parent, root, root.parent / "check", root / "sessions", state):
        _private(folder)
    _venv_files(root / "wdv3-venv")
    for path in (root, state, marker, root / "wdv3-venv/bin/python", root / "standalone/app",
                 root / "models/wd", root / "models/yolo"):
        require(path.resolve(strict=True) == path and _mount_id(path) == mount)
    boot = Path("/proc/sys/kernel/random/boot_id").read_text("ascii").strip().replace("-", "")
    return dict(uid=uid, user=pwd.getpwuid(uid).pw_name, boot_id=boot,
                volume_id=marker.read_text("ascii").strip())


def _collect(request):
    root, state, volume = (Path(request[k]) for k in ("root", "state", "volume"))
    identity = _identity(root, state, volume)
    require(identity["uid"] == request["uid"] and digest(identity) == request["identity"])
    check = root.parent / "check"
    require(_check_pin(check) == request["check_sha256"])
    _readonly(root / "standalone")
    _readonly(root / "models")
    # Same isolated verification as install; do not execute the tenant venv.
    sys.argv = ["", str(check / "audit"), str(root / "standalone"), request["standalone_sha256"],
                str(root / "models"), request["models_sha256"]]
    exec(VERIFY, {})
    measured = {}
    if request["schema"] == "pod-tenant-environment-v2":
        pin = venv_digest(root / "wdv3-venv")
        require(pin == request["venv_sha256"])
        measured["venv_sha256"] = pin
    else:
        require(request["schema"] == "pod-tenant-environment-v1" and "venv_sha256" not in request)
    gpu = _cuda()
    require(identity == _identity(root, state, volume))
    fs = os.statvfs(state)
    require(not fs.f_flag & os.ST_RDONLY and os.access(state, os.W_OK | os.X_OK)
            and fs.f_frsize > 0 and fs.f_bavail > 0)
    result = dict(request=digest(request), **identity, **gpu, **measured, free_ram=_ram(),
                  free_disk=fs.f_bavail * fs.f_frsize, observed=time.time())
    require(result["observed"] + 1 < request["expires"])
    return result


def _bootstrap(stream, expires, seconds, signal):
    # Keep default termination armed through stdout flush and interpreter exit.
    end = time.monotonic() + seconds

    def left():
        remaining = min(end - time.monotonic(), expires - time.time() - 1)
        if remaining <= 0:
            raise TimeoutError
        return remaining

    require(0 < seconds <= _TTL and math.isfinite(expires)
            and signal.SIGALRM not in signal.pthread_sigmask(signal.SIG_BLOCK, set())
            and signal.SIGALRM not in signal.sigpending()
            and signal.getsignal(signal.SIGALRM) == signal.SIG_DFL
            and signal.getitimer(signal.ITIMER_REAL) == (0, 0))
    signal.setitimer(signal.ITIMER_REAL, left())
    raw = stream.read(_LIMIT + 1)
    left()
    require(len(raw) <= _LIMIT)
    request = json.loads(raw)
    require(request["expires"] == expires and 0 < expires - request["issued"] <= _TTL)
    left()
    result = _collect(request)
    left()
    return result


def _command(root, expires, seconds):
    source = "import hashlib,json,math,os,re,signal,stat,sys,time\nfrom pathlib import Path\n"
    source += f"_TTL={_TTL}\n_LIMIT={_LIMIT}\n"
    source += f"FILES={install.FILES!r}\nGIB={install.GIB}\nVERIFY={install.VERIFY!r}\n"
    source += VENV_DIGEST_SOURCE + "\n"
    for fn in (require, digest, install._require, install._exact, install._private,
               install._check_pin, install._readonly, install._venv_files, _mount,
               _mount_id, _identity, _ram, _cuda, _collect, _bootstrap):
        source += inspect.getsource(fn) + "\n"
    source += """
result = _bootstrap(sys.stdin.buffer, float(sys.argv[1]), float(sys.argv[2]), signal)
print(json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False), flush=True)
"""
    command = "exec " + shlex.join(["/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "HOME=" + root,
                                    "/usr/bin/python3.11", "-ISB", "-c", source,
                                    repr(expires), repr(seconds)])
    require(len(command.encode("ascii")) <= _COMMAND)
    return command


def _exchange(transport, request, end):
    node = request["node"]
    expires = request["expires"]

    def left():
        now = time.time()
        if not request["issued"] <= now < expires:
            raise TimeoutError
        return min(delivery._remaining(end), expires - now)

    raw = delivery._encode(request)
    require(len(raw) <= _LIMIT)
    command = _command(request["root"], expires, left())
    with transfer._pinned_command(transport, node, command) as args:
        # Pinning, spawn, all short writes/reads, EOF and exit share one budget.
        end = min(end, time.monotonic() + left())
        if left() <= 1:
            raise TimeoutError
        with transfer._session(args, end) as proc:
            require(transport.node == node)
            pending = memoryview(raw)
            while pending:
                if left() <= 1:
                    raise TimeoutError
                count = proc.stdin.write(pending)
                require(type(count) is int and 0 < count <= len(pending))
                pending = pending[count:]
            proc.stdin.close()
            reply = bytearray()
            while len(reply) <= _LIMIT:
                left()
                chunk = proc.stdout.read(_LIMIT + 1 - len(reply))
                left()
                if not chunk:
                    break
                reply.extend(chunk)
            require(len(reply) <= _LIMIT and proc.wait(timeout=left()) == 0
                    and proc.returncode == 0 and transport.node == node)
    left()
    result = json.loads(reply, object_pairs_hook=unique)
    require(reply == delivery._encode(result) + b"\n")
    left()
    return result


def _verify(reply, request, env, series, workspace, now):
    expected = dict(request=digest(request), user=env.ssh_user, uid=request["uid"],
                    boot_id=env.boot_id, volume_id=env.volume_id)
    if request["schema"] == "pod-tenant-environment-v2":
        expected["venv_sha256"] = request["venv_sha256"]
    metrics = ("free_ram", "free_disk", "free_vram", "total_vram")
    require(type(reply) is dict and reply.keys() == {*expected, *metrics, "observed", "gpu"}
            and all(type(reply[k]) is type(v) and reply[k] == v for k, v in expected.items())
            and is_hex(reply["gpu"]) and int(reply["gpu"], 16)
            and type(reply["observed"]) is float
            and request["issued"] <= now < request["expires"]
            and request["issued"] - 1 <= reply["observed"] <= now + 1
            and reply["observed"] + 1 < request["expires"])
    for key in metrics:
        number(reply[key], 1)
    require(reply["free_disk"] >= series.disk_bytes and reply["free_ram"] >= series.ram_bytes
            and reply["free_vram"] <= reply["total_vram"])
    Memory(reply["free_ram"], reply["free_vram"]).admit(workspace)


def _request(*, root, volume, state, node, uid, issued, expires, challenge, binding, identity,
             launch, environment, receiver, manifest, receipt, code, models, check, venv):
    request = dict(schema="pod-tenant-environment-v1", challenge=challenge,
                   issued=issued, expires=expires, root=root, volume=volume, uid=uid,
                   state=state, node=node, binding=binding, identity=identity,
                   launch=launch, environment=environment, receiver_sha256=receiver,
                   manifest_sha256=manifest, receipt=receipt, standalone_sha256=code,
                   models_sha256=models, check_sha256=check)
    if venv is not None:
        request.update(schema="pod-tenant-environment-v2", installation=code, venv_sha256=venv)
    return request


def sealed_request_bound(*, root, volume, state, node):
    """Call before deliver with the planned v2 paths and node; return an upper bound in bytes.

    Raises ValueError unless the canonical request is guaranteed to fit. This is
    a size check only, never authorization. _exchange still checks the actual bytes.
    """
    require(type(root) is str and len(root) <= 1024 and root.endswith("/root"))
    destination = root.removesuffix("/root")
    require(re.fullmatch(r"(/[A-Za-z0-9_][A-Za-z0-9_.-]{0,254})+", destination)
            and type(volume) is str and volume and destination.startswith(volume + "/")
            and type(state) is str and re.fullmatch(re.escape(root) + r"/sessions/[a-f0-9]{32}", state)
            and is_hex(node, 64))
    # Binary64 JSON: sign, 17 digits, point, 'e', exponent sign and up to 3 digits.
    # Integer expiry lies between Unix time and issued + _TTL (shorter on 64-bit clocks).
    widest = -sys.float_info.max
    fixed = "0"*64  # SHA-256 fields and the hex-encoded 32-byte challenge
    request = _request(root=root, volume=volume, state=state, node=node, uid=2**32 - 2,
                       issued=widest, expires=widest, challenge=fixed, binding=fixed, identity=fixed,
                       launch=fixed, environment=fixed, receiver=fixed, manifest=fixed,
                       receipt=fixed, code=fixed, models=fixed, check=fixed, venv=fixed)
    size = len(delivery._encode(request))
    require(size <= _LIMIT)
    return size


def attest(tenant, series, binding, transport, *, approval, receipt, volume, uid, deadline):
    """Manual v1 observation only. A matching receipt is not evidence of installation."""
    return _attest(tenant, series, binding, transport, approval, receipt, volume, uid, deadline,
                   sealed=False)


def attest_sealed(tenant, series, binding, transport, *, approval, evidence, volume, uid, deadline):
    """Fresh v2 preflight with install_sealed evidence; never fall back to v1.

    approval is the operator's independent install_ssh approval, not fields
    reconstructed from evidence. The caller must hold the binding and supply
    the Unix launch deadline. All hashing shares the same SSH time budget.
    """
    return _attest(tenant, series, binding, transport, approval, evidence, volume, uid, deadline,
                   sealed=True)


def _attest(tenant, series, binding, transport, approval, evidence, volume, uid, deadline, *, sealed):
    start, issued = time.monotonic(), time.time()
    require(type(tenant) is TenantPython and tenant._series is None and type(series) is Series
            and type(series.portions) is tuple and series.portions
            and type(deadline) in (float, int) and math.isfinite(deadline) and issued < deadline
            and type(uid) is int and 0 < uid < 2**32 - 1)
    check_cuda_series(series)
    env, config = tenant.environment, tenant._config
    install_binding = installer._binding(transport, **approval)
    destination, pins = install_binding
    node, receiver, code, models, check, manifest = pins
    root = destination + "/root"
    require(type(env) is Environment and env.node == node and env.api_port == transport.api_port == 8189
            and env.ssh_user == transport.user and tenant._server is None
            and tenant.root == root and tenant.installation == series.image_sha256 == code
            and type(volume) is str and destination.startswith(volume + "/") and volume)
    expected = dict(schema=install.SCHEMA, ok=True, python="3.11", cuda="12.6",
                    runtime_checked=True, imports_checked=True, standalone_sha256=code,
                    models_sha256=models, check_sha256=check)
    if sealed:
        receipt, pin = installer.sealed_installation(evidence, install_binding)
        require(is_hex(pin, 64))
    else:
        receipt = evidence
    require(type(receipt) is dict and digest(receipt) == digest(expected))
    require(type(binding) is dict and binding.keys() == {"instance_id", "session", "generation", "deadline"}
            and identifier(binding["instance_id"]) and is_hex(binding["session"])
            and number(binding["generation"], 1) and type(binding["deadline"]) in (int, float)
            and math.isfinite(binding["deadline"]) and config["deadline"] < binding["deadline"])
    plans = _validate(config, root)
    require(len({p.ref for p in series.portions}) == len({p.session_id for p in plans}) == len(plans))
    for plan, slot, part in zip(plans, config["slots"], series.portions, strict=True):
        session = part.session
        require(type(part) is Portion and type(session) is Session
                and plan.role == "tag" and plan.partition == "ordinary" and plan == part.plan
                and session.node == node and session.session_id == plan.session_id
                and session.generation == plan.generation and session.journal_id == slot["journal_id"]
                and session.deadline == slot["until"] and is_hex(part.ref))
    launch = launch_manifest(root, code, env, config, series.portions,
                             number(series.ram_bytes, 1), number(series.disk_bytes, 1))
    require(digest(launch) == digest(tenant._manifest) == series.launch_sha256
            and digest(config) == series.resources_sha256)
    up, down = budget(config)
    require(series.install_bytes >= up and series.setup_download >= down
            and number(series.setup_s, 15) and deadline <= issued + series.setup_s)
    expires = min(deadline, issued + _TTL, config["slots"][0]["until"])
    end = start + (expires - issued)
    identity = dict(uid=uid, user=env.ssh_user, boot_id=env.boot_id, volume_id=env.volume_id)
    request = _request(root=root, volume=volume, state=config["directory"], node=node, uid=uid,
                       issued=issued, expires=expires, challenge=secrets.token_hex(32),
                       binding=digest(binding), identity=digest(identity), launch=series.launch_sha256,
                       environment=env.commitment, receiver=receiver, manifest=manifest,
                       receipt=digest(expected), code=code, models=models, check=check,
                       venv=pin if sealed else None)
    workspace = Memory(**config["workspace"])
    require(delivery._remaining(end) > 1)
    reply = _exchange(transport, request, end)
    delivery._remaining(end)
    _verify(reply, request, env, series, workspace, time.time())
    if sealed:
        current = installer._binding(transport, **approval)
        require(current == install_binding
                and installer.sealed_installation(evidence, current) == (expected, pin))
    require(tenant._series is None and transport.node == node and digest(binding) == request["binding"]
            and digest(tenant._config) == series.resources_sha256
            and digest(tenant._manifest) == request["launch"] and tenant.environment == env
            and tenant.root == root and tenant.installation == code)
    delivery._remaining(end)
    require(issued <= time.time() < expires)
    return dict(request, **{k: v for k, v in reply.items() if k != "request"})

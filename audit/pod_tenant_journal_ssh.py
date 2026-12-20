"""Owned, single-writer Linux slot only. Use install_ssh.deliver, then this
module's install and send, with independent approvals. No attach or recovery.
Keep the account, slot and local staging private throughout. Reconcile any
interruption manually. Historical send publishes <destination>/state only.
For tenant_series use install_v2 -> send_v2 -> sealed_journal with independently
approved config.directory and launch digest. Neither receipt authorizes a launch.

The absolute monotonic deadline is cooperative around synchronous verify()
(including SQLite), individual filesystem operations and process creation:
they can block past it. The SSH watchdog covers pipes after spawn. Linux
SIGALRM cannot bound uninterruptible filesystem I/O either. Require external
lifetime limits, clocks within one second and Linux libc/FS RENAME_NOREPLACE.
Timeout after publication is an unknown outcome, never permission to retry.
"""
from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
import shlex
import subprocess
import threading
import time
import weakref

from audit import pod_tenant_delivery as delivery, pod_tenant_install_ssh as installer
from audit import pod_tenant_journals as journals, pod_tenant_transfer as transfer
from audit.pod_tenant_ssh import _validate
from manager.pod_client import canonical
from manager.pod_transport import unique
from wdv3_server.contract import digest, is_hex


_READY = b"pod-tenant-state-reserved-v1\n"
_READY_V2 = b"pod-tenant-state-reserved-v2\n"
_NAMES = ("jobs.sqlite", "jobs.sqlite.bindings")

# Only this trusted literal runs on the host. No imports from the installation,
# SQLite parsing, extraction of supplied paths or execution of incoming bytes.
_BOOTSTRAP = r'''
import ctypes, hashlib, json, os, re, signal, stat, sys, time
from pathlib import Path

def require(ok):
    if not ok:
        raise ValueError

def directory(path, mode):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
            and stat.S_IMODE(info.st_mode) == mode)
    return info

def exact(path, names):
    missing = set(names)
    with os.scandir(path) as entries:
        for entry in entries:
            missing.remove(entry.name)
    require(not missing)

def host(slot):
    uid = os.getuid()
    require(sys.platform == "linux" and 0 < uid == os.geteuid()
            and 0 < os.getgid() == os.getegid() and 0 not in os.getgroups())
    caps = {"CapEff", "CapPrm", "CapAmb", "CapInh"}
    for line in Path("/proc/self/status").read_text(encoding="ascii", errors="replace").splitlines():
        key, sep, value = line.partition(":")
        if key in caps:
            require(sep and int(value, 16) == 0)
            caps.remove(key)
    require(not caps)
    for parent in reversed(slot.parents):
        info = parent.lstat()
        require(stat.S_ISDIR(info.st_mode) and info.st_uid in (0, uid)
                and not info.st_mode & 0o022)

def reserve(slot):
    host(slot)
    directory(slot, 0o700)
    exact(slot, ("check", "root"))
    directory(slot / "check", 0o700)
    root = slot / "root"
    directory(root, 0o700)
    exact(root, ("standalone", "models", ".install", "wdv3-venv"))
    for name in ("standalone", "models", ".install", "wdv3-venv"):
        directory(root / name, 0o500 if name in ("standalone", "models") else 0o700)
    claim = slot / ".journal-claim"
    claim.mkdir(mode=0o700)
    directory(claim, 0o700)
    pending = claim / "pending"
    pending.mkdir(mode=0o700)
    directory(pending, 0o700)
    return pending

def publish(pending, state):
    # AT_FDCWD, RENAME_NOREPLACE. No check-then-rename fallback, even for
    # an empty destination directory. The exclusive claim survives rename.
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(pending), -100, os.fsencode(state), 1) != 0:
        raise OSError(ctypes.get_errno(), "journal publication failed")

def receive(state, stream, count, size, pin):
    base = directory(state, 0o700)
    exact(state, ())
    names = ("jobs.sqlite", "jobs.sqlite.bindings")
    slots, files, folders = [], {}, {}
    def read(n):
        nonlocal size
        require(0 < n <= min(size, 65536))
        data = stream.read(n)
        require(len(data) == n)
        size -= n
        return data
    require(1 <= count <= 256)
    for _ in range(count):
        plan = read(32).hex()
        slots.append(dict(plan_sha256=plan, journal_id=read(16).hex(), grants_sha256=read(32).hex()))
        folder = state / plan
        folder.mkdir(mode=0o700)
        folders[plan] = directory(folder, 0o700)
        require(folders[plan].st_dev == base.st_dev)
        for name in names:
            length = int.from_bytes(read(4), "big")
            require(0 < length <= 1 << 20)
            digest = hashlib.sha256()
            stored = hashlib.sha256()
            path = folder / name
            flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            with os.fdopen(os.open(path, flags, 0o600), "w+b") as out:
                left = length
                while left:
                    data = read(min(left, 65536))
                    digest.update(data)
                    require(out.write(data) == len(data))
                    left -= len(data)
                out.flush()
                os.fsync(out.fileno())
                out.seek(0)
                left = length
                while left:
                    data = out.read(min(left, 65536))
                    require(data)
                    stored.update(data)
                    left -= len(data)
                require(out.read(1) == b"" and stored.digest() == digest.digest())
                info = os.fstat(out.fileno())
                require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
                        and info.st_uid == base.st_uid and info.st_dev == base.st_dev
                        and info.st_nlink == 1 and info.st_size == length
                        and os.path.samestat(info, path.lstat()))
            files[plan + "/" + name] = dict(bytes=length, sha256=digest.hexdigest())
    require(size == 0 and stream.read(1) == b"")
    require(os.path.samestat(base, directory(state, 0o700)))
    exact(state, folders)
    for plan, info in folders.items():
        require(os.path.samestat(info, directory(state / plan, 0o700)))
        exact(state / plan, names)
    manifest = dict(schema="pod-tenant-journals-v1", slots=slots, files=files)
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("ascii")
    require(hashlib.sha256(raw).hexdigest() == pin)

def run(raw, pin, count, size, seconds, until, *target):
    def expired(*_):
        raise TimeoutError
    budget = min(float(seconds), float(until) - time.time() - 1)
    end = time.monotonic() + budget
    def check_time():
        if time.monotonic() >= end or time.time() >= float(until) - 1:
            raise TimeoutError
    require(0 < budget <= 86400 and signal.SIGALRM not in signal.pthread_sigmask(signal.SIG_BLOCK, set())
            and signal.SIGALRM not in signal.sigpending()
            and signal.getitimer(signal.ITIMER_REAL) == (0, 0)
            and signal.getsignal(signal.SIGALRM) == signal.SIG_DFL)
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, budget)
    os.umask(0o077)
    slot = Path(raw)
    state = slot / "state"
    ready = b"pod-tenant-state-reserved-v1\n"
    receipt = dict(schema="pod-tenant-journal-ssh-v1", manifest_sha256=pin,
                   slots=int(count), wire_bytes=int(size))
    if target:
        path, launch = target
        sessions = slot / "root/sessions"
        require(re.fullmatch(re.escape(str(sessions)) + r"/[0-9a-f]{32}", path)
                and re.fullmatch(r"[0-9a-f]{64}", launch))
        state = Path(path)
        ready = b"pod-tenant-state-reserved-v2\n"
        receipt.update(schema="pod-tenant-journal-ssh-v2", launch=launch)
    pending = reserve(slot)
    if target:
        sessions.mkdir(mode=0o700)
        parent = directory(sessions, 0o700)
        require(parent.st_dev == pending.lstat().st_dev)
        exact(sessions, ())
    check_time()
    require(os.write(1, ready) == len(ready))
    receive(pending, sys.stdin.buffer, int(count), int(size), pin)
    if target:
        require(os.path.samestat(parent, directory(sessions, 0o700)))
        exact(sessions, ())
    check_time()
    publish(pending, state)
    receipt["directory"] = str(state)
    ack = (json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
    check_time()
    require(os.write(1, ack) == len(ack))
'''


def _require(ok):
    if not ok:
        raise ValueError("tenant journal transfer refused")


@dataclass(frozen=True)
class _Installed:
    claim: Callable[[tuple], bool]


def install(transport, delivered, *, deadline, **approval):
    """Consume the original delivery; only a verified SSH install grants one send."""
    binding = installer._binding(transport, **approval)
    installer.install(transport, delivered, deadline=deadline, **approval)
    # Copies share both the original binding and its one-shot lock.
    lock = threading.Lock()
    return _Installed(lambda requested: requested == binding and lock.acquire(blocking=False))


@dataclass(frozen=True, eq=False)
class _Pending:
    """Only the exact object returned by install_v2 identifies the shared claim."""


class _Confirmed:
    __slots__ = ("__weakref__",)


_pending = weakref.WeakKeyDictionary()
_confirmed = weakref.WeakKeyDictionary()


def install_v2(transport, delivered, *, deadline, **approval):
    """Consume the delivery once, retaining the sealed ACK privately until publication."""
    binding = installer._binding(transport, **approval)
    evidence = installer.install_sealed(transport, delivered, deadline=deadline, **approval)
    installer.sealed_installation(evidence, binding)
    delivery._remaining(deadline)
    handle = _Pending()
    _pending[handle] = evidence, threading.Lock()
    return handle


def sealed_journal(confirmation, binding):
    """Return original installation evidence and a fresh v2 receipt for this binding."""
    _require(type(confirmation) is _Confirmed)
    record = _confirmed.get(confirmation)
    _require(record is not None)
    evidence, raw = record
    installer.sealed_installation(evidence, binding)
    return evidence, json.loads(raw)


class _Blocks(list):
    """Keep immutable chunks from delivery._copy, including short reads."""

    def write(self, block):
        _require(0 < len(block) <= delivery.BLOCK)
        self.append(bytes(block))
        return len(block)


def _snapshot(directory, plans, pin, ids, deadline, max_bytes, remaining):
    root = Path(directory)
    remaining()
    prepared = journals.verify(root, plans, expected_manifest_sha256=pin)
    remaining()
    _require(type(ids) is tuple and ids == prepared.journal_ids)
    manifest = json.loads(prepared.manifest)
    # Each slot has 32 + 16 + 32 identity bytes and two uint32 lengths.
    size = 88 * len(ids) + sum(record["bytes"] for record in manifest["files"].values())
    _require(size <= max_bytes)
    # Freeze and rehash every block before opening SSH. Never stream a changed
    # source first and discover its digest mismatch after disclosure.
    blocks = _Blocks()
    for slot in manifest["slots"]:
        plan = slot["plan_sha256"]
        blocks.append(bytes.fromhex(plan + slot["journal_id"] + slot["grants_sha256"]))
        for name in _NAMES:
            remaining()
            key = plan + "/" + name
            record = manifest["files"][key]
            blocks.append(record["bytes"].to_bytes(4, "big"))
            actual, _, _ = delivery._source(root / key, deadline, limit=1 << 20, out=blocks)
            remaining()
            _require(actual == [record["bytes"], record["sha256"]])
    _require(sum(map(len, blocks)) == size)
    return blocks


def send(transport, installed, directory, plans, *, expected_journals_sha256,
         expected_journal_ids, deadline, max_bytes, **approval):
    """Historical v1 only; max_bytes covers the exec command plus stdin."""
    return _send(transport, installed, directory, plans, expected_journals_sha256,
                 expected_journal_ids, deadline, max_bytes, approval, ())


def send_v2(transport, installed, directory, plans, *, config, launch, slot_refs, expected_directory,
            expected_launch_sha256, expected_journals_sha256, expected_journal_ids,
            deadline, max_bytes, **approval):
    """Pin ordered portion refs and return opaque confirmation for sealed_journal."""
    start = time.monotonic()
    wall = time.time()
    _require(delivery._remaining(deadline) <= 86400)
    binding = installer._binding(transport, **approval)
    destination, pins = binding
    node, _, code, *_ = pins
    root = destination + "/root"
    _require(type(expected_directory) is str and type(expected_launch_sha256) is str
             and delivery._pin(expected_launch_sha256))
    raw = canonical(config)
    _require(len(raw) + 1 <= 4 * 1024 * 1024)
    config = json.loads(raw, object_pairs_hook=unique)
    launch = json.loads(canonical(launch), object_pairs_hook=unique)
    _require(type(launch) is dict and type(config) is dict
             and launch.keys() == {"profile", "root", "installation", "environment", "node",
                                   "bootstrap", "slots", "ram", "disk", "deadline"}
             and digest(launch) == expected_launch_sha256
             and launch["profile"] == "tenant-python-v1" and launch["root"] == root
             and launch["node"] == node and launch["installation"] == code
             and launch["bootstrap"] == digest(config) and launch["deadline"] == config["deadline"]
             and config["directory"] == expected_directory)
    validated = tuple(_validate(config, root))
    slots = config["slots"]
    _require(type(slot_refs) is tuple and len(slot_refs) == len(slots)
             and all(is_hex(ref) for ref in slot_refs) and len(set(slot_refs)) == len(slots)
             and type(plans) in (tuple, list) and validated == tuple(plans)
             and tuple(slot["journal_id"] for slot in slots) == expected_journal_ids)
    _require(launch["slots"] == digest([
        dict(ref=ref, plan=plan.sha256, journal=slot["journal_id"], until=slot["until"])
        for ref, plan, slot in zip(slot_refs, validated, slots, strict=True)]))
    for (_, grants), slot in zip(journals._slots(validated), slots, strict=True):
        _require(canonical(grants) == canonical(slot["grants"]))
    until = slots[0]["until"]
    deadline = min(deadline, start + (until - wall))
    receipt = _send(transport, installed, directory, validated, expected_journals_sha256,
                    expected_journal_ids, deadline, max_bytes, approval,
                    (expected_directory, expected_launch_sha256), until)
    evidence, _ = _pending[installed]
    installer.sealed_installation(evidence, binding)
    raw = delivery._encode(receipt)
    delivery._remaining(deadline)
    if time.time() >= until:
        raise TimeoutError
    confirmation = _Confirmed()
    _confirmed[confirmation] = evidence, raw
    return confirmation


def _send(transport, installed, directory, plans, expected_journals_sha256,
          expected_journal_ids, deadline, max_bytes, approval, target, until=None):
    wall = time.time()
    budget = delivery._remaining(deadline)
    _require(budget <= 86400 and type(max_bytes) is int and max_bytes > 0)
    binding = installer._binding(transport, **approval)
    if type(installed) is _Pending:
        record = _pending.get(installed)
        _require(record is not None)
        evidence, lock = record
        installer.sealed_installation(evidence, binding)
    else:
        _require(not target and type(installed) is _Installed)

    def remaining():
        left = delivery._remaining(deadline)
        if until is not None:
            left = min(left, until - time.time())
            if left <= 0:
                raise TimeoutError
        return left

    destination, (node, *_) = binding
    pin = delivery._pin(expected_journals_sha256)
    blocks = _snapshot(directory, plans, pin, expected_journal_ids, deadline, max_bytes, remaining)
    size = sum(map(len, blocks))
    count = len(expected_journal_ids)
    expires = wall + budget if until is None else min(wall + budget, until)
    command = "exec " + shlex.join([
        "/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "/usr/bin/python3.11", "-ISB",
        "-c", _BOOTSTRAP + "\nrun(*sys.argv[1:])", destination, pin, str(count), str(size),
        f"{remaining():.16e}", f"{expires:.16e}", *target,
    ])
    _require(len(command.encode("ascii")) + size <= max_bytes)
    receipt = dict(schema="pod-tenant-journal-ssh-v1", manifest_sha256=pin,
                   slots=count, wire_bytes=size, directory=destination + "/state")
    ready = _READY
    if target:
        ready = _READY_V2
        receipt.update(schema="pod-tenant-journal-ssh-v2", directory=target[0], launch=target[1])
    ack = delivery._encode(receipt) + b"\n"
    with transfer._pinned_command(transport, node, command) as args:
        remaining()
        if type(installed) is _Pending:
            _require(lock.acquire(blocking=False))
        else:
            _require(installed.claim(binding))
        try:
            with transfer._session(args, deadline) as proc:
                _require(delivery._read(proc.stdout, len(ready), deadline) == ready
                         and transport.node == node)
                sink = transfer._Sink(proc.stdin, size, deadline)
                for block in blocks:
                    remaining()
                    delivery._write(sink, block, deadline)
                _require(sink.sent == size)
                proc.stdin.close()
                _require(delivery._read(proc.stdout, len(ack), deadline) == ack
                         and proc.stdout.read(1) == b"")
                status = proc.wait(timeout=remaining())
                _require(type(status) is int and status == 0 and proc.returncode == 0
                         and transport.node == node)
        except Exception as exc:
            timed_out = isinstance(exc, (TimeoutError, subprocess.TimeoutExpired))
            error = (TimeoutError if timed_out else RuntimeError)("tenant journal transfer unconfirmed")
            if transfer._REAP_NOTE in getattr(exc, "__notes__", ()):
                error.add_note(transfer._REAP_NOTE)
            raise error from None
    remaining()
    return receipt

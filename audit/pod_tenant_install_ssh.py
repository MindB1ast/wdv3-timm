"""Explicit operator steps for a dedicated, authorized, owned Linux account.

Call deliver(...) once, then either install(...) or install_sealed(...) separately
with independent operator pins. Keep the slot private with no other writers.
Both deadlines are absolute monotonic times; synchronize UTC within one
second. Require external lifetime/resource limits including descendants:
loss of SSH does not establish remote cleanup. Reconcile any unknown outcome
manually; never redeliver or retry. This is not launch authorization.
For sealing, budget time for a full tree read and metadata recheck inside
the same deadline, in addition to installation, cleanup and SSH overhead.
The six-second cleanup/report reserve is not a hashing allowance.
"""

import _thread
from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
import re
import secrets
import shlex
import subprocess
import threading
import time
import weakref

from audit import pod_tenant_delivery as delivery, pod_tenant_transfer as transfer
from manager.pod_transport import SSHTransport


# Five seconds for installer group cleanup, one for reporting. Clock skew
# is deducted separately. The trusted exec request contains no delivered code.
_RESERVE = 6
_BOOTSTRAP = r'''
import hashlib, os, signal, stat, sys, time
from pathlib import Path

def require(ok):
    if not ok:
        raise ValueError

def exact(folder, names):
    missing = set(names)
    with os.scandir(folder) as entries:
        for entry in entries:
            missing.remove(entry.name)
    require(not missing)

def checked(slot, pin):
    uid = os.getuid()
    require(sys.platform == "linux" and 0 < uid == os.geteuid()
            and 0 < os.getgid() == os.getegid() and 0 not in os.getgroups())
    status = Path("/proc/self/status").read_text(encoding="ascii", errors="replace")
    caps = {}
    for line in status.splitlines():
        key, sep, value = line.partition(":")
        if key in ("CapEff", "CapPrm", "CapAmb", "CapInh"):
            require(sep and key not in caps and int(value, 16) == 0)
            caps[key] = value
    require(len(caps) == 4)
    for parent in reversed(slot.parents):
        info = parent.lstat()
        require(stat.S_ISDIR(info.st_mode) and info.st_uid in (0, uid)
                and not info.st_mode & 0o022)
    root = slot / "root"
    check = slot / "check"
    audit = check / "audit"
    names = ("pod_cuda_image.py", "pod_cuda_linux.lock", "pod_standalone_bundle.py",
             "pod_standalone_models.py", "pod_tenant_install.py", "remote_package.py")
    for folder, expected in ((slot, ("root", "check")), (root, ("standalone", "models")),
                             (check, ("audit",)), (audit, names)):
        info = folder.lstat()
        require(stat.S_ISDIR(info.st_mode) and info.st_uid == uid
                and stat.S_IMODE(info.st_mode) == 0o700)
        exact(folder, expected)
    for folder in (root / "standalone", root / "models"):
        info = folder.lstat()
        require(stat.S_ISDIR(info.st_mode) and info.st_uid == uid
                and stat.S_IMODE(info.st_mode) == 0o500)
    record = hashlib.sha256()
    installer = audit / "pod_tenant_install.py"
    for name in names:
        path = audit / name
        info = path.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_uid == uid
                and stat.S_IMODE(info.st_mode) == 0o600 and info.st_nlink == 1
                and 0 < info.st_size <= 2 << 20)
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
            require(os.path.samestat(info, os.fstat(f.fileno())))
            data = f.read(info.st_size + 1)
            require(len(data) == info.st_size and os.path.samestat(info, path.lstat()))
        digest = hashlib.sha256(data).hexdigest()
        record.update(f"{digest}  audit/{name}\n".encode("ascii"))
        if path == installer:
            source = data
    require(record.hexdigest() == pin)
    return installer, source

def run(argv, seal=None):
    raw, check, code, models, seconds, until, reserve = argv
    start = time.monotonic()
    end = start + min(float(seconds), float(until) - time.time() - 1)
    def left():
        return min(end - time.monotonic(), float(until) - time.time() - 1)
    def expired(*_):
        raise TimeoutError
    require(signal.SIGALRM not in signal.pthread_sigmask(signal.SIG_BLOCK, set())
            and signal.SIGALRM not in signal.sigpending()
            and signal.getitimer(signal.ITIMER_REAL) == (0, 0)
            and signal.getsignal(signal.SIGALRM) == signal.SIG_DFL)
    budget = left()
    require(budget >= int(reserve) + 1)
    signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, budget)
        status = verified_install(raw, check, code, models, int(reserve), left)
        if seal is not None and type(status) is int and status == 0:
            pin = venv_digest(Path(raw) / "root/wdv3-venv")
            require(left() > 0)
            line = ("pod-tenant-install-v2 " + seal + " " + pin + "\n").encode("ascii")
            require(os.write(1, line) == len(line) and left() > 0)
        return status
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, signal.SIG_DFL)

def verified_install(raw, check, code, models, reserve, left):
    require(sys.stdin.buffer.read(2) == b"1")
    require(left() >= reserve + 1)
    slot = Path(raw)
    path, source = checked(slot, check)
    require(left() >= reserve + 1)
    scope = {"__file__": str(path), "__name__": "verified_installer"}
    exec(compile(source, str(path), "exec"), scope)
    duration = min(7200, int(left() - reserve))
    require(duration > 0)
    status = scope["main"]([str(slot / "root"), check, code, models, str(duration)])
    require(left() > 0)
    return status
'''


def _require(ok):
    if not ok:
        raise ValueError("tenant installation refused")


def _binding(transport, expected_node, destination, receiver_sha256, standalone_sha256,
             models_sha256, check_sha256, expected_manifest_sha256):
    pins = (expected_node, receiver_sha256, standalone_sha256, models_sha256,
            check_sha256, expected_manifest_sha256)
    for pin in pins:
        _require(type(pin) is str and delivery._pin(pin))
    _require(type(transport) is SSHTransport and transport.user != "root"
             and transport.node == expected_node)
    _require(type(destination) is str and len(destination) <= 1019
             and re.fullmatch(r"(/[A-Za-z0-9_][A-Za-z0-9_.-]{0,254})+", destination))
    return destination, pins


@dataclass(frozen=True)
class _Delivered:
    binding: tuple
    receipt: dict
    # An init field is carried over by dataclasses.replace, even before claim.
    claim: threading.Lock = field(default_factory=threading.Lock, repr=False)


@dataclass(frozen=True)
class _DeliveryRecord:
    owner: int
    original: weakref.ReferenceType
    binding: tuple
    receipt: bytes
    # Never exposed through _Delivered; releasing its visible lock cannot retry.
    consumed: threading.Lock = field(default_factory=threading.Lock)


# The lock survives historical v1 dataclasses.replace copies. Keep only a
# weak reference to the original so the record cannot retain its own key.
_deliveries = weakref.WeakKeyDictionary()


def _delivery_record(delivered, binding, sealed):
    _require(type(delivered) is _Delivered and delivered.binding == binding)
    claim = delivered.claim
    _require(type(claim) is _thread.LockType)
    record = _deliveries.get(claim)
    _require(record is not None and record.owner == os.getpid() and record.binding == binding)
    if sealed:
        _require(record.original() is delivered)
        try:
            snapshot = delivery._encode(delivered.receipt)
        except (ValueError, TypeError, RecursionError):
            raise ValueError("tenant installation refused") from None
        _require(snapshot == record.receipt)
    return claim, record


def deliver(transport, standalone, models, check, *, deadline, max_bytes, **approval):
    """Same inputs as transfer.transfer; retain node and slot omitted from its receipt."""
    binding = _binding(transport, **approval)
    receipt = transfer.transfer(transport, standalone, models, check, deadline=deadline,
                                max_bytes=max_bytes, **approval)
    delivered = _Delivered(binding, receipt)
    _deliveries[delivered.claim] = _DeliveryRecord(
        os.getpid(), weakref.ref(delivered), binding, delivery._encode(receipt))
    return delivered


def install(transport, delivered, *, destination, expected_node, receiver_sha256,
            standalone_sha256, models_sha256, check_sha256, expected_manifest_sha256, deadline):
    """Consume one successful delivery. Return only an exact installer success receipt."""
    return _install(transport, delivered, destination, expected_node, receiver_sha256,
                    standalone_sha256, models_sha256, check_sha256, expected_manifest_sha256,
                    deadline, sealed=False)


class _Installed:
    """Opaque identity; neither copying nor reconstructing it copies the ACK."""
    __slots__ = ("__weakref__",)


_acks = weakref.WeakKeyDictionary()


def sealed_installation(evidence, binding):
    """Return a copy of the historical v1 receipt and the installation-time pin.

    Rebuild _binding independently. Repeated reads only support comparing a
    fresh pre-launch measurement; they neither check current state nor grant launch.
    """
    _require(type(evidence) is _Installed)
    record = _acks.get(evidence)
    _require(record is not None and record[0] == os.getpid() and record[1] == binding)
    return json.loads(record[2]), record[3]


def install_sealed(transport, delivered, *, destination, expected_node, receiver_sha256,
                   standalone_sha256, models_sha256, check_sha256, expected_manifest_sha256,
                   deadline):
    """Consume the original deliver result; return process-local historical ACK evidence.

    Allow for hashing in the absolute installation deadline. No extension or retry.
    """
    return _install(transport, delivered, destination, expected_node, receiver_sha256,
                    standalone_sha256, models_sha256, check_sha256, expected_manifest_sha256,
                    deadline, sealed=True)


def _install(transport, delivered, destination, expected_node, receiver_sha256,
             standalone_sha256, models_sha256, check_sha256, expected_manifest_sha256,
             deadline, *, sealed):
    wall = time.time()
    budget = delivery._remaining(deadline)
    _require(budget <= 86400)
    binding = _binding(transport, expected_node, destination, receiver_sha256, standalone_sha256,
                       models_sha256, check_sha256, expected_manifest_sha256)
    claim, record = _delivery_record(delivered, binding, sealed)
    pins = dict(check_sha256=check_sha256, standalone_sha256=standalone_sha256,
                models_sha256=models_sha256)
    upload = json.loads(record.receipt) if sealed else delivered.receipt
    report = upload["delivery"]
    _require(upload["receiver_sha256"] == receiver_sha256
             and report["schema"] == delivery.SCHEMA
             and report["manifest_sha256"] == expected_manifest_sha256
             and all(report[key] == value for key, value in pins.items()))
    receipt = dict(schema="pod-tenant-install-v1", ok=True, **pins, python="3.11",
                   cuda="12.6", runtime_checked=True, imports_checked=True)
    ack = (json.dumps(receipt, sort_keys=True) + "\n").encode("ascii")
    source = _BOOTSTRAP + "\nraise SystemExit(run(sys.argv[1:]))"
    if sealed:
        from audit.pod_tenant_venv import VENV_DIGEST_SOURCE

        fingerprint = sha256(json.dumps(binding, separators=(",", ":")).encode("ascii")).hexdigest()
        seal = fingerprint + " " + secrets.token_hex(32)
        prefix = ("pod-tenant-install-v2 " + seal + " ").encode("ascii")
        source = (_BOOTSTRAP + "\n" + VENV_DIGEST_SOURCE
                  + f"\nraise SystemExit(run(sys.argv[1:], {seal!r}))")
    command = "exec " + shlex.join([
        "/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "HOME=" + destination + "/root",
        "/usr/bin/python3.11", "-ISB", "-c", source,
        destination, check_sha256, standalone_sha256, models_sha256,
        f"{delivery._remaining(deadline):.16e}", f"{wall + budget:.16e}", str(_RESERVE),
    ])
    with transfer._pinned_command(transport, expected_node, command) as args:
        if delivery._remaining(deadline) < _RESERVE + 2:
            raise TimeoutError
        if sealed:
            _require(_delivery_record(delivered, binding, sealed)[1] is record)
        _require(claim.acquire(blocking=False) and record.consumed.acquire(blocking=False))
        try:
            with transfer._session(args, deadline) as proc:
                _require(transport.node == expected_node)
                if sealed:
                    _require(_delivery_record(delivered, binding, sealed)[1] is record)
                if delivery._remaining(deadline) < _RESERVE + 2:
                    raise TimeoutError
                delivery._write(proc.stdin, b"1", deadline)
                proc.stdin.close()
                _require(delivery._read(proc.stdout, len(ack), deadline) == ack)
                if sealed:
                    line = delivery._read(proc.stdout, len(prefix) + 65, deadline)
                    _require(line.startswith(prefix) and line.endswith(b"\n"))
                    pin = delivery._pin(line[len(prefix):-1].decode("ascii"))
                _require(proc.stdout.read(1) == b"")
                status = proc.wait(timeout=delivery._remaining(deadline))
                _require(type(status) is int and status == 0 and proc.returncode == 0
                         and transport.node == expected_node)
        except Exception as exc:
            timed_out = isinstance(exc, (TimeoutError, subprocess.TimeoutExpired))
            error = (TimeoutError if timed_out else RuntimeError)("tenant installation unconfirmed")
            if transfer._REAP_NOTE in getattr(exc, "__notes__", ()):
                error.add_note(transfer._REAP_NOTE)
            raise error from None
    delivery._remaining(deadline)
    if sealed:
        evidence = _Installed()
        _acks[evidence] = (os.getpid(), binding, ack, pin)
        return evidence
    return receipt

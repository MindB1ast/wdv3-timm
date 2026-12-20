"""One operator upload to an owned, authorized Linux SSH account.

Use immutable private staging, private user TEMP and dedicated SSH files. Supply independent
pins for SSHTransport.node, the exact pod_tenant_delivery.py bytes and the
delivery plan. Deadline is absolute monotonic time. max_bytes covers the
SSH exec string and stdin, excluding SSH framing; ACK is counted separately.
An unconfirmed slot requires manual reconciliation. Never retry or remove it.
Synchronize both clocks within one second. The Linux receiver reserves that
second from the absolute UTC deadline, including SSH handshake time in the
budget. A fast receiver clock can therefore cut the transfer short by 2 s.

The deadline cannot interrupt synchronous Popen itself. SSH may already have
the exec request when Popen returns late, but no receiver or delivery bytes
are written to stdin. On failure, killing local SSH is followed by a separate
wait of up to one second for cleanup, even after the transfer deadline.
"""

from contextlib import contextmanager, suppress
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time

from audit import pod_tenant_delivery as delivery
from manager.pod_transport import SSHTransport


# The source pin travels in the trusted exec request, outside the data stream.
# Keep one buffered reader across the boundary; it may already hold file bytes.
_BOOTSTRAP = """\
import hashlib, json, signal, sys, time
pin, size, seconds, until, dest, code, models, check, manifest = sys.argv[1:]
start = time.monotonic()
end = start + min(float(seconds), float(until) - time.time() - 1.0)
left = end - time.monotonic()
if left <= 0:
    raise SystemExit(1)
signal.setitimer(signal.ITIMER_REAL, left)
stream = sys.stdin.buffer
n = int(size)
if not 0 < n <= 65536:
    raise SystemExit(1)
source = stream.read(n)
if len(source) != n or hashlib.sha256(source).hexdigest() != pin:
    raise SystemExit(1)
scope = {"__name__": "trusted_receiver"}
exec(compile(source, "<receiver>", "exec"), scope)
signal.setitimer(signal.ITIMER_REAL, 0)
report = scope["receive"](stream, dest, deadline=end, standalone_sha256=code,
    models_sha256=models, check_sha256=check, expected_manifest_sha256=manifest)
if time.monotonic() >= end or time.time() + 1.0 >= float(until):
    raise SystemExit(1)
print(json.dumps([pin, dest, report], sort_keys=True, separators=(",", ":")), flush=True)
"""


def _require(ok):
    if not ok:
        raise ValueError("tenant transfer refused")


class _Sink:
    def __init__(self, pipe, limit, deadline):
        self.pipe = pipe
        self.limit = limit
        self.deadline = deadline
        self.sent = 0

    def write(self, block):
        delivery._remaining(self.deadline)
        _require(0 < len(block) <= min(delivery.BLOCK, self.limit - self.sent))
        count = self.pipe.write(block)
        _require(type(count) is int and 0 < count <= len(block))
        self.sent += count
        return count


_REAP_NOTE = "local SSH reap unconfirmed"


def _kill(proc):
    with suppress(OSError):
        proc.kill()


@contextmanager
def _pinned_command(transport, expected_node, command):
    # Validate the copy OpenSSH will actually open, not just its mutable origin.
    with tempfile.TemporaryDirectory(prefix="tenant-ssh-") as directory:
        path = Path(directory).absolute() / "known_hosts"
        with transport.known_hosts.open("rb") as original:
            data = original.read(4097)
        _require(0 < len(data) <= 4096)
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY |
                               getattr(os, "O_BINARY", 0), 0o600), "wb") as out:
            out.write(data)
        pinned = replace(transport, known_hosts=path)
        _require(pinned.node == expected_node and transport.node == expected_node)
        args = pinned.command()
        _require("-T" in args and args[-3:-1] == ["-W", f"127.0.0.1:{pinned.api_port}"])
        args = [*args[:-3], args[-1], command]
        if sys.platform == "win32":
            # CreateProcessW includes the terminating NUL in its UTF-16 limit.
            _require(len(subprocess.list2cmdline(args).encode("utf-16-le")) // 2 < 32767)
        yield args


@contextmanager
def _session(args, deadline):
    # Unbuffered pipes: killing local ssh interrupts blocked reads and writes,
    # and closing stdin on failure cannot flush a pending buffered payload.
    proc = subprocess.Popen(args, bufsize=0, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    fired = threading.Event()

    def expire():
        # Windows timer waits can finish before monotonic() reaches deadline.
        # Publish the cause before kill wakes a blocked pipe operation.
        fired.set()
        _kill(proc)

    with proc.stdout, proc.stdin:
        try:
            # Check immediately after the uninterruptible spawn, before yielding
            # either pipe. A late child still goes through kill and bounded reap.
            remaining = delivery._remaining(deadline)
            timer = threading.Timer(remaining, expire)
            timer.start()
            try:
                yield proc
            except Exception:
                if fired.is_set():
                    raise TimeoutError from None
                raise
            finally:
                timer.cancel()
            if fired.is_set():
                raise TimeoutError
            _require(proc.returncode is not None)
        except BaseException as primary:
            if proc.returncode is None:
                try:
                    _kill(proc)
                    status = proc.wait(timeout=1)
                    _require(type(status) is int and status == proc.returncode)
                except Exception:
                    # TimeoutExpired includes the command. Keep only a safe note.
                    primary.add_note(_REAP_NOTE)
            raise


def transfer(transport, standalone, models, check, *, destination, expected_node,
             receiver_sha256, standalone_sha256, models_sha256, check_sha256,
             expected_manifest_sha256, max_bytes, deadline):
    """Return a verified receipt only after exact stdout, EOF and SSH exit 0."""
    _require(type(transport) is SSHTransport and transport.user != "root"
             and transport.node == delivery._pin(expected_node))
    # ASCII only: each component's character count is its Linux byte length.
    _require(type(destination) is str and len(destination) <= 1019
             and re.fullmatch(r"(/[A-Za-z0-9_][A-Za-z0-9_.-]{0,254})+", destination))
    _require(type(max_bytes) is int and max_bytes > 0)
    wall = time.time()
    budget = delivery._remaining(deadline)
    _require(budget <= 86400)
    until = wall + budget
    with Path(__file__).with_name("pod_tenant_delivery.py").open("rb") as stream:
        source = stream.read(delivery.BLOCK)
        _require(source and not stream.read(1)
                 and sha256(source).hexdigest() == delivery._pin(receiver_sha256))

    pins = dict(standalone_sha256=standalone_sha256, models_sha256=models_sha256,
                check_sha256=check_sha256)
    inputs = standalone, models, check
    plan = delivery.plan(*inputs, **pins, deadline=deadline)
    _require(plan["manifest_sha256"] == delivery._pin(expected_manifest_sha256))
    command = "exec " + shlex.join([
        "/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "/usr/bin/python3", "-I", "-S", "-B",
        "-c", _BOOTSTRAP, receiver_sha256, str(len(source)), f"{delivery._remaining(deadline):.16e}",
        f"{until:.16e}", destination, standalone_sha256, models_sha256, check_sha256,
        expected_manifest_sha256,
    ])
    command_bytes = len(command.encode("ascii"))
    stdin_bytes = len(source) + plan["wire_bytes"]
    total = command_bytes + stdin_bytes
    _require(total <= max_bytes and transport.node == expected_node)
    ack = delivery._encode([receiver_sha256, destination, plan]) + b"\n"
    delivery._remaining(deadline)

    with _pinned_command(transport, expected_node, command) as args:
        delivery._remaining(deadline)
        try:
            with _session(args, deadline) as proc:
                _require(transport.node == expected_node)
                sink = _Sink(proc.stdin, stdin_bytes, deadline)
                delivery._write(sink, source, deadline)
                report = delivery.write(sink, *inputs, **pins, deadline=deadline,
                                        expected_manifest_sha256=expected_manifest_sha256)
                _require(sink.sent == stdin_bytes and delivery._encode(report) == delivery._encode(plan))
                proc.stdin.close()
                _require(delivery._read(proc.stdout, len(ack), deadline) == ack
                         and proc.stdout.read(1) == b"")
                status = proc.wait(timeout=delivery._remaining(deadline))
                _require(type(status) is int and status == 0 and proc.returncode == 0)
                _require(transport.node == expected_node)
        except Exception as exc:
            timed_out = isinstance(exc, (TimeoutError, subprocess.TimeoutExpired))
            error = (TimeoutError if timed_out else RuntimeError)("tenant transfer unconfirmed")
            if _REAP_NOTE in getattr(exc, "__notes__", ()):
                error.add_note(_REAP_NOTE)
            raise error from None
    delivery._remaining(deadline)
    return dict(delivery=plan, receiver_sha256=receiver_sha256, receiver_bytes=len(source),
                command_bytes=command_bytes, stdin_bytes=stdin_bytes, sent_bytes=total,
                ack_bytes=len(ack))

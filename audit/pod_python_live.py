"""One offline Python pack smoke test on an already running, watched rental.

Use python -m audit.pod_python_live --check-only --pack ... --manifest-sha256 ...
--install-sha256 ... before renting. For a live claim supply the approved offer,
current instance/session, dedicated key and independently obtained host pin.
Add --release PATH --models PATH together to include the model probe.
"""
import argparse
import asyncio
from asyncio import sleep
from contextlib import ExitStack, asynccontextmanager, closing, nullcontext
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import logging
from pathlib import Path
import re
import sqlite3
import sys
from threading import Event
import time

from . import pod_python_install as install, pod_python_receiver as receiver
from . import pod_standalone_bundle as standalone, remote_ssh as ssh
from .pod_tenant_live_host import require
from .remote_cohort_session import stopped
from .remote_package import regular
from .remote_rental import GPU, Plan, RECOVERY_DELAYS, Rental, STOP_MARGIN, digest

SECONDS = 2500
RESPONSE_MARGIN = 30
BLOCK = 1024 * 1024
WRITE_SIZE = 64 * 1024
UPLOAD_BPS = 6 * 1024 * 1024
REPLY = 4096
MODEL_REPLY = 8192
RAM_ACK = receiver.RAM_ACK
RAM_TIMEOUT = 30
DOWNLOAD = 4 * REPLY
PROBE = Path(__file__).with_name("pod_model_probe.py")
RUNTIME = PROBE.parent.parent / "wdv3_server" / "runtime.py"


@dataclass
class Entry:
    path: Path
    size: int
    sha256: str
    hashes: list[bytes] = field(default_factory=list)


def model_files(release, models, check):
    from . import pod_model_pack

    extra = dict(pod_model_pack.prepare(release, models, check))
    require({name.partition("/")[0] for name in extra} == {"app", "models"})
    source = regular(PROBE).read_bytes()
    extra["probe.py"] = (PROBE, len(source), hashlib.sha256(source).hexdigest())
    return {name: Entry(*extra[name]) for name in sorted(extra)}


def command(args, sizes, entries, seconds):
    extra = {name: (entry.size, entry.sha256) for name, entry in entries.items() if name not in sizes}
    params = (args.manifest_sha256, args.install_sha256, sizes, seconds)
    if not extra:
        return receiver.command(*params)
    # Check both at preflight and when rebuilding the command after reservation.
    entry = entries["app/wdv3_server/runtime.py"]
    require(0 < entry.size <= 1 << 20)
    with regular(entry.path).open("rb") as stream:
        runtime = stream.read(entry.size + 1)
    require(len(runtime) == entry.size and hashlib.sha256(runtime).hexdigest() == entry.sha256)
    reference = regular(RUNTIME).read_bytes()
    require(hashlib.sha256(runtime.replace(b"\r\n", b"\n")).digest()
            == hashlib.sha256(reference.replace(b"\r\n", b"\n")).digest())
    return receiver.command(*params, extra=extra)


def prepare(args, report, check):
    root = args.pack.absolute()
    require(regular(root / "manifest.json").stat().st_size <= 1 << 20)
    files = install.manifest(root, args.manifest_sha256)["files"]
    pins, lock = standalone._policy()
    expected = {"wheels/" + pin["file"]: pin["sha256"] for pin in pins.values()}
    expected.update({"install.py": args.install_sha256, install.LOCK: hashlib.sha256(lock).hexdigest(),
                     "python.tar.gz": files["python.tar.gz"]})
    require(len(files) == 75 and files == expected)
    files["manifest.json"] = args.manifest_sha256
    sizes = {name: regular(root / name).stat().st_size for name in sorted(files)}
    entries = {name: Entry(root / name, size, files[name]) for name, size in sizes.items()}
    release, models = getattr(args, "release", None), getattr(args, "models", None)
    require((release is None) == (models is None))
    if models is not None:
        entries.update(model_files(release, models, check))
    cmd = command(args, sizes, entries, SECONDS)
    for entry in entries.values():
        sha = hashlib.sha256()
        left = entry.size
        with regular(entry.path).open("rb") as stream:
            while left:
                chunk = stream.read(min(BLOCK, left))
                require(chunk)
                check()
                sha.update(chunk)
                entry.hashes.append(hashlib.sha256(chunk).digest())
                left -= len(chunk)
            require(not stream.read(1) and sha.hexdigest() == entry.sha256)
    total = sum(entry.size for entry in entries.values())
    report.update(files=len(entries), bytes=total, upload_bytes=total + len(cmd.encode()),
                  upload_limit_bytes_s=UPLOAD_BPS, upload_min_s=total / UPLOAD_BPS,
                  download_limit=4 * MODEL_REPLY if models is not None else DOWNLOAD, timeout_s=SECONDS)
    return sizes, entries


async def _admit(check, force=False):
    # Offline handoff and direct upload callers also supply synchronous checks.
    result = check(force=force)
    if inspect.isawaitable(result):
        await result


async def ram_gate(proc, report, check):
    report["stage"] = "ram_gate"
    raw = bytearray()
    end = time.monotonic() + RAM_TIMEOUT
    async with asyncio.timeout(RAM_TIMEOUT):
        while chunk := await proc.stdout.read(MODEL_REPLY + 1 - len(raw)):
            raw.extend(chunk)
            require(len(raw) <= MODEL_REPLY)
            await _admit(check)
            if raw == RAM_ACK:
                await _admit(check, True)
                require(time.monotonic() < end)
                return
            require(time.monotonic() < end and not raw.startswith(RAM_ACK))
        result = receiver.model_summary(bytes(raw))
        if result["success"] is False:
            report["receiver"] = result
        raise ValueError


async def read_reply(proc, report, limit, started=None):
    raw = bytearray()
    early = False
    if started is not None:
        # The sender resumes only when this task yields in read() or exits.
        started.set()
    while chunk := await proc.stdout.read(limit + 1 - len(raw)):
        # Any bytes already queued after ACK are a protocol violation. Do not
        # wait for another fragment or EOF before blocking the first write.
        require(report["stage"] != "ram_gate")
        early |= report["stage"] != "receiver"
        raw.extend(chunk)
        require(len(raw) <= limit)
    result = receiver.model_summary(bytes(raw)) if limit == MODEL_REPLY else receiver.summary(bytes(raw))
    if result["success"] is not True:
        report["receiver"] = result
        raise ValueError
    require(not early)
    return result


async def exchange(conn, cmd, root, sizes, blocks, check, report):
    await _admit(check, True)
    require(all(blocks[name].path == root.absolute() / name for name in sizes))
    limit = MODEL_REPLY if len(blocks) > len(sizes) else REPLY
    async with conn.create_process(cmd, encoding=None, window=limit, max_pktsize=limit) as proc:
        report.update(stage="upload", uploaded=0)
        started = None
        if limit == MODEL_REPLY:
            await ram_gate(proc, report, check)
            started = asyncio.Event()
        async with asyncio.TaskGroup() as group:
            reply = group.create_task(read_reply(proc, report, limit, started))
            if started is not None:
                await started.wait()
                require(not reply.done())
                report["stage"] = "upload"
            await upload(proc, sizes, blocks, check, report, reply)
        require(not await proc.stderr.read(1))
        await proc.wait_closed()
        require(proc.exit_status == 0)
        report["receiver"] = reply.result()


@asynccontextmanager
async def _write_permit(check, db, *, eof=False):
    if db is None:
        # Direct handoff callers provide their own per-write checks. Never
        # reuse a timed admission if there is no journal to invalidate it.
        await _admit(check, eof or isinstance(check, _Admission))
        yield
        return

    force = eof
    while True:
        await check(force)
        # Keep a read snapshot only across the synchronous write, never drain
        # or recovery. A busy/changed journal requires a fresh supervised check.
        with db:
            db.execute("BEGIN")
            try:
                row = db.execute("SELECT state FROM journal ORDER BY rowid DESC LIMIT 1").fetchone()
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                    raise
            else:
                require(row)
                if row[0] == check.snapshot:
                    require(check.rental._same_monitor(check.current, check.current["watch"])
                            and not check.rental._stop_reason(check.current, check.now())
                            and check.now() < check.end)
                    yield
                    return
        force = True


async def upload(proc, sizes, entries, check, report, reply):
    path = getattr(check.rental, "path", None) if isinstance(check, _Admission) else None
    journal = (closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=0))
               if path is not None else nullcontext())
    with journal as db:
        await _upload(proc, sizes, entries, check, report, reply, db)


async def _upload(proc, sizes, entries, check, report, reply, db):
    start = progress = time.monotonic()
    writing = False
    try:
        for name in sorted(sizes) + sorted(entries.keys() - sizes.keys()):
            entry = entries[name]
            left = entry.size
            with regular(entry.path).open("rb") as stream:
                for expected in entry.hashes:
                    chunk = stream.read(min(BLOCK, left))
                    require(hashlib.sha256(chunk).digest() == expected)
                    for offset in range(0, len(chunk), WRITE_SIZE):
                        part = chunk[offset:offset + WRITE_SIZE]
                        async with _write_permit(check, db):
                            # No credit from a slow drain, disk read or recovery.
                            until = time.monotonic() + len(part) / UPLOAD_BPS
                            writing = True
                            proc.stdin.write(part)
                        async with asyncio.timeout(60):
                            await proc.stdin.drain()
                        writing = False
                        report["uploaded"] += len(part)
                        await _admit(check)
                        while (delay := until - time.monotonic()) > 0:
                            await sleep(min(delay, 0.25))
                            await _admit(check)
                    left -= len(chunk)
                    if time.monotonic() - progress >= 15:
                        print(json.dumps(dict(uploaded=report["uploaded"], bytes=report["bytes"])),
                              file=sys.stderr, flush=True)
                        progress = time.monotonic()
                require(left == 0 and not stream.read(1))
        async with _write_permit(check, db, eof=True):
            writing = True
            proc.stdin.write_eof()
            report["stage"] = "receiver"
    except Exception as exc:
        report["upload_s"] = time.monotonic() - start
        # A receiver can close stdin before its terminal refusal reaches stdout.
        if writing:
            report["stdin_error"] = "timeout" if isinstance(exc, TimeoutError) else "write_failed"
        if writing and not isinstance(exc, TimeoutError):
            async with asyncio.timeout(RESPONSE_MARGIN):
                await reply
        raise
    finally:
        report.setdefault("upload_s", time.monotonic() - start)


async def _joined(fn, *args, abort=None, **kwargs):
    """A journal update must finish before the guard can stop the rental."""
    worker = asyncio.create_task(asyncio.to_thread(fn, *args, **kwargs))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        try:
            if abort is not None:
                abort()
        finally:
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not worker.cancelled():
                worker.exception()
        raise


class _Admission:
    """Only a successful check can reopen the shared writer/monitor gate."""

    def __init__(self, rental, initial, now, end):
        self.rental, self.initial = rental, initial
        self.now, self.end = now, end
        self.next_check = 0
        self.lock = asyncio.Lock()
        self.failed = False
        self.cancel_scan = Event()
        self.snapshot = self.current = None

    def verify(self):
        with self.rental._supervised() as current:
            self.rental._destination_binding(current)
            require(Rental._binding(current) == Rental._binding(self.initial)
                    and all(current[k] == self.initial[k] for k in ("quote", "deadline", "since"))
                    and self.now() < self.end and not self.rental._stop_reason(current, self.now()))
            # Rental.locked persists exactly this canonical representation.
            return json.dumps(current, sort_keys=True), current

    def preflight(self):
        # Called synchronously by the package scanner, already in its worker.
        require(not self.cancel_scan.is_set() and self.now() < self.end)
        if self.now() >= self.next_check:
            self.verify()
            self.next_check = self.now() + 2

    async def __call__(self, force=False):
        require(self.now() < self.end)
        async with self.lock:
            require(not self.failed and self.now() < self.end)
            if force or self.now() >= self.next_check:
                self.failed = True
                # Read only. Cancellation never schedules a write or an EOF in
                # the worker, even if a recovering heartbeat arrives later.
                self.snapshot, self.current = await asyncio.to_thread(self.verify)
                require(self.now() < self.end)
                self.next_check = self.now() + 2
                self.failed = False


async def diagnose(rental, initial, args, report, now):
    plan = Plan(**initial["quote"]["plan"])
    require(plan.ssh_key_id == args.ssh_key_id and plan.download_bytes >= DOWNLOAD
            and re.fullmatch(r"SHA256:[A-Za-z0-9+/]{43}", args.fingerprint))
    key = str(ssh.regular(args.key))
    binding = dict(instance_id=args.node, **{k: initial[k] for k in ("generation", "session", "deadline")})
    end = now() + SECONDS
    check = _Admission(rental, initial, now, end)

    report["stage"] = "pack"
    await check(True)
    sizes, blocks = await _joined(prepare, args, report, check.preflight, abort=check.cancel_scan.set)
    require(plan.download_bytes >= report["download_limit"])
    size = report["upload_bytes"]
    report["stage"] = "limits"
    limits = await _joined(rental.installation_limits, binding, size, SECONDS)
    require(limits["quote_sha256"] == digest(initial["quote"]) and limits["reserved_before"] == 0)
    check.end = end = min(end, limits["prepare_deadline"])
    report["stage"] = "destination"
    node = await _joined(rental.own, initial.copy())
    addr = node["ssh"]
    require(node["id"] == args.node and addr["ready"] is True and rental.compatible(initial, node))
    endpoint = addr["host"], addr["port"], addr.get("user", addr.get("username"))
    require(await _joined(rental.destination, *endpoint) == binding)
    target = dict(binding, host=endpoint[0], port=endpoint[1], user=endpoint[2],
                  fingerprint=args.fingerprint, host_key_algorithm=ssh.DEFAULT_HOST_KEY)
    await check(True)
    report["stage"] = "ssh"
    async with asyncio.timeout(end - now()):
        async with ssh.pinned_connection(target, key) as conn:
            require(await _joined(rental.destination, *endpoint, abort=conn.abort) == binding)
            try:
                await check(True)
            except BaseException:
                conn.abort()
                raise
            await _joined(rental.installation_limits, binding, size, SECONDS, reserve=limits, abort=conn.abort)
            report["upload_reserved"] = size
            seconds = int(end - now()) - RESPONSE_MARGIN
            require(seconds > report["upload_min_s"])
            cmd = command(args, sizes, blocks, seconds)
            actual = report["bytes"] + len(cmd.encode())
            require(actual <= size)
            report.update(upload_bytes=actual, receiver_timeout_s=seconds)
            # Keep checking the watch even during backpressure and silent installation.
            async with asyncio.TaskGroup() as group:
                task = group.create_task(exchange(conn, cmd, args.pack, sizes, blocks, check, report))
                try:
                    while not task.done():
                        await asyncio.wait([task], timeout=2)
                        await check(True)
                    task.result()
                except BaseException:
                    conn.abort()
                    raise
    await check(True)


def watch_diagnostics(rental, binding, report):
    """Only copy known journal facts for this claim, never exception text."""
    with rental.locked() as state:
        if Rental._binding(state) != binding:
            return
        for key in ("monitor_failure", "watch_recovery"):
            record = state.get(key)
            if not isinstance(record, dict):
                continue
            if key == "watch_recovery" and record.get("binding") != list(binding):
                continue
            safe = {}
            if record.get("phase") in ("reconcile", "permissions", "watch_exit"):
                safe["phase"] = record["phase"]
            if record.get("code") in ("timeout", "connection_reset", "tls_eof", "tls_error", "verification",
                                      "rate_limited", "http_error", "provider_error", "watch_exit"):
                safe["code"] = record["code"]
            if key == "watch_recovery":
                if record.get("outcome") in ("retry", "exhausted", "recovered", "failed", "window", "clock",
                                             "deadline", "budget", "inactive", "configuration", "billing_unknown"):
                    safe["outcome"] = record["outcome"]
                if type(record.get("failures")) is int and 1 <= record["failures"] <= len(RECOVERY_DELAYS) + 1:
                    safe["failures"] = record["failures"]
            if safe:
                report[key] = safe


def run(rental, args):
    report = dict(success=False, stopped=False, billing_verified=False, stage="identity")
    wall, start = time.time(), time.monotonic()

    def now():
        return max(time.time(), wall + (time.monotonic() - start))

    with rental.locked() as initial:
        binding = Rental._binding(initial)
        require(all(binding) and initial["id"] == args.node and args.node != args.offer
                and initial["quote"]["plan"]["offer_id"] == args.offer
                and initial["session"] == args.session and re.fullmatch("[0-9a-f]{32}", args.session))
    with ExitStack() as locks:
        claimed = False
        cutoff = initial["deadline"] - STOP_MARGIN
        report["stage"] = "guard"
        try:
            with rental.guard(expected=binding, series_locks=locks) as node:
                claimed = True
                try:
                    require(node == args.node)
                    runner = locks.enter_context(asyncio.Runner())
                    runner.run(diagnose(rental, initial, args, report, now))
                    report["stage"] = "stop"
                finally:
                    cutoff = min(cutoff, now() + initial["quote"]["plan"]["stop_s"])
            report["stage"] = "billing"
        except BaseException:
            report["failed_at"] = report["stage"]
        finally:
            try:
                if not claimed:
                    with rental.locked() as current:
                        require(current.get("claimed") != args.session)
                snapshot = dict(initial, deadline=min(cutoff, time.time() + (cutoff - now())))
                report.update(stopped(rental, snapshot))
                require(now() < cutoff and report["stopped"] and report["billing_verified"]
                        and report["cost_kop"] - initial["initial_cost"] <= initial["quote"]["plan"]["budget_kop"])
                if "failed_at" not in report:
                    report.update(success=True, stage="complete")
            except BaseException:
                report["stop_or_billing_error"] = True
            try:
                watch_diagnostics(rental, binding, report)
            except Exception:
                report["watch_diagnostics_unavailable"] = True
    return report


def main(argv=None):
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--models", type=Path)
    for name in ("manifest-sha256", "install-sha256"):
        parser.add_argument("--" + name, required=True, type=str.lower)
    live = ("offer", "node", "session", "ssh-key-id", "fingerprint", "key")
    for name in live:
        parser.add_argument("--" + name, type=Path if name == "key" else str)
    args = parser.parse_args(argv)
    if (args.release is None) != (args.models is None):
        parser.error("--release and --models must be supplied together")
    if not args.check_only and not all(getattr(args, name.replace("-", "_")) for name in live):
        parser.error("live claim requires " + " ".join("--" + name for name in live))
    report = dict(success=False, stage="pack" if args.check_only else "unconfirmed")
    try:
        if args.check_only:
            prepare(args, report, lambda: None)
            report.update(success=True, stage="checked")
        else:
            report = run(Rental(GPU()), args)
    except BaseException:
        pass
    print(json.dumps(report, sort_keys=True))
    return int(not report["success"])


if __name__ == "__main__":
    raise SystemExit(main())

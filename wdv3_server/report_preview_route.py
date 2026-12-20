"""Opt-in search factory for a future release. No default bootstrap registration.

The trusted operator supplies the selection, independent secrets and a live
revocation event locally. Only the reduced packet survives staging cleanup.
It is deliberately lost on restart, disconnect or an unsuccessful first send.

The deadline is cooperative around synchronous staging I/O: it cannot
interrupt a stalled filesystem syscall. Journal owns each open handle until
close, so cleanup cannot race a reader. Mandatory Stop runs on an independent
watchdog and must not wait for Journal or this optional export.
"""
import asyncio
import ctypes
import hmac
from io import BytesIO
import multiprocessing
from multiprocessing.connection import wait
from queue import Empty, SimpleQueue
import threading
from time import monotonic

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from . import report_preview as wire
from .app import create_app
from .contract import authorize, digest, is_hex, require
from .inference import Inference, inference_adapter
from .inference_export import BLOCK, Export
from .journal import encode_result
from .manifest import Memory, estimate
from .uploads import Uploads


def _produce(pipe, output, source, plan, entries, grant, selection, key, memory):
    """The spawned decoder receives neither staging paths nor file handles."""
    try:
        sizes = {entry.ref: entry.size for entry in entries}

        def opened(ref):
            pipe.send_bytes(ref.encode("ascii"))
            require(pipe.recv_bytes(1) == b"+")
            return BytesIO(memoryview(source).cast("B")[:sizes[ref]])

        packet = wire.produce(selection, plan=plan, grant=grant, entries=entries,
                              key=key, open_original=opened, available=lambda: memory)
        require(32 < len(packet) <= wire.MAX_PACKAGE)
        memoryview(output).cast("B")[:len(packet)] = packet
        pipe.send_bytes(len(packet).to_bytes(4, "big"))
    except Exception:
        # No paths, image diagnostics or authorization data on stderr.
        return
    finally:
        pipe.close()


def _prepare(store, plan, entries, grant, selection, key, check, deadline, requests):
    # Fixed shared storage; never unpickle data from the image worker.
    check()
    store.check_directory()
    ctx = multiprocessing.get_context("spawn")
    capacity = max(store.entries[f.ref].size for f in selection.frames)
    reserve = 4 * wire.MAX_PACKAGE + (64 << 20) + 2 * capacity
    store.available().admit(Memory(reserve, 0))
    output = ctx.RawArray("B", wire.MAX_PACKAGE)
    source = ctx.RawArray("B", capacity)
    parent, child = ctx.Pipe()
    with parent, child:
        check()
        worker = ctx.Process(target=_produce, daemon=True, args=(
            child, output, source, plan, entries, grant, selection, key, store.available()))
        check()
        worker.start()
        try:
            child.close()
            for frame in selection.frames:
                while True:
                    check()
                    ready = wait([parent, worker.sentinel], timeout=min(.02, max(0, deadline - monotonic())))
                    if ready:
                        require(parent in ready and parent.recv_bytes(32) == frame.ref.encode("ascii"))
                        break
                entry = store.entries[frame.ref]
                store.available().admit(estimate(entry, progressive=True, workspace=Memory(reserve, 0)))
                loaded = threading.Event()
                requests.put((entry, source, loaded))
                while not loaded.wait(.02):
                    check()
                check()
                parent.send_bytes(b"+")
            while worker.is_alive():
                check()
                worker.join(min(.02, max(0, deadline - monotonic())))
            require(worker.exitcode == 0 and parent.poll())
            size = int.from_bytes(parent.recv_bytes(4), "big")
            require(32 < size <= wire.MAX_PACKAGE and monotonic() < deadline)
            packet = bytes(memoryview(output).cast("B")[:size])
            signer = wire.authenticator(key)
            signer.update(memoryview(packet)[:-32])
            require(hmac.compare_digest(signer.digest(), packet[-32:]))
            return packet
        finally:
            if worker.is_alive():
                worker.kill()
            worker.join(.1)
            require(worker.exitcode is not None)
            worker.close()


def _bounded(store, plan, entries, grant, selection, key, bound, job, stop, timeout):
    # Only Journal's own worker may open staging. Even if spawn, a memory
    # probe or child termination stalls, cleanup never races an open file.
    deadline = monotonic() + timeout
    cutoff = deadline - min(.15, timeout / 4)
    requests = SimpleQueue()
    abort = threading.Event()
    packet = None

    def check():
        require(not abort.is_set() and not stop.is_set() and monotonic() < cutoff)
        bound("running", job)
        require(not abort.is_set() and not stop.is_set() and monotonic() < cutoff)

    def supervise():
        nonlocal packet
        try:
            packet = _prepare(store, plan, entries, grant, selection, key, check, cutoff, requests)
        except Exception:
            pass
        finally:
            requests.put(None)

    threading.Thread(target=supervise, daemon=True, name="preview-supervisor").start()
    source = None
    try:
        while not stop.is_set() and monotonic() < cutoff:
            try:
                request = requests.get(timeout=min(.02, max(0, cutoff - monotonic())))
            except Empty:
                continue
            check()
            if request is None:
                return packet
            entry, source, loaded = request
            view = memoryview(source).cast("B")
            with store.open(entry.ref) as stream:
                for offset in range(0, entry.size, BLOCK):
                    require(not stop.is_set() and monotonic() < cutoff)
                    block = view[offset:min(offset + BLOCK, entry.size)]
                    require(stream.readinto(block) == len(block))
                require(not stream.read(1))
            # wire.produce verifies the complete copy against the commitment.
            check()
            loaded.set()
    finally:
        abort.set()
        if source is not None:
            ctypes.memset(ctypes.addressof(source), 0, len(source))


class _Download(StreamingResponse):
    async def __call__(self, scope, receive, send):
        # Include ASGI backpressure, not just time between generator yields.
        async with asyncio.timeout(15):
            await super().__call__(scope, receive, send)


def create_search_app(*, spec, path, token, journal_id, grants, available, environment_probe,
                      selection, key, preview_token, revoked, timeout=10, **options):
    """Like inference.create_search_app, with one preapproved operator export.

    revoked is a threading.Event owned by bootstrap; set it permanently to
    revoke the approval. timeout is the preparation budget in seconds, subject
    to the synchronous I/O limitation described in the module docstring.
    """
    require(type(spec) is Inference and spec.plan.role == spec.plan.partition == "search"
            and callable(environment_probe) and "hooks" not in options)
    require(type(selection) in (wire.Selection, wire.BeforeReplay) and isinstance(revoked, threading.Event)
            and not revoked.is_set() and type(timeout) in (float, int) and 0 < timeout <= 30)
    require(is_hex(preview_token, 64) and preview_token != token.lower())
    wire.authenticator(key)
    for secret in (token, preview_token):
        require(key != secret.encode() and key.hex() != secret.lower())
    plan, entries = spec.plan, spec.entries
    plans = authorize((plan,), grants)
    pin = plan.sha256
    identity = journal_id, digest(grants)
    require(selection.plan_sha256 == pin and selection.sealed_manifest_sha256 == plan.split_sha256)
    selection.header()
    staged = {e.ref: e for e in entries if e.cdn_md5 is None}
    for frame in selection.frames:
        entry = staged.get(frame.ref)
        require(entry is not None and frame.image_sha256 == entry.image_sha256
                and sorted((frame.width, frame.height)) == sorted((entry.width, entry.height)))

    export = Export(spec, options["directory"], journal_id, options.pop("event", None))
    store = Uploads(path.parent / f"{pin}.inputs", spec, available)
    execute, accept = inference_adapter(spec, available=available, upload=store.open, **options)
    pending = None
    claim = threading.Lock()

    def live():
        return (not revoked.is_set() and not queue.stop.is_set() and not queue.broken
                and queue.identity == identity and queue.plans == plans and digest(grants) == identity[1]
                and queue.staging is store and store.closed and store.plan == pin and store.entries == staged)

    def bound(state, job=None, result=None):
        with queue.transaction() as db:
            require(live())
            row = db.execute("SELECT id,state,completed,total,result FROM jobs WHERE plan=?", (pin,)).fetchone()
            require(row and row["state"] == state and row["completed"] == row["total"] == len(entries)
                    and is_hex(row["id"]) and (job is None or row["id"] == job) and row["result"] == result)
            return row["id"]

    def accepted(current, raw):
        nonlocal pending
        link = accept(current, raw)
        try:
            require(current == plan and link["archive"] == pin)
            job = bound("running")
            packet = _bounded(store, plan, entries, grants, selection, key, bound, job, queue.stop, timeout)
            if packet is None:
                return link
            bound("running", job)
            with claim:
                pending = job, encode_result(job, pin, link), packet
        except Exception:
            # The normal archive was already accepted. Never retry preparation.
            pass
        return link

    app = create_app(path=path, token=token, journal_id=journal_id, plans=(plan,), grants=grants,
                     executor=execute, acceptance=accepted, staging=store, environment_probe=environment_probe)
    queue = app.state.journal
    store.install(app)
    export.install(app)

    @app.get("/v1/jobs/{job}/report-preview")
    async def preview(job: str, request: Request):
        nonlocal pending
        values = request.headers.getlist("x-wdv3-preview")
        if len(values) != 1 or not hmac.compare_digest(values[0].encode(), preview_token.encode()):
            raise HTTPException(403)
        if (request.headers.getlist("content-length") not in ([], ["0"])
                or any(name in request.headers for name in ("transfer-encoding", "content-encoding", "range"))):
            raise HTTPException(400)
        try:
            async with asyncio.timeout(2):
                async for part in request.stream():
                    require(not part)
        except Exception:
            raise HTTPException(400) from None
        try:
            with claim:
                require(pending is not None and pending[0] == job)
                bound("completed", job, pending[1])
                packet = pending[2]
                pending = None
        except Exception:
            raise HTTPException(409) from None

        async def blocks():
            for offset in range(0, len(packet), BLOCK):
                if not live():
                    return
                yield packet[offset:offset + BLOCK]

        return _Download(blocks(), media_type="application/octet-stream",
                         headers={"Cache-Control": "no-store", "Content-Length": str(len(packet))})

    return app

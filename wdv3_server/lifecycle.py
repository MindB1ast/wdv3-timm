"""Single-process provisioned slots. Control is a private Unix socket, never HTTP."""
import asyncio
import hashlib
import hmac
import io
import json
import os
import secrets
import shutil
import socket
import stat
import struct
import threading
import time
from pathlib import Path

from .contract import Plan, digest, is_hex, require

LIMIT = 8192
SOCKET = "/control/resident.sock"
SERIES_CONFIG = "/run/secrets/series.json"
SERIES_UID = SERIES_GID = 10001
SERIES_MODE = 0o400


def signed(key, payload):
    require(type(key) is bytes and len(key) == 32)
    mac = hmac.digest(key, digest(payload).encode(), "sha256").hex()
    line = json.dumps([payload, mac], separators=(",", ":"), allow_nan=False).encode() + b"\n"
    require(len(line) <= LIMIT)
    return line


def verified(key, line):
    require(len(line) <= LIMIT)
    payload, _ = json.loads(line)
    require(hmac.compare_digest(signed(key, payload), line))
    return payload


def resources_pin(environment, code, versions, memory):
    """Same calculation from an independently checked probe and the approved source tree."""
    lifecycle = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return digest(dict(environment=environment, code=code, versions=versions,
                       lifecycle=lifecycle, memory=memory, role="prepare"))


def memory_limit():
    # Only private, finite cgroup v2 is supported for this deployment.
    require(Path("/proc/self/cgroup").read_text("ascii").strip() == "0::/")
    value = int(Path("/sys/fs/cgroup/memory.max").read_text("ascii"))
    require(value > 0)
    return value


def live_resources(volume, slot):
    from .runtime import available, observe_environment, runtime_challenge

    env = observe_environment(slot["ssh_user"], slot["host_pin"], volume)
    probe = runtime_challenge("0"*32, env, "0"*64)
    memory = memory_limit()
    pin = resources_pin(env.commitment, probe.code_sha256, probe.versions_sha256, memory)
    return dict(resources_sha256=pin, node=env.node, environment=env.commitment,
                memory=memory, free_ram=available().ram,
                free_disk=shutil.disk_usage(volume).free)


class Prepare:
    role = "prepare"
    ready = "prepare-codecs"

    def __init__(self, volume, slots):
        self.volume, self.slots = volume, slots

    def plans_for_series(self):
        seen = set()
        for i, slot in enumerate(self.slots):
            row, = slot["plans"]
            plan = Plan(**dict(row, inputs=tuple(row["inputs"]), ends=tuple(row["ends"])))
            require(plan.role == self.role and not slot["cdn_pins"])
            require(len(plan.inputs) <= 128 and (i+1 == len(self.slots) or len(plan.inputs) == 128))
            require(seen.isdisjoint(plan.inputs))
            seen.update(plan.inputs)
            yield plan

    def facts(self):
        facts = live_resources(self.volume, self.slots[0])
        for slot in self.slots:
            challenge = slot["challenge"]
            require(challenge["environment_sha256"] == facts["environment"])
            require(resources_pin(facts["environment"], challenge["code_sha256"],
                                  challenge["versions_sha256"], facts["memory"]) == facts["resources_sha256"])
        return facts

    def warm(self):
        from PIL import Image
        from .manifest import Original
        from .prepare import identity
        from .runtime import available

        with io.BytesIO() as data, Image.new("RGBA", (1, 1)) as image:
            image.save(data, format="PNG")
            raw = data.getvalue()
            entry = Original("0"*32, hashlib.sha256(raw).hexdigest(), len(raw), "png", 1, 1)
            data.seek(0)
            result = identity(data, entry, available)
            require(result["pixel_sha256"] == hashlib.sha256(
                b"optimizer-rgba-v1\0" + struct.pack(">III", 1, 1, 0)).hexdigest())
        return "prepare-codecs"

    def app(self, index, plan):
        from .__main__ import _prepare
        from .runtime import observe_environment, runtime_challenge

        slot = self.slots[index]
        env = observe_environment(slot["ssh_user"], slot["host_pin"], self.volume)
        runtime = runtime_challenge(slot["challenge"]["nonce"], env, slot["isolation_sha256"])
        return _prepare(slot, self.volume / plan.sha256 / "jobs.sqlite", (plan,), runtime, False)


def slot_id(plan, journal):
    require(is_hex(journal))
    return digest([plan.sha256, journal])


class Resident:
    def __init__(self, backend, binding, deadline):
        require(type(deadline) is int and time.time() < deadline < binding["deadline"])
        self.cuda = type(backend) is not Prepare
        if self.cuda:
            from .lifecycle_cuda import CudaInference

            require(type(backend) is CudaInference and digest(binding) == digest(backend.binding)
                    and deadline == backend.limits["untils"][-1])
            self.plans = list(backend.plans)
        else:
            self.plans = list(backend.plans_for_series())
        self.backend, self.binding, self.deadline = backend, binding.copy(), deadline
        self.stop_at = time.monotonic() + deadline - time.time()
        self.runtime = secrets.token_hex(16)
        self.ids = [slot_id(p, s["journal_id"]) for p, s in zip(self.plans, backend.slots, strict=True)]
        require(self.ids and len(set(self.ids)) == len(self.ids))
        require(len({p.session_id for p in self.plans}) == len(self.ids))
        require(len({s["journal_id"] for s in backend.slots}) == len(self.ids))
        keys = ("token",) if self.cuda else ("mac_key", "token")
        require(len({s[k] for s in backend.slots for k in keys}) == len(keys)*len(self.ids))
        self.active = self.context = None
        self.index = self.requests = self.sequence = 0
        self.lock = asyncio.Lock()
        self.until = self.monotonic_end = 0
        self.failed = False
        self.closed = False
        self.uncertain = False
        self.transition_end = float("inf")
        self.transition_expires = float("inf")
        self.nonces = set()

    def alive(self):
        return time.time() < self.deadline and time.monotonic() < self.stop_at

    def in_time(self):
        return (self.alive() and time.monotonic() < self.transition_end
                and time.time() < self.transition_expires)

    async def close_slot(self):
        if self.cuda and self.uncertain:
            self.backend.revoke_preview()
        require(not self.uncertain)
        app, self.active = self.active, None
        if self.context:
            try:
                # Journal.serve has a synchronous, unconditional worker.join()
                # after stop.set(). The event alone would not prove termination.
                await self.context.__aexit__(None, None, None)
                if self.cuda:
                    require(self.in_time() and app.state.journal.stop.is_set())
                    self.backend.require_idle()
                self.context = None
            except BaseException:
                self.uncertain = self.failed = True
                if self.cuda:
                    self.backend.revoke_preview()
                raise

    async def close_series(self):
        # Revocation needs no evidence of worker termination. Do it even
        # when uncertain cleanup is forbidden or the slot join stalls.
        if self.cuda:
            self.backend.revoke_preview()
        if self.closed or self.uncertain:
            return
        try:
            await self.close_slot()
            if self.cuda:
                require(self.in_time())
                self.backend.close()
                require(self.in_time())
            self.closed = True
        except BaseException:
            self.uncertain = self.failed = True
            raise

    async def close(self):
        async with self.lock:
            if self.cuda and self.active:
                # Shutdown outside the control channel must not extend an
                # active slot by clearing self.active before a blocked join.
                self.transition_end = min(self.transition_end, self.monotonic_end)
                self.transition_expires = min(self.transition_expires, self.until)
            await self.close_series()

    async def exchange(self, key, line, writer=None):
        if self.cuda:
            require(hmac.compare_digest(hashlib.sha256(key).hexdigest(), self.backend.key_hash))
        request = verified(key, line)
        # The lock is held across the transition *and* the ACK drain,
        # bounded by the *original* transition deadline (monotonic and
        # wall-clock, captured before _control_locked clears them --
        # not the outer 60s connection timeout and not any new slot's
        # later until): until drain completes in time, HTTP sees the
        # lock held (503) and a second control command cannot start.
        # A local signed-formation or send failure/timeout, or a drain
        # that only completes after that deadline, closes the CUDA
        # session as uncertain (failed blocks every further
        # command/HTTP) and the effect is never repeated; a successful
        # in-time drain is the commit point -- whether the remote end
        # then reads the ACK is indistinguishable here and blocks the
        # operator, not this process.  Without a writer (direct calls)
        # the previous return-the-signed-bytes behaviour is preserved.
        async with self.lock:
            payload = await self._control_locked(request)
            bound_mono, bound_wall = self.transition_end, self.transition_expires
            try:
                ack = signed(key, payload)
                if writer is not None:
                    # Re-check both bounds *after* signed() and before
                    # the synchronous write: forming the ACK may itself
                    # have consumed the remaining transition window, and
                    # an already-expired ACK must never reach the wire.
                    if time.monotonic() >= bound_mono or time.time() >= bound_wall:
                        raise TimeoutError("ack already expired before write")

                    async def send():
                        writer.write(ack)
                        await writer.drain()

                    if bound_mono != float("inf"):
                        async with asyncio.timeout_at(bound_mono):
                            await send()
                    else:
                        await send()
                    if time.monotonic() >= bound_mono or time.time() >= bound_wall:
                        raise TimeoutError("ack drain completed after "
                                           "the transition deadline")
            except BaseException:
                self.failed = True
                if self.cuda:
                    self.backend.revoke_preview()
                    try:
                        await asyncio.shield(self.close_series())
                    except BaseException:
                        pass
                    finally:
                        self.uncertain = True
                raise
            self.transition_end = float("inf")
            self.transition_expires = float("inf")
            return ack

    async def control(self, request):
        async with self.lock:
            result = await self._control_locked(request)
            self.transition_end = float("inf")
            self.transition_expires = float("inf")
            return result

    async def _control_locked(self, request):
            require(self.alive() and not self.failed and not self.closed and not self.requests)
            seq = self.sequence
            closing = self.cuda and request["action"] == "close"
            require(request["sequence"] == seq and is_hex(request["nonce"]))
            require(request["binding"] == digest(self.binding) and request["slots"] == digest(self.ids))
            require(request["role"] == self.backend.role and request["deadline"] == self.deadline)
            require(request["runtime"] == (self.runtime if seq else None))
            if closing:
                # Terminal release is also allowed on an aborted series. Never
                # interpret a close ACK as evidence of completion or import.
                require(seq > 0 and request["slot"] is None)
            else:
                require(seq < len(self.ids)+2)
                require(request["action"] == ("deliver" if seq == 0 else "warm" if seq == 1 else "activate"))
                require(request["slot"] == (self.ids[self.index] if seq >= 2 else None))
            if self.cuda:
                self.backend.check_request(request, self.ids, self.index)
                require(request["nonce"] not in self.nonces)
                if self.active:
                    require(time.time() < self.until and time.monotonic() < self.monotonic_end)
            left = min(self.deadline, request["expires"]) - time.time()
            require(0 < left <= 60)
            end = time.monotonic() + left
            self.failed = True  # an interrupted transition cannot be repeated
            if self.cuda:
                self.nonces.add(request["nonce"])
            # Finite transition bounds for *every* backend (prepare
            # included), held across signed+drain by exchange(); only
            # the failure/uncertain semantics above differ by backend.
            self.transition_end = min(end, self.monotonic_end) if self.active else end
            self.transition_expires = min(request["expires"], self.until) if self.active else request["expires"]
            try:
                async with asyncio.timeout(min(left, self.transition_end - time.monotonic())):
                    mode, facts = await self._transition(request, closing)
                require(self.in_time() and time.monotonic() < end and time.time() < request["expires"])
            except BaseException:
                if self.cuda:
                    self.backend.revoke_preview()
                    try:
                        if self.in_time():
                            await self.close_series()
                    finally:
                        self.uncertain = True
                raise
            self.sequence += 1
            self.failed = False
            # NOTE: transition_end/transition_expires are deliberately
            # *not* cleared here.  exchange() holds the original
            # transition deadline across signed+drain and clears it only
            # after the ACK is confirmed sent in time; control() clears
            # it on return for direct (no-writer) callers.
            return dict(request=digest(request), runtime=self.runtime, mode=mode, role=self.backend.role,
                        deadline=self.deadline, until=self.until, **facts)

    async def _transition(self, request, closing):
        if closing:
            await self.close_series()
            require(self.closed and not self.uncertain)
            self.until = 0
            return "closed", {}
        facts = self.backend.facts()
        require(facts["resources_sha256"] == request["resources"] and facts["node"] == request["node"])
        require(facts["memory"] == request["memory"] and facts["environment"] == request["environment"])
        require(facts["free_ram"] >= request["ram"] and facts["free_disk"] >= request["disk"])
        mode = None
        if self.sequence == 1:
            mode = self.backend.warm()
            require(mode == self.backend.ready)
        elif self.sequence >= 2:
            if self.active:
                with self.active.state.journal.transaction() as db:
                    rows = db.execute("SELECT state FROM jobs").fetchall()
                    require(len(rows) == 1 and rows[0][0] == "completed")
                await self.close_slot()
            require(type(request["until"]) is int and time.time() < request["until"] <= self.deadline)
            plan = self.plans[self.index]
            app = self.backend.app(self.index, plan)
            require(self.in_time())
            queue = app.state.journal
            require(list(queue.plans) == [plan.sha256] and slot_id(plan, queue.identity[0]) == request["slot"])
            queue.fresh_only = True
            context = app.router.lifespan_context(app)
            try:
                await context.__aenter__()
            except BaseException:
                self.uncertain = self.cuda  # startup may have started a worker
                raise
            self.until = request["until"]
            self.monotonic_end = time.monotonic() + self.until - time.time()
            self.context, self.active = context, app
            require(self.until > time.time())
            self.index += 1
        return mode, facts

    async def http(self, scope, receive, send):
        from starlette.responses import Response

        left = min(self.until - time.time(), self.monotonic_end - time.monotonic())
        if not self.alive() or self.failed or self.closed or self.lock.locked() or self.active is None or left <= 0:
            return await Response(status_code=503)(scope, receive, send)
        self.requests += 1
        try:
            async with asyncio.timeout(left):
                await self.active(scope, receive, send)
        finally:
            self.requests -= 1

    def watchdog(self):
        # A blocking codec, SQLite or lifespan shutdown cannot extend a paid slot.
        while self.in_time() and (not self.active or
                (time.time() < self.until and time.monotonic() < self.monotonic_end)):
            time.sleep(.1)
        try:
            if self.cuda and not self.closed:
                self.uncertain = self.failed = True
                self.backend.revoke_preview()
        finally:
            os._exit(124)


def _unique_pairs(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs))
    return data


def _read_series_config(path=SERIES_CONFIG, *, expected_uid=SERIES_UID,
                        expected_gid=SERIES_GID, expected_mode=SERIES_MODE,
                        object_pairs_hook=None):
    """Read the series config through one verified descriptor.

    Opened ``O_NOFOLLOW`` (with an lstat pre-check on platforms lacking
    it); ``fstat`` on that same fd must show a regular file with the
    exact expected uid/gid/mode *before* any byte is read, and the JSON
    is parsed from that fd only -- never by re-looking-up the path.
    Both deployment contracts provision the file identically
    (``10001:10001``, mode ``0400``: the prepare host relay in
    ``audit.pod_deploy_host`` and the CUDA relay), matching the process
    uid/gid ``serve()`` already requires.  Every failure is a refusal
    (``ValueError``); unchecked JSON never reaches config use, so file
    contents cannot weaken this check.
    """
    try:
        info = os.lstat(path)
    except OSError as error:
        raise ValueError(f"cannot stat series config: {error}") from error
    require(not stat.S_ISLNK(info.st_mode))
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise ValueError(f"cannot open series config: {error}") from error
    try:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_uid == expected_uid
                and info.st_gid == expected_gid
                and stat.S_IMODE(info.st_mode) == expected_mode)
        with os.fdopen(fd, "rb") as stream:
            fd = None
            raw = stream.read()
    finally:
        if fd is not None:
            os.close(fd)
    return json.loads(raw, object_pairs_hook=object_pairs_hook or _unique_pairs)


async def serve():
    import uvicorn
    from .app import unique_fields

    require(os.getpid() == 1 and os.geteuid() == os.getegid() == 10001 and not Path("/var/run/docker.sock").exists())
    config = _read_series_config(object_pairs_hook=unique_fields)
    key = bytes.fromhex(config["control_key"])
    require(len(key) == 32 and all(key.hex() not in (s["token"], s.get("mac_key")) for s in config["slots"]))
    if config["role"] == "prepare":
        require("preview" not in config and "preview_sha256" not in config)
        backend = Prepare(Path("/state"), config["slots"])
    else:
        from .lifecycle_cuda import CudaInference

        if "preview" in config:
            from .cuda_preview import PreviewBinding

            record = config.pop("preview")
            require(config["role"] == "search" and config.pop("preview_sha256", None) == digest(record))
            backend = CudaInference(config, preview=PreviewBinding.from_record(record))
        else:
            backend = CudaInference(config)
    resident = Resident(backend, config["binding"], config["deadline"])
    threading.Thread(target=resident.watchdog, daemon=True).start()

    async def command(reader, writer):
        try:
            async with asyncio.timeout(60):
                peer = writer.get_extra_info("socket").getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
                require(struct.unpack("3i", peer)[1] == 0)
                # Drain happens inside exchange, under the resident lock.
                await resident.exchange(key, await reader.readline(), writer)
        except Exception:
            pass  # no private paths, request text or tracebacks on the control channel
        finally:
            writer.close()

    os.umask(0o077)
    require(not Path(SOCKET).exists())
    server = uvicorn.Server(uvicorn.Config(resident.http, host="127.0.0.1", port=8189, lifespan="off",
                                          interface="asgi3", ws="none", access_log=False, proxy_headers=False))
    async with await asyncio.start_unix_server(command, SOCKET, limit=LIMIT):
        try:
            async with asyncio.timeout(max(0, resident.deadline - time.time())):
                await server.serve()
        finally:
            await resident.close()
            Path(SOCKET).unlink(missing_ok=True)


if __name__ == "__main__":
    asyncio.run(serve())

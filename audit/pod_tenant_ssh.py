"""One-shot operator control of an already provisioned tenant_series installation.

Pin the canonical bootstrap (including per-slot secrets) independently. Use
launch -> warm -> activate(plan, journal_id) in order -> close, all with Unix
deadlines on one asyncio loop (Windows: Proactor). Finish HTTP/export before
switching slots. On abandonment call abort; never replay an uncertain series.
Only close confirms process exit. Neither exit nor a PID proves provider Stop.
"""
import asyncio
from concurrent.futures import Future
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import asdict, dataclass, field
import json
import re
import time

from manager.optimizer_contract import validate_profile
from manager.pod_client import canonical
from manager.pod_transport import CONTROL_BYTES, SSHTransport, remaining, unique
from wdv3_server.contract import PROTOCOL, Plan, authorize, digest, is_hex, require
from wdv3_server.inference import Inference
from wdv3_server.manifest import Memory, Original


def _command(root):
    require(type(root) is str and len(root) <= 1024
            and re.fullmatch(r"(/[A-Za-z0-9_][A-Za-z0-9_.-]*)+", root))
    app = root + "/standalone/app"
    python = root + "/wdv3-venv/bin/python"
    cfg = root + "/wdv3-venv/pyvenv.cfg"
    module = app + "/wdv3_server/tenant_series.py"
    paths = (app, module, python, cfg, root + "/sessions", root + "/models/wd", root + "/models/yolo")
    return (
        'set -eu; umask 077; test "$(/usr/bin/id -u)" -ne 0; '
        f'for p in {" ".join(paths)}; do test "$(/usr/bin/realpath -e -- "$p")" = "$p"; done; '
        f"test -f {module}; test -f {python}; test -x {python}; test -f {cfg}; "
        f"cd {app}; exec /usr/bin/env -i HOME={root} PATH=/usr/bin:/bin "
        f"{python} -E -s -B -m wdv3_server.tenant_series"
    )


def _validate(config, root):
    require(config.keys() == {"directory", "wd_models", "yolo_models", "device", "workspace",
                              "profile", "max_entries", "max_bytes", "deadline", "slots"})
    require(re.fullmatch(re.escape(root) + r"/sessions/[a-f0-9]{32}", config["directory"])
            and config["wd_models"] == root + "/models/wd"
            and config["yolo_models"] == root + "/models/yolo" and config["device"] == "cuda")
    workspace = Memory(**config["workspace"])
    require(workspace.ram and workspace.vram and all(type(config[k]) is int and config[k] > 0
            for k in ("deadline", "max_entries", "max_bytes")))
    profile = validate_profile(config["profile"])
    require(canonical(profile) == canonical(config["profile"])
            and is_hex(profile["tagger"]["weights_sha256"], 64))
    for detector in profile["detectors"]:
        if detector["enabled"]:
            require(detector["kind"] == "yolo" and is_hex(detector["model_sha256"], 64))
    slots = config["slots"]
    now = time.time()
    require(type(slots) is list and 1 <= len(slots) <= 256 and config["deadline"] <= now + 86400)
    plans = []
    journals, tokens, images, refs = set(), set(), set(), set()
    until = 0
    for slot in slots:
        require(slot.keys() == {"plan", "entries", "grants", "journal_id", "token", "until"})
        journal, token = slot["journal_id"], slot["token"]
        require(is_hex(journal) and journal not in journals and is_hex(token, 64) and token not in tokens)
        journals.add(journal)
        tokens.add(token)
        require(type(slot["until"]) is int and now < slot["until"] and until <= slot["until"])
        until = slot["until"]
        row = slot["plan"]
        plan = Plan(**dict(row, inputs=tuple(row["inputs"]), ends=tuple(row["ends"])))
        require(plan.role == "tag" and canonical(asdict(plan)) == canonical(row)
                and plan.vocabulary_sha256 == profile["tagger"]["labels_sha256"]
                and (not plans or plan.versions_sha256 == plans[0].versions_sha256))
        authorize((plan,), slot["grants"])
        entries = tuple(Original(**e) for e in slot["entries"])
        Inference(plan, entries, (profile,))
        for entry in entries:
            require(entry.cdn_md5 is None and entry.image_sha256 not in images and entry.ref not in refs)
            images.add(entry.image_sha256)
            refs.add(entry.ref)
        plans.append(plan)
    require(until == config["deadline"])
    return plans


class _CheckedReply:
    def __init__(self, reply, verify):
        self._reply = reply
        self._verify = verify

    def __getattr__(self, name):
        return getattr(self._reply, name)

    def read(self, size=None):
        self._verify()
        data = self._reply.read(size)
        self._verify()
        return data


@dataclass(frozen=True, repr=False)
class _Channel(SSHTransport):
    owner: "TenantSSHServer"
    loop: asyncio.AbstractEventLoop = field(default_factory=asyncio.get_running_loop, compare=False)

    def on_loop(self, fn):
        """One synchronous acknowledgement from the control loop, never an unbounded join."""
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if current is self.loop:
            return fn()
        result = Future()

        def dispatch():
            if result.set_running_or_notify_cancel():
                try:
                    result.set_result(fn())
                except Exception as exc:
                    result.set_exception(exc)

        self.loop.call_soon_threadsafe(dispatch)
        try:
            return result.result(timeout=1)
        finally:
            result.cancel()

    def command(self):
        self._before_write()
        return super().command()

    def _before_write(self):
        def verify():
            self.owner._verify()
            require(self is self.owner._channel and (self.owner._state == "busy" or self is self.owner.transport))

        self.on_loop(verify)

    def response(self, method, path, headers, blocks, size, seconds):
        return self.checked_response(self, method, path, headers, blocks, size, seconds)

    @contextmanager
    def checked_response(self, wire, method, path, headers, blocks, size, seconds, check=None):
        # Keep the actual wire's post-Popen permission hook, including when
        # Manager wraps this slot in a metered transport.
        end = time.monotonic() + remaining(seconds)

        def verify():
            require(self is self.owner.transport)
            if check is None:
                self._before_write()
            else:
                check(self._before_write)
            return remaining(min(end - time.monotonic(), self.owner._until - self.owner._now()))

        def guarded():
            for block in blocks:
                verify()
                yield block
            verify()  # before SSHTransport flushes the last buffered block

        with SSHTransport.response(wire, method, path, headers, guarded(), size, verify()) as reply:
            verify()
            if path == "/v1/health":
                require(reply.status == 200)
            yield _CheckedReply(reply, verify)
        verify()

    def put(self, ref, plan, size, blocks, deadline):
        self._before_write()
        require(self is self.owner.transport and plan == self.owner.plan.sha256)
        return super().put(ref, plan, size, blocks, deadline)


async def _reap(proc):
    """Drain paused asyncio pipes after kill and require a local exit status."""
    async with asyncio.timeout(1):
        with suppress(OSError):
            for _ in range(8):
                if not await proc.stdout.read(65536):
                    break
        code = await proc.wait()
        require(type(code) is int and code == proc.returncode)


async def _stop(proc, seconds=1):
    with suppress(OSError):
        proc.stdin.close()
    if proc.returncode is None:
        with suppress(OSError):
            proc.kill()
    task = asyncio.create_task(_reap(proc))
    task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
    try:
        await asyncio.wait((task,), timeout=max(0, min(1, seconds)))
        if not task.done():
            raise TimeoutError("tenant SSH reap unconfirmed")
        task.result()
    finally:
        if not task.done():
            task.cancel()


async def _cleanup(primary, operation, label):
    try:
        await operation
    except (Exception, asyncio.CancelledError):
        if not isinstance(primary, asyncio.CancelledError):
            raise
        primary.add_note(f"tenant SSH {label} reap unconfirmed")


async def _health_body(reader):
    # The pinned ASGI health endpoint sends a fixed-length JSON response.
    head = await reader.readuntil(b"\r\n\r\n")
    require(len(head) <= 8192)
    status, *fields = head[:-4].split(b"\r\n")
    require(status.startswith(b"HTTP/1.1 200 "))
    length = None
    for field in fields:
        name, sep, value = field.partition(b":")
        require(sep and name and name == name.strip() and name.lower() != b"transfer-encoding")
        if name.lower() == b"content-length":
            require(length is None and value.strip().isdigit())
            length = int(value)
    require(length is not None and 0 < length <= CONTROL_BYTES)
    body = await reader.readexactly(length)
    return json.loads(body.decode("utf-8"), object_pairs_hook=unique)


class TenantSSHServer:
    """Serial control; transport is a synchronous SSHTransport only while active."""

    def __init__(self, *, host, user, ssh_port, identity, known_hosts, root,
                 expected_node, series_sha256):
        require(user != "root" and is_hex(expected_node, 64) and is_hex(series_sha256, 64))
        self._command = _command(root)
        self._root = root
        self._endpoint = host, user, ssh_port, 8189, identity, known_hosts
        self._pin = expected_node
        self._digest = series_sha256
        self._state = "new"
        self._proc = self._pid = None
        self._index = 0
        self._channel = self.transport = self.plan = None
        self._wall, self._start = time.time(), time.monotonic()

    def _now(self):
        return max(time.time(), self._wall + (time.monotonic() - self._start))

    def _verify(self):
        require(self._state in ("busy", "active") and self._proc.returncode is None
                and not self._proc.stdout.at_eof()
                and self._control.node == self._pin)
        now = self._now()
        if now >= self._until or (self._state == "busy" and now >= self._end):
            raise TimeoutError

    @asynccontextmanager
    async def _step(self, states, target, deadline, limit=300):
        require(self._state in states)
        self._state = "busy"
        self._channel = self.transport = self.plan = None
        try:
            require(type(deadline) in (float, int) and 0 < deadline < float("inf"))
            until = self._slots[self._index]["until"] if target == "active" else getattr(self, "_until", deadline)
            self._end = end = min(deadline, self._now() + limit, until)
            if end <= self._now():
                raise TimeoutError
            async with asyncio.timeout(end - self._now()) as timer:
                yield timer
                if target != "closed":
                    self._verify()
                if self._now() >= self._end:
                    raise TimeoutError
                self._state = target
        except BaseException as exc:
            await _cleanup(exc, self.abort(seconds=getattr(self, "_end", 0) - self._now()), "control")
            if isinstance(exc, TimeoutError):
                raise TimeoutError("tenant SSH deadline expired") from None
            if isinstance(exc, Exception):
                raise RuntimeError("tenant SSH exchange unconfirmed") from None
            raise

    async def _exchange(self, line, state, *, before_write=None, **pins):
        self._verify()
        proc = self._proc
        if before_write is not None:
            # Dispatch only: a timely write keeps the original ACK budget.
            before_write()
        proc.stdin.write(line)
        if state == "active":
            # The old lease gates dispatch only. ACK and health use the new
            # slot, still inside the original caller's deadline and step cap.
            self._until = self._slots[self._index]["until"]
        await proc.stdin.drain()
        raw = bytearray()
        while True:
            chunk = await proc.stdout.read(4097 - len(raw))
            require(chunk and len(raw) + len(chunk) <= 4096)
            raw.extend(chunk)
            if b"\n" in chunk:
                break
        require(raw.endswith(b"\n") and raw.count(b"\n") == 1)
        ack = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
        if self._pid is None:
            require(type(ack["pid"]) is int and 0 < ack["pid"] < 2**32)
            self._pid = ack["pid"]
        # JSON spelling distinguishes true, 1 and 1.0, unlike dict equality.
        require(canonical(ack) == canonical(dict(pid=self._pid, state=state, **pins)))
        return ack

    async def launch(self, config, deadline, *, before_bootstrap=None):
        async with self._step(("new",), "started", deadline) as timer:
            line = canonical(config) + b"\n"
            require(len(line) <= 4 * 1024 * 1024)
            frozen = json.loads(line, object_pairs_hook=unique)
            require(digest(frozen) == self._digest)
            self._plans = _validate(frozen, self._root)
            self._slots = frozen["slots"]
            self._until = self._slots[0]["until"]
            # Only the validated snapshot can supply the first slot's lease.
            # Tighten the live timer before either SSH spawn or the first ACK.
            self._end = min(self._end, self._until)
            remaining = self._end - self._now()
            if remaining <= 0:
                raise TimeoutError
            timer.reschedule(min(timer.when(), asyncio.get_running_loop().time() + remaining))
            self._control = SSHTransport(*self._endpoint, self._slots[0]["token"])
            require(self._control.node == self._pin)
            args = self._control.command()
            require(args[-3:-1] == ["-W", "127.0.0.1:8189"])
            if self._now() >= self._end:
                raise TimeoutError
            self._proc = await asyncio.create_subprocess_exec(
                *args[:-3], args[-1], self._command, limit=4096,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL)
            return await self._exchange(line, "started", before_write=before_bootstrap,
                                        port=8189, series_sha256=self._digest)

    async def warm(self, deadline):
        async with self._step(("started",), "warm", deadline):
            first = self._plans[0]
            return await self._exchange(b'{"action":"warm"}\n', "warm", device="cuda",
                                        versions_sha256=first.versions_sha256,
                                        vocabulary_sha256=first.vocabulary_sha256)

    async def _health(self, channel):
        proc = None
        try:
            async with asyncio.timeout(min(10, self._end - self._now())):
                proc = await asyncio.create_subprocess_exec(
                    *channel.command(), limit=8192, stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
                channel._before_write()
                proc.stdin.write((
                    "GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1:8189\r\n"
                    f"Authorization: Bearer {channel.token}\r\n"
                    "Connection: close\r\nContent-Length: 0\r\n\r\n"
                ).encode("ascii"))
                await proc.stdin.drain()
                health = await _health_body(proc.stdout)
                proc.stdin.close()
                require(await proc.stdout.read(1) == b"")
                require(await proc.wait() == 0 and proc.returncode == 0)
                return health
        except BaseException as exc:
            if proc is not None:
                await _cleanup(exc, _stop(proc, self._end - self._now()), "health")
            raise

    async def activate(self, plan, journal_id, deadline):
        async with self._step(("warm", "active"), "active", deadline):
            index = self._index
            slot = self._slots[index]
            require(type(plan) is Plan and plan.sha256 == self._plans[index].sha256
                    and is_hex(journal_id) and journal_id == slot["journal_id"])
            plan = self._plans[index]
            command = dict(action="activate", index=index, plan_sha256=plan.sha256, journal_id=journal_id)
            ack = await self._exchange(canonical(command) + b"\n", "active", index=index, port=8189,
                                       device="cuda", versions_sha256=plan.versions_sha256,
                                       **plan.request(journal_id))
            channel = self._channel = _Channel(*self._endpoint, slot["token"], self)
            health = await self._health(channel)
            expected = dict(protocol=PROTOCOL, ready=True, session_id=plan.session_id,
                            generation=plan.generation, journal_id=journal_id)
            require(canonical(health) == canonical(expected))
            self._index += 1
            self.plan, self.transport = plan, channel
            return ack

    async def close(self, deadline):
        async with self._step(("started", "warm", "active"), "closed", deadline, 30):
            ack = await self._exchange(b'{"action":"close"}\n', "closed")
            self._proc.stdin.close()
            require(await self._proc.stdout.read(1) == b"" and await self._proc.wait() == 0)
            return ack

    async def abort(self, *, seconds=1):
        """Invalidate first; kill only the local OpenSSH child, never a remote PID."""
        self._state = "aborted"
        self._channel = self.transport = self.plan = None
        proc = self._proc
        if proc is not None:
            await _stop(proc, seconds)

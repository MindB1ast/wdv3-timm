"""Operator half of linux-cuda-v1. No attach or live relay until host acceptance."""
import asyncio
from concurrent.futures import Future
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import secrets
import threading
import time

from manager.pod_client import Session
from manager.pod_transport import SSHTransport, unique
from wdv3_server.contract import Plan, authorize, digest, is_hex, require
from wdv3_server.lifecycle import LIMIT, signed, slot_id, verified
from wdv3_server.lifecycle_cuda import PROFILE, READY, CudaInference, launch_manifest, resources_pin
from wdv3_server.manifest import Memory, Original, RESERVE, check_manifest
from wdv3_server.receipts import Environment
from .pod_deploy import WIRE, key_file
from .pod_deploy_cuda_host import validate_approved, volume_name
from .pod_session import Portion, Series
from .pod_session_limits import check_cuda_series
from .remote_rental import Blocked


def _line(line):
    require(type(line) is bytes and 1 < len(line) <= LIMIT and line.endswith(b"\n")
            and line.count(b"\n") == 1 and b"\r" not in line)
    return line


def _require_relay():
    raise Blocked("wdv3-cuda-v1 host relay has not passed acceptance")


def preview_binding(series, handoff, slots, limits, control_key):
    """Before pinning launch: provision only binding.private_record() as cuda-preview.json.

    The series may still lack its resource/launch hashes here. Put digest(record)
    in the root template's preview_sha256; the operator rechecks both at launch.
    """
    from . import pod_session_preview as previews
    from wdv3_server.cuda_preview import PreviewBinding

    spec = series.preview
    require(type(spec) is previews.RemotePreview and type(handoff) is previews.RemoteHandoff)
    spec.validate(series)
    slot = slots[-1]
    previews.authorize(series, handoff, tuple(Original(**e) for e in slot["entries"]))
    last = series.portions[-1]
    require(last.session.journal_id == slot["journal_id"] and last.plan.sha256 == digest(slot["plan"]))
    approval = PreviewBinding(
        selection=handoff.approved.selection, plan_sha256=last.plan.sha256,
        journal_id=last.session.journal_id, node=limits["node"], environment=limits["environment"],
        token_sha256=hashlib.sha256(slot["token"].encode("ascii")).hexdigest(),
        preview_token=handoff.token, key=handoff.key, maximum=spec.maximum,
        timeout_s=spec.timeout_s, close_reserve_s=spec.close_reserve_s)
    approval.bind_final([part.plan for part in series.portions], slots, limits, control_key.hex())
    return approval


_REAP_SECONDS = 1.0


class _SSHChild:
    """Own one SSH process independently of the guard's asyncio.run lifetime."""

    def __init__(self, cmd, line, stop, expires):
        self.stop, self.expires = stop, expires
        self._gate = threading.Lock()
        self.aborted = self.write_admitted = False
        self.response, self.reaped = Future(), Future()
        self.io = None
        self.waiter = None
        self.stdin_close_attempted = False
        self.stdin_close_error = None
        # Capture the fixed spawn implementation before handing off ownership.
        self.spawn = asyncio.create_subprocess_exec
        threading.Thread(target=self._run, args=(cmd, line), name="cuda-ssh", daemon=True).start()

    def _run(self, cmd, line):
        try:
            loop = asyncio.new_event_loop()
            try:
                reply = loop.run_until_complete(self._own(cmd, line))
            except BaseException as error:
                # Preserve the first failure if loop.close also fails.
                self._fail(error)
                raise
            finally:
                loop.close()
            require(loop.is_closed())
        except BaseException as error:
            self._fail(error)
            self.reaped.set_result(False)
        else:
            self.reaped.set_result(True)
            if not self.response.done():
                self.response.set_result((reply, None))

    def _fail(self, error):
        if not self.response.done():
            self.response.set_result((None, error))

    def _left(self):
        return min(self.stop - time.monotonic(), self.expires - time.time())

    def _admit_write(self):
        # Linearization point. The winner owns one write, not a guarantee of
        # delivery. Neither network I/O nor cross-thread scheduling holds this lock.
        with self._gate:
            if self.aborted or self.write_admitted or self._left() <= 0:
                raise TimeoutError
            self.write_admitted = True

    def _forbid_write(self):
        with self._gate:
            self.aborted = True
            return self.io

    def _close_stdin(self, proc):
        if not self.stdin_close_attempted:
            self.stdin_close_attempted = True
            try:
                proc.stdin.close()
            except Exception as error:
                self.stdin_close_error = error
        if self.stdin_close_error is not None:
            raise self.stdin_close_error

    async def _own(self, cmd, line):
        if self.aborted or self._left() <= 0:
            self._fail(TimeoutError())
            return None
        proc = await self.spawn(*cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                stderr=asyncio.subprocess.DEVNULL, limit=LIMIT)
        reply = None
        try:
            # Only I/O is cancellable from outside. Never cancel spawn or reap.
            self.io = asyncio.create_task(self._transfer(proc, line))
            reply = await self.io
        except BaseException as error:
            self._fail(error)
        await self._finish(proc)
        return reply

    async def _finish(self, proc):
        # returncode alone does not establish that the pipe transports closed.
        failure = None
        if proc.returncode is None:
            try:
                proc.kill()
            except Exception as error:
                failure = error
        try:
            self._close_stdin(proc)
        except Exception as error:
            failure = failure or error

        async def channels():
            # Synchronous in-memory writers finish at close(); asyncio's SSH
            # StreamWriter also has an asynchronous close acknowledgement.
            if hasattr(proc.stdin, "wait_closed"):
                await proc.stdin.wait_closed()
            # Discard residual bytes only on failure, never parse a third line.
            while not proc.stdout.at_eof():
                await proc.stdout.read(LIMIT)
                await asyncio.sleep(0)

        async with asyncio.timeout(_REAP_SECONDS):
            status, closed = await asyncio.gather(
                self.waiter if self.waiter is not None else proc.wait(),
                channels(), return_exceptions=True)
        if failure is not None:
            raise failure
        for result in (status, closed):
            if isinstance(result, BaseException):
                raise result
        require(type(status) is int and status == proc.returncode)

    async def _transfer(self, proc, line):
        async with asyncio.timeout(self._left()):
            self._admit_write()
            proc.stdin.write(line)
            await proc.stdin.drain()
            self._close_stdin(proc)
            host = _line(await proc.stdout.readline())
            reply = _line(await proc.stdout.readline())
            require(await proc.stdout.read(1) == b"")
            self.waiter = asyncio.create_task(proc.wait())
            require(await asyncio.shield(self.waiter) == 0)
            return host, reply

    async def abort(self):
        io = self._forbid_write()
        if io is not None:
            try:
                io.get_loop().call_soon_threadsafe(io.cancel)
            except RuntimeError:
                pass  # owner already closed its loop
        end = time.monotonic() + _REAP_SECONDS
        reaper = asyncio.wrap_future(self.reaped)
        while not self.reaped.done():
            left = min(end - time.monotonic(), self._left())
            if left <= 0:
                return False
            try:
                await asyncio.wait({reaper}, timeout=left)
            except asyncio.CancelledError:
                continue  # preserve the first failure and the original cleanup bound
        return self.reaped.result()


class LinuxCuda:
    """Single-use control channel. The guard owns cost, authorization and Stop."""

    def __init__(self, *, identity: Path, control_key: bytes, environment: Environment,
                 approved, limits, slots, manifest, handoff=None):
        require(type(control_key) is bytes and len(control_key) == 32)
        require(type(environment) is Environment and environment.api_port == 8189)
        self.identity, self._key, self.environment = identity, control_key, environment
        self._approved = deepcopy(validate_approved(approved))
        self._limits, self._slots, self._manifest = deepcopy((limits, slots, manifest))
        self._role = self._approved["role"]
        self._handoff = handoff
        self.sequence = 0
        self.runtime = self.host = self.series = None
        self.failed = self.closed = self.uncertain = False
        self.cleanup_incomplete = False
        self.last_write_admitted = False
        self.receipts = []
        self._nonces = set()
        self._pending = None

    def check_launch(self, series):
        require(self.series is None and not self.failed and type(series) is Series)
        approved = validate_approved(self._approved)
        limits, parts = self._limits, series.portions
        require(type(parts) is tuple and parts and type(self._slots) is list and len(parts) == len(self._slots))
        require(all(type(p) is Portion and type(p.plan) is Plan and type(p.session) is Session
                    and is_hex(p.ref) for p in parts))
        check_cuda_series(series)
        require(type(series.setup_s) is int and series.setup_s >= 15)
        require(all(type(n) is int and n >= WIRE * (len(parts) + 3)
                    for n in (series.install_bytes, series.setup_download)))
        require(type(limits) is dict and set(limits) == {
            "image", "memory", "node", "environment", "host_sha256", "ram", "vram", "disk",
            "max_entries", "max_bytes", "untils", "search_inputs_sha256"})
        require(approved["profile"] == PROFILE and limits["host_sha256"] == digest(approved)
                and limits["image"] == approved["image"] == series.image_sha256
                and limits["memory"] == approved["memory"] and limits["node"] == self.environment.node
                and limits["environment"] == self.environment.commitment)
        require(all(type(n) is int and n > 0 for n in (
            limits["memory"], limits["vram"], limits["max_entries"], limits["max_bytes"],
            limits["ram"], limits["disk"], series.ram_bytes, series.disk_bytes)))
        require(limits["ram"] == series.ram_bytes <= limits["memory"]
                and limits["disk"] == series.disk_bytes and limits["max_bytes"] + RESERVE <= limits["memory"])
        untils = limits["untils"]
        require(type(untils) is list and all(type(t) is int and t > time.time() for t in untils)
                and untils == sorted(untils) == [p.session.deadline for p in parts])
        search = self._role == "search"
        require(bool(series.split) == search and limits["search_inputs_sha256"] ==
                (digest(parts[0].plan.inputs) if search else None))
        ids = []
        seen_images, seen_refs, seen_profiles = set(), set(), set()
        for part, raw in zip(parts, self._slots, strict=True):
            p, s = part.plan, part.session
            require(p.role == s.role == raw["role"] == self._role and s.node == self.environment.node
                    and (p.session_id, p.generation) == (s.session_id, s.generation)
                    and s.journal_id == raw["journal_id"] and p.sha256 == digest(raw["plan"])
                    and p.profiles_sha256 == digest(raw["profiles"]) and raw["cdn_pins"] == {}
                    and raw["ssh_user"] == self.environment.ssh_user and raw["host_pin"] == self.environment.host_pin)
            require(raw["token"] != self._key.hex())
            authorize((p,), raw["grants"])
            entries = tuple(Original(**e) for e in raw["entries"])
            check_manifest(p, entries)
            require(all(e.cdn_md5 is None for e in entries))
            if search:
                for profile in raw["profiles"]:
                    pin = digest(profile)
                    require(pin not in seen_profiles)
                    seen_profiles.add(pin)
            else:
                require(len(raw["profiles"]) == 1)
                for entry in entries:
                    require(entry.image_sha256 not in seen_images and entry.ref not in seen_refs)
                    seen_images.add(entry.image_sha256)
                    seen_refs.add(entry.ref)
            ids.append(slot_id(p, s.journal_id))
        for values in (ids, [p.ref for p in parts], [p.session.session_id for p in parts],
                       [p.session.journal_id for p in parts], [s["token"] for s in self._slots]):
            require(len(set(values)) == len(parts))
        from .pod_session_preview import RemotePreview

        require((type(series.preview) is RemotePreview) == (self._handoff is not None))
        preview = (preview_binding(series, self._handoff, self._slots, limits, self._key)
                   if self._handoff is not None else None)
        resources = resources_pin(self._role, self._slots, limits, preview=preview)
        manifest = launch_manifest(self._role, limits, resources, digest(ids), hashlib.sha256(self._key).hexdigest())
        require(resources == series.resources_sha256 and type(self._manifest) is dict
                and digest(manifest) == digest(self._manifest) == series.launch_sha256)
        _require_relay()
        self._preview = preview

    async def exchange(self, line):
        # Consume the exact internally signed frame before yielding. Not a
        # general SSH primitive, even during an admitted series.
        pending = self._pending
        if pending is None or line is not pending[0]:
            raise Blocked("no pending CUDA transition")
        self._pending = None
        _require_relay()
        _, expires, stop = pending
        ssh = self._ssh
        require(ssh.node == self.environment.node and key_file(ssh.identity) == self._control_pin)
        cmd = ["ssh", "-F", "none", "-T", "-a", "-x", "-oBatchMode=yes", "-oIdentitiesOnly=yes",
               "-oIdentityAgent=none", "-oStrictHostKeyChecking=yes", "-oGlobalKnownHostsFile=none",
               "-oUpdateHostKeys=no", "-oConnectTimeout=5", "-oConnectionAttempts=1",
               "-oClearAllForwardings=yes", "-oPreferredAuthentications=publickey",
               f'-oUserKnownHostsFile="{ssh.known_hosts.as_posix()}"', "-i", str(ssh.identity),
               "-p", str(ssh.ssh_port), f"{ssh.user}@{ssh.host}", "wdv3-cuda-v1"]
        require(time.time() < expires and time.monotonic() < stop)
        child = _SSHChild(cmd, _line(line), stop, expires)
        try:
            reply, failure = await asyncio.shield(asyncio.wrap_future(child.response))
            if failure is not None:
                raise failure
            return reply
        except BaseException as error:
            try:
                self.cleanup_incomplete = not await child.abort()
            except (Exception, asyncio.CancelledError):
                self.cleanup_incomplete = True
            if self.cleanup_incomplete:
                error.add_note("CUDA SSH cleanup unconfirmed; do not retry")
            raise
        finally:
            # After abort the gate is sealed even if spawn is still pending.
            self.last_write_admitted = child.write_admitted

    def _host_proof(self, line, launch):
        host = json.loads(_line(line).decode("utf-8"), object_pairs_hook=unique)
        require(type(host) is dict and set(host) == {
            "image_sha256", "memory", "container", "pid", "started",
            "gpu_uuid", "deployment_role", "volume", "launched"})
        require(host.pop("launched") is launch and is_hex(host["container"], 64)
                and type(host["pid"]) is int and host["pid"] > 1
                and type(host["started"]) is str and host["started"].strip()
                and host["deployment_role"] == self._role and host["volume"] == volume_name(self._role)
                and host["gpu_uuid"] == self._approved["gpu_uuid"]
                and host["image_sha256"] == self.series.image_sha256
                and type(host["memory"]) is int and host["memory"] == self._approved["memory"]
                and (self.host is None or host == self.host))
        return host

    def _process_proof(self, line, request):
        facts = verified(self._key, _line(line))
        require(type(facts) is dict and is_hex(facts.get("runtime")))
        action = request["action"]
        expected = dict(request=digest(request), runtime=self.runtime or facts["runtime"],
                        role=self._role, deadline=self._end, until=request["until"],
                        mode={"warm": READY, "close": "closed"}.get(action))
        if action != "close":
            expected.update(resources_sha256=self.series.resources_sha256, node=self.environment.node,
                            environment=self.environment.commitment, memory=self._approved["memory"])
            for name in ("ram", "vram", "disk"):
                field = "free_" + name
                require(type(facts.get(field)) is int and facts[field] >= request[name])
                expected[field] = facts[field]
            require(facts["free_ram"] <= expected["memory"])
            Memory(facts["free_ram"], facts["free_vram"]).admit(self._workspace)
        require(digest(facts) == digest(expected))
        return facts

    async def _command(self, action, deadline, part=None):
        require(not self.failed and not self.closed and self.series is not None and type(action) is str)
        parts = self.series.portions
        if action == "activate":
            require(2 <= self.sequence < len(parts) + 2 and type(part) is Portion
                    and part == parts[self.sequence - 2])
        else:
            require(part is None and ((action == "deliver" and self.sequence == 0)
                                      or (action == "warm" and self.sequence == 1)
                                      or (action == "close" and self.sequence > 0)))
        require(type(deadline) in (float, int) and math.isfinite(deadline))
        require(self._ssh.node == self.environment.node and key_file(self._ssh.identity) == self._control_pin)
        now, start = time.time(), time.monotonic()
        until = part.session.deadline if part else 0
        slot_end = self._until or self._limits["untils"][0]
        expires = min(deadline, now + 55, slot_end, until or self._end)
        if action == "deliver":
            require(expires - now > 10)
        stop = min(self._stop_at - (self._end - slot_end), start + (expires - now))
        require(now < expires and start < stop)
        nonce = secrets.token_hex(16)
        require(nonce not in self._nonces)
        self._nonces.add(nonce)
        request = dict(profile=PROFILE, action=action, role=self._role, sequence=self.sequence,
                       nonce=nonce, binding=digest(self._binding), slots=self._manifest["slots"],
                       runtime=self.runtime, expires=expires, until=until, deadline=self._end,
                       image=self.series.image_sha256, memory=self._approved["memory"],
                       resources=self.series.resources_sha256, environment=self.environment.commitment,
                       node=self.environment.node, ram=self.series.ram_bytes, vram=self._limits["vram"],
                       disk=self.series.disk_bytes, slot=slot_id(part.plan, part.session.journal_id) if part else None)
        if action == "deliver":
            request.update(launch=self.series.launch_sha256, rental=self._binding)
        line = signed(self._key, request)
        # Latch before the first await: cancellation, lost ACK and an invalid
        # response all leave a terminal outcome, including on close.
        self.failed = self.uncertain = True
        self.last_write_admitted = False
        async with asyncio.timeout(stop - time.monotonic()):
            self._pending = (line, expires, stop)
            try:
                first, second = await self.exchange(line)
            finally:
                self._pending = None
        host = self._host_proof(first, action == "deliver")
        facts = self._process_proof(second, request)
        require(time.time() < expires and time.monotonic() < stop)
        self.runtime, self.host = facts["runtime"], host
        self.receipts.append(dict(action=action, host=host.copy(), process=facts.copy()))
        if part:
            self._until = until
        self.sequence += 1
        self.closed = action == "close"
        self.failed = self.uncertain = False
        return facts

    async def launch(self, series, binding, endpoint, deadline):
        self.check_launch(series)
        require(type(endpoint) is SSHTransport and endpoint.api_port == 8189
                and endpoint.node == self.environment.node)
        self._control_pin = key_file(self.identity)
        require(self._control_pin != key_file(endpoint.identity))
        self._ssh = SSHTransport(endpoint.host, endpoint.user, endpoint.ssh_port, 8189,
                                 self.identity, endpoint.known_hosts, "unused")
        self._binding = deepcopy(binding)
        self._end = self._manifest["deadline"]
        # Reuse the server's structural validation with the actual binding.
        # This constructor does not probe CUDA, load weights or open a journal.
        backend = CudaInference(dict(profile=PROFILE, role=self._role, limits=self._limits,
                                     slots=self._slots, control_key=self._key.hex(), binding=self._binding,
                                     deadline=self._end), preview=self._preview)
        require(self._end < self._binding["deadline"] and backend.pin == series.resources_sha256
                and backend.plans == [p.plan for p in series.portions])
        self._workspace = backend.workspace
        self._stop_at = time.monotonic() + (self._end - time.time())
        self._until = 0
        self.series = series
        facts = await self._command("deliver", deadline)
        return dict(facts, launched=True, image_sha256=self.host["image_sha256"])

    async def warm(self, runtime, deadline):
        require(is_hex(runtime) and runtime == self.runtime)
        await self._command("warm", deadline)
        return self.runtime

    async def activate(self, runtime, portion, deadline):
        require(is_hex(runtime) and runtime == self.runtime)
        await self._command("activate", deadline, portion)
        return self.runtime

    async def close(self, runtime, deadline):
        require(is_hex(runtime) and runtime == self.runtime)
        await self._command("close", deadline)
        return self.runtime

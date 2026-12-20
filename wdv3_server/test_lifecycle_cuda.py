"""Local control protocol with synthetic slots; no sockets, model imports or rental."""
import asyncio
from contextlib import asynccontextmanager, nullcontext
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import cuda_service, lifecycle as life, lifecycle_cuda as cuda
from .contract import PROTOCOL, Plan, digest
from .manifest import LIMITS, Memory, Original, schedule


KEY = b"k" * 32


def template(role="tag", *, repeat=False, subset=False, same_profile=False):
    deadline = int(time.time()) + 600
    binding = dict(instance_id="pod", generation=3, session="a"*32, deadline=deadline+60)
    slots = []
    search = role == "search"
    for i in range(2):
        indexes = range(100 + (0 if subset and i else 1)) if search else [i]
        entries = tuple(Original(f"{j:032x}", digest(0 if repeat else j), 10, "png", 1, 1)
                        for j in indexes)
        profiles = [dict(schema_version=1, name="ready", detectors=[],
                         tagger=dict(model="big" if search and i and not same_profile else "vit"),
                         full=dict(gen_threshold=.6, char_threshold=.7))]
        plan = Plan(PROTOCOL, f"{i+1:032x}", 1, role, "search" if search else "ordinary",
                    digest("split") if search else None, tuple(e.commitment for e in entries),
                    schedule(entries), digest(profiles), LIMITS, digest("versions"), digest("csv"))
        slots.append(dict(role=role, plan=asdict(plan), entries=list(map(asdict, entries)),
                          profiles=profiles, volume="/state", directory=f"/state/{plan.sha256}/export",
                          journal_id=f"{i+10:032x}", token=digest(["token", i]),
                          grants=dict(protocol=PROTOCOL, role=role, generation=1,
                                      session_id=plan.session_id, plans=[plan.sha256]),
                          settings=dict(device="cuda", wd_models={"vit": "/models/vit", "big": "/models/big"},
                                        yolo_models={}), workspace=dict(ram=1024, vram=1024),
                          ssh_user="pod", host_pin="example ssh-ed25519 AAAA", cdn_pins={}))
    limits = dict(image=digest("image"), environment=digest("env"), node=digest("node"),
                  host_sha256=digest(["gpu", role]),
                  memory=4 << 30, ram=1 << 30, vram=1 << 30, disk=1024,
                  max_entries=4, max_bytes=1 << 30, untils=[deadline-60, deadline],
                  search_inputs_sha256=digest(slots[0]["plan"]["inputs"]) if search else None)
    return dict(profile=cuda.PROFILE, role=role, slots=slots, control_key=KEY.hex(), limits=limits,
                deadline=deadline, binding=binding)


def resident(config):
    return life.Resident(cuda.CudaInference(config), config["binding"], config["deadline"])


class FakeWriter:
    """Control-socket writer double: captures the ACK, gates/fails drain."""

    def __init__(self, *, gate=None, error=None):
        self.sent = []
        self.gate = gate
        self.error = error
        self.written = asyncio.Event()

    def write(self, data):
        self.sent.append(data)
        self.written.set()

    async def drain(self):
        if self.error is not None:
            raise self.error
        if self.gate is not None:
            await self.gate.wait()


def request(r, action):
    limits = r.backend.limits
    index = r.index if action == "activate" else None
    data = {k: limits[k] for k in ("node", "environment", "image", "memory", "ram", "vram", "disk")}
    data.update(profile=cuda.PROFILE, role=r.backend.role, sequence=r.sequence, action=action,
                binding=digest(r.binding), slots=digest(r.ids), resources=r.backend.pin,
                nonce=f"{r.sequence:032x}", runtime=r.runtime if r.sequence else None,
                deadline=r.deadline, expires=time.time()+20,
                slot=r.ids[index] if index is not None else None,
                until=limits["untils"][index] if index is not None else 0)
    if action == "deliver":
        data.update(rental=r.binding, launch=digest(cuda.launch_manifest(
            r.backend.role, limits, r.backend.pin, digest(r.ids), hashlib.sha256(KEY).hexdigest())))
    return data


class CudaLifecycle(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal

        try:
            LowRamMonitor().preflight()
        except LowRamRefusal as exc:
            raise unittest.SkipTest("768 MiB reserve unavailable") from exc

    def setUp(self):
        self.events = []
        self.status = "completed"
        self.owners = []
        self.models_root = Path(self.enterContext(TemporaryDirectory()))
        for name in ("vit", "big"):
            (self.models_root / name).mkdir()
        self.enterContext(patch.object(cuda, "MODELS_ROOT", str(self.models_root)))
        self.build = self.enterContext(patch.object(cuda_service, "build_app", side_effect=self.app))
        self.enterContext(patch.object(cuda_service, "available_memory", return_value=Memory(2 << 30, 2 << 30)))
        self.enterContext(patch.object(life, "memory_limit", return_value=4 << 30))
        self.enterContext(patch("wdv3_server.runtime.observe_environment", return_value=SimpleNamespace(
            node=digest("node"), commitment=digest("env"))))
        self.enterContext(patch.object(cuda.shutil, "disk_usage", return_value=SimpleNamespace(free=4096)))

    def app(self, raw, journal, *, resident):
        self.owners.append(resident)
        pin, = raw["grants"]["plans"]
        self.assertEqual(journal.as_posix(), f"/state/{pin}/jobs.sqlite")
        self.assertEqual(resident.role, raw["role"])
        self.assertFalse(resident.snapshot()["closed"])
        db = SimpleNamespace(execute=lambda sql: SimpleNamespace(fetchall=lambda: [(self.status,)]))
        queue = SimpleNamespace(plans={pin: raw["plan"]}, identity=(raw["journal_id"], digest(raw["grants"])),
                                stop=threading.Event(),
                                transaction=lambda: nullcontext(db), fresh_only=False)

        @asynccontextmanager
        async def lifespan(app):
            self.assertTrue(queue.fresh_only)
            self.events.append(("open", pin))
            try:
                yield
            finally:
                self.assertFalse(resident.snapshot()["closed"])
                queue.stop.set()
                self.events.append(("joined", pin))

        return SimpleNamespace(state=SimpleNamespace(journal=queue),
                               router=SimpleNamespace(lifespan_context=lifespan))

    async def command(self, r, action):
        payload = request(r, action)
        wire = await r.exchange(KEY, life.signed(KEY, payload))
        reply = life.verified(KEY, wire)
        self.assertEqual(reply["request"], digest(payload))
        self.assertEqual(reply["runtime"], r.runtime)
        self.assertEqual(reply["role"], r.backend.role)
        self.assertEqual(reply["until"], payload["until"])
        return reply

    async def _http_status(self, r):
        messages = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            messages.append(message)

        scope = dict(type="http", http_version="1.1", method="GET", scheme="http",
                     path="/v1/health", raw_path=b"/v1/health", query_string=b"",
                     root_path="", headers=[], client=("127.0.0.1", 1),
                     server=("127.0.0.1", 8189))
        await r.http(scope, receive, send)
        return next(m["status"] for m in messages
                    if m["type"] == "http.response.start")

    async def test_http_and_next_command_wait_for_ack_drain(self):
        r = resident(template())
        await self.command(r, "deliver")
        await self.command(r, "warm")
        gate = asyncio.Event()
        writer = FakeWriter(gate=gate)
        activate = request(r, "activate")
        first = asyncio.create_task(
            r.exchange(KEY, life.signed(KEY, activate), writer))
        await writer.written.wait()  # transition applied, ACK drain pending
        self.assertEqual(await self._http_status(r), 503)
        close_payload = request(r, "close")
        second = asyncio.create_task(
            r.exchange(KEY, life.signed(KEY, close_payload)))
        await asyncio.sleep(0.05)
        self.assertFalse(second.done())  # serialized behind the drain
        self.assertFalse(r.closed)
        gate.set()
        ack = await first
        self.assertEqual(life.verified(KEY, ack)["request"], digest(activate))
        self.assertEqual(writer.sent, [ack])  # exactly one ACK attempt
        await second
        self.assertTrue(r.closed)

    async def test_ack_drain_failure_is_terminal_uncertain_without_repeat(self):
        for error in (OSError("ack send failed"), TimeoutError("ack drain timeout")):
            with self.subTest(error=type(error).__name__):
                self.events.clear()
                self.owners.clear()
                r = resident(template())
                await self.command(r, "deliver")
                await self.command(r, "warm")
                writer = FakeWriter(error=error)
                with self.assertRaises(type(error)):
                    await r.exchange(KEY, life.signed(KEY, request(r, "activate")),
                                     writer)
                self.assertEqual(len(writer.sent), 1)  # effect attempted once
                self.assertTrue(r.uncertain and r.failed)
                self.assertEqual(await self._http_status(r), 503)
                retry_writer = FakeWriter()
                with self.assertRaises(ValueError):
                    await r.exchange(KEY, life.signed(KEY, request(r, "close")),
                                     retry_writer)
                self.assertEqual(retry_writer.sent, [])  # never repeated

    async def test_ack_drain_hang_timeout_is_terminal_uncertain(self):
        r = resident(template())
        await self.command(r, "deliver")
        await self.command(r, "warm")
        writer = FakeWriter(gate=asyncio.Event())  # never released
        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(
                r.exchange(KEY, life.signed(KEY, request(r, "activate")), writer),
                timeout=1)
        self.assertEqual(len(writer.sent), 1)
        self.assertTrue(r.uncertain and r.failed)
        self.assertEqual(await self._http_status(r), 503)
        with self.assertRaises(ValueError):
            await r.exchange(KEY, life.signed(KEY, request(r, "close")))

    async def test_ack_drain_expired_by_wall_clock_is_uncertain(self):
        # No waiting: the fake drain jumps the wall clock past the
        # request expires; the post-drain deadline check must refuse
        # the ACK as locally expired and terminate the session.
        r = resident(template())
        await self.command(r, "deliver")
        await self.command(r, "warm")
        writer = FakeWriter()
        base = time.time()
        clock = [base]
        payload = request(r, "activate")

        async def drain_after_expiry():
            clock[0] = base + 3600

        writer.drain = drain_after_expiry
        with patch.object(life.time, "time", lambda: clock[0]):
            with self.assertRaises(TimeoutError):
                await r.exchange(KEY, life.signed(KEY, payload), writer)
        self.assertEqual(len(writer.sent), 1)  # attempted once, not repeated
        self.assertTrue(r.uncertain and r.failed)
        self.assertEqual(await self._http_status(r), 503)
        with self.assertRaises(ValueError):
            await r.exchange(KEY, life.signed(KEY, request(r, "close")))

    async def test_signed_failure_after_transition_is_uncertain(self):
        # ACK formation fails *after* the transition effect was applied:
        # same uncertain terminal path as a drain failure, and nothing
        # is ever written to the wire or repeated.
        r = resident(template())
        await self.command(r, "deliver")
        await self.command(r, "warm")
        real_signed = life.signed
        calls = []

        def flaky_signed(key, payload):
            calls.append(1)
            if len(calls) == 1:
                return real_signed(key, payload)  # verified() HMAC check
            raise ValueError("injected signed failure")

        writer = FakeWriter()
        line = life.signed(KEY, request(r, "activate"))  # before patching
        with patch.object(life, "signed", side_effect=flaky_signed):
            # exchange verifies with call #1 (real) and fails forming
            # the ACK at call #2, after the transition effect applied.
            with self.assertRaisesRegex(ValueError, "injected signed failure"):
                await r.exchange(KEY, line, writer)
        self.assertEqual(writer.sent, [])
        self.assertTrue(r.uncertain and r.failed)
        self.assertEqual(await self._http_status(r), 503)
        with self.assertRaises(ValueError):
            await r.exchange(KEY, life.signed(KEY, request(r, "close")))

    async def test_ack_sync_write_failure_is_terminal_uncertain(self):
        r = resident(template())
        await self.command(r, "deliver")
        await self.command(r, "warm")
        writer = FakeWriter()

        def failing_write(data):
            raise OSError("sync write failed")

        writer.write = failing_write
        with self.assertRaisesRegex(OSError, "sync write failed"):
            await r.exchange(KEY, life.signed(KEY, request(r, "activate")), writer)
        self.assertEqual(writer.sent, [])  # write itself never landed
        self.assertTrue(r.uncertain and r.failed)
        self.assertEqual(await self._http_status(r), 503)
        with self.assertRaises(ValueError):
            await r.exchange(KEY, life.signed(KEY, request(r, "close")))

    async def test_prepare_ack_drain_failure_blocks_without_uncertain(self):
        # Prepare keeps its own semantics: a locally failed ACK drain
        # blocks further commands/HTTP via failed, but does not mark
        # the CUDA-only uncertain state, and is never repeated.
        config = template()
        raw = config["slots"][0]
        plan = dict(raw["plan"], role="prepare", partition="unassigned")
        slot = dict(plans=[plan], journal_id=raw["journal_id"], token=raw["token"],
                    mac_key=digest("mac"), cdn_pins={})
        backend = life.Prepare(Path("/state"), [slot])
        r = life.Resident(backend, config["binding"], config["deadline"])
        facts = dict(node=digest("node"), environment=digest("env"), memory=4096,
                     resources_sha256=digest("codecs"), free_ram=2048, free_disk=4096)
        payload = dict(action="deliver", sequence=0, nonce=f"{0:032x}", role="prepare",
                       deadline=r.deadline, until=0, expires=time.time() + 10,
                       binding=digest(r.binding), slots=digest(r.ids), slot=None,
                       runtime=None, image=digest("cpu"), memory=4096,
                       node=facts["node"], environment=facts["environment"],
                       resources=facts["resources_sha256"], ram=10, disk=10)
        writer = FakeWriter(error=OSError("ack send failed"))
        with patch.object(backend, "facts", return_value=facts):
            with self.assertRaisesRegex(OSError, "ack send failed"):
                await r.exchange(KEY, life.signed(KEY, payload), writer)
        self.assertEqual(len(writer.sent), 1)
        self.assertTrue(r.failed and not r.uncertain and not r.closed)
        self.assertEqual(await self._http_status(r), 503)
        retry_writer = FakeWriter()
        with self.assertRaises(ValueError):
            await r.exchange(KEY, life.signed(KEY, payload), retry_writer)
        self.assertEqual(retry_writer.sent, [])
        await r.close()

    async def test_signed_time_shift_expires_ack_before_write(self):
        # No sleep: signed() itself jumps the wall clock past expires
        # after the transition effect.  The pre-write double-bound
        # check must refuse with zero bytes written, uncertain-closed.
        r = resident(template())
        await self.command(r, "deliver")
        await self.command(r, "warm")
        writer = FakeWriter()
        base = time.time()
        clock = [base]
        line = life.signed(KEY, request(r, "activate"))  # before patching
        real_signed = life.signed
        calls = []

        def shifting_signed(key, payload):
            calls.append(1)
            if len(calls) == 2:  # the ACK formation inside exchange
                clock[0] = base + 3600
            return real_signed(key, payload)

        with patch.object(life.time, "time", lambda: clock[0]), \
                patch.object(life, "signed", side_effect=shifting_signed):
            with self.assertRaises(TimeoutError):
                await r.exchange(KEY, line, writer)
        self.assertEqual(writer.sent, [])  # expired ACK never reached wire
        self.assertTrue(r.uncertain and r.failed)
        self.assertEqual(await self._http_status(r), 503)
        with self.assertRaises(ValueError):
            await r.exchange(KEY, life.signed(KEY, request(r, "close")))

    async def test_prepare_ack_drain_past_expires_is_refused(self):
        # Prepare now gets the same finite command deadline across
        # signed+drain (no sleep: drain jumps the wall clock past
        # expires).  Failure blocks via failed, without CUDA uncertain.
        config = template()
        raw = config["slots"][0]
        plan = dict(raw["plan"], role="prepare", partition="unassigned")
        slot = dict(plans=[plan], journal_id=raw["journal_id"], token=raw["token"],
                    mac_key=digest("mac"), cdn_pins={})
        backend = life.Prepare(Path("/state"), [slot])
        r = life.Resident(backend, config["binding"], config["deadline"])
        facts = dict(node=digest("node"), environment=digest("env"), memory=4096,
                     resources_sha256=digest("codecs"), free_ram=2048, free_disk=4096)
        base = time.time()
        clock = [base]
        payload = dict(action="deliver", sequence=0, nonce=f"{0:032x}", role="prepare",
                       deadline=r.deadline, until=0, expires=base + 10,
                       binding=digest(r.binding), slots=digest(r.ids), slot=None,
                       runtime=None, image=digest("cpu"), memory=4096,
                       node=facts["node"], environment=facts["environment"],
                       resources=facts["resources_sha256"], ram=10, disk=10)
        writer = FakeWriter()

        async def drain_after_expiry():
            clock[0] = base + 3600

        writer.drain = drain_after_expiry
        with patch.object(backend, "facts", return_value=facts), \
                patch.object(life.time, "time", lambda: clock[0]):
            with self.assertRaises(TimeoutError):
                await r.exchange(KEY, life.signed(KEY, payload), writer)
        self.assertEqual(len(writer.sent), 1)  # attempted once, then refused
        self.assertTrue(r.failed and not r.uncertain and not r.closed)
        self.assertEqual(await self._http_status(r), 503)
        retry_writer = FakeWriter()
        with self.assertRaises(ValueError):
            await r.exchange(KEY, life.signed(KEY, payload), retry_writer)
        self.assertEqual(retry_writer.sent, [])
        await r.close()

    async def test_models_symlink_refused_before_build_app(self):
        r = resident(template())
        await self.command(r, "deliver")
        await self.command(r, "warm")
        outside_dir = Path(self.enterContext(TemporaryDirectory()))
        outside = outside_dir / "outside.txt"
        outside.write_text("outside\n", encoding="utf-8")
        try:
            (self.models_root / "vit" / "config.json").symlink_to(outside)
        except OSError:
            self.skipTest("no symlink privilege on this host")
        owners_before = len(self.owners)
        with self.assertRaises(ValueError):
            await self.command(r, "activate")
        self.assertEqual(len(self.owners), owners_before)  # build_app not reached

    async def test_ordered_slots_share_only_owner_until_signed_close(self):
        for role in ("tag", "search"):
            with self.subTest(role=role):
                r = resident(template(role))
                self.events.clear()
                self.owners.clear()
                await self.command(r, "deliver")
                warm = request(r, "warm")
                self.assertEqual((await self.command(r, "warm"))["mode"], "cuda-runtime-ready")
                owner = r.backend.owner
                self.assertEqual(owner.snapshot()["portion"], 0)
                self.assertFalse(self.events)
                with self.assertRaises(ValueError):
                    await r.exchange(KEY, life.signed(KEY, warm))
                await self.command(r, "activate")
                await self.command(r, "activate")
                self.assertEqual(self.owners, [owner, owner])
                with patch.object(owner, "close", wraps=owner.close) as close:
                    self.assertEqual((await self.command(r, "close"))["mode"], "closed")
                    await r.close()
                    close.assert_called_once_with()
                self.assertEqual(self.events, [(event, p.sha256) for p in r.plans for event in ("open", "joined")])
                self.assertTrue(owner.snapshot()["closed"])
                self.assertIsNone(r.active)
                with self.assertRaises(ValueError):
                    await self.command(r, "close")

    async def test_prepare_wire_keeps_its_own_shape_and_mode(self):
        config = template()
        raw = config["slots"][0]
        plan = dict(raw["plan"], role="prepare", partition="unassigned")
        slot = dict(plans=[plan], journal_id=raw["journal_id"], token=raw["token"],
                    mac_key=digest("mac"), cdn_pins={})
        backend = life.Prepare(Path("/state"), [slot])
        r = life.Resident(backend, config["binding"], config["deadline"])
        facts = dict(node=digest("node"), environment=digest("env"), memory=4096,
                     resources_sha256=digest("codecs"), free_ram=2048, free_disk=4096)
        with (patch.object(backend, "facts", return_value=facts),
              patch.object(backend, "warm", return_value="prepare-codecs")):
            for i, action in enumerate(("deliver", "warm")):
                payload = dict(action=action, sequence=i, nonce=f"{i:032x}", role="prepare",
                               deadline=r.deadline, until=0, expires=time.time()+10,
                               binding=digest(r.binding), slots=digest(r.ids), slot=None,
                               runtime=r.runtime if i else None, image=digest("cpu"), memory=4096,
                               node=facts["node"], environment=facts["environment"],
                               resources=facts["resources_sha256"], ram=10, disk=10)
                reply = life.verified(KEY, await r.exchange(KEY, life.signed(KEY, payload)))
                self.assertEqual(reply, dict(facts, role="prepare", runtime=r.runtime, until=0,
                                             deadline=r.deadline, request=digest(payload),
                                             mode="prepare-codecs" if i else None))
        self.build.assert_not_called()
        await r.close()

    async def test_manifest_scope_and_isolation(self):
        for config in (template(repeat=True), template("search", subset=True),
                       template("search", same_profile=True)):
            with self.assertRaises(ValueError):
                resident(config)
        for field in ("token", "journal_id", "directory"):
            config = template()
            config["slots"][1][field] = config["slots"][0][field]
            with self.assertRaises(ValueError):
                resident(config)
        config = template("search")
        config["limits"]["search_inputs_sha256"] = digest("foreign set")
        with self.assertRaises(ValueError):
            resident(config)
        for field, value in (("role", "search"), ("volume", "/other"), ("hooks", {})):
            config = template()
            config["slots"][0][field] = value
            with self.assertRaises(ValueError):
                resident(config)
        config = template()
        config["slots"][1]["entries"][0]["size"] += 1
        with self.assertRaises(ValueError):
            resident(config)
        config = template()
        config["slots"][1]["grants"] = config["slots"][0]["grants"]
        with self.assertRaises(ValueError):
            resident(config)

    async def test_no_unsigned_close_or_rebound_launch(self):
        r = resident(template())
        payload = request(r, "deliver")
        for field in ("launch", "binding", "slots", "resources", "image", "environment", "role", "extra"):
            with self.assertRaises(ValueError):
                await r.exchange(KEY, life.signed(KEY, dict(payload, **{field: digest("different")})))
        await self.command(r, "deliver")
        await self.command(r, "warm")
        close = request(r, "close")
        with self.assertRaises(ValueError):
            await r.exchange(KEY, life.signed(b"x"*32, close))
        for field, value in (("runtime", "0"*32), ("nonce", payload["nonce"]), ("expires", time.time()-1)):
            with self.assertRaises(ValueError):
                await r.exchange(KEY, life.signed(KEY, dict(close, **{field: value})))
        activate = request(r, "activate")
        for field, value in (("slot", r.ids[1]), ("until", r.deadline)):
            with self.assertRaises(ValueError):
                await r.exchange(KEY, life.signed(KEY, dict(activate, **{field: value})))
        self.assertFalse(self.events)
        await self.command(r, "close")

    async def test_incomplete_worker_cannot_advance(self):
        r = resident(template())
        for action in ("deliver", "warm", "activate"):
            await self.command(r, action)
        self.status = "running"
        owner = r.backend.owner
        with self.assertRaises(ValueError):
            await self.command(r, "activate")
        self.assertEqual(len(self.owners), 1)
        self.assertTrue(r.failed and owner.snapshot()["closed"])
        with self.assertRaises(ValueError):
            await self.command(r, "activate")

    async def test_failed_worker_exit_is_neither_acknowledged_nor_retried(self):
        r = resident(template())
        for action in ("deliver", "warm", "activate"):
            await self.command(r, action)
        owner = r.backend.owner
        exit_context = r.context.__aexit__
        with patch.object(r.context, "__aexit__", side_effect=TimeoutError) as leave:
            with self.assertRaises(TimeoutError):
                await self.command(r, "close")
            with self.assertRaises(ValueError):
                await self.command(r, "close")
            await r.close()
            leave.assert_awaited_once()
            self.assertTrue(r.uncertain and r.failed and not r.closed)
            self.assertFalse(owner.snapshot()["closed"])
        # Release only the test double; the real watchdog terminates the process.
        await exit_context(None, None, None)
        owner.close()

    async def test_real_journal_thread_has_exited_before_owner_close(self):
        from .journal import Journal, initialize

        config = template()
        slot = config["slots"][0]
        plan = Plan(**slot["plan"])
        path = Path(self.enterContext(TemporaryDirectory())) / "jobs.sqlite"
        slot["journal_id"] = initialize(path, (plan,), slot["grants"])
        queue = Journal(path, slot["journal_id"], (plan,), slot["grants"], self.fail, self.fail)
        workers = []
        work = queue._work

        def track():
            workers.append(threading.current_thread())
            work()

        @asynccontextmanager
        async def lifespan(app):
            with queue.serve():
                yield

        queue._work = track
        self.build.side_effect = None
        self.build.return_value = SimpleNamespace(state=SimpleNamespace(journal=queue),
                                                  router=SimpleNamespace(lifespan_context=lifespan))
        r = resident(config)
        self.addAsyncCleanup(r.close)
        for action in ("deliver", "warm", "activate"):
            await self.command(r, action)
        owner = r.backend.owner
        release = owner.close

        def checked_release():
            self.assertTrue(queue.stop.is_set())
            self.assertEqual(len(workers), 1)
            self.assertFalse(workers[0].is_alive())
            release()

        with patch.object(owner, "close", checked_release):
            await self.command(r, "close")
        self.assertTrue(r.closed and not r.uncertain)

    async def test_missing_stop_or_active_portion_prevents_release(self):
        for busy in (False, True):
            r = resident(template())
            for action in ("deliver", "warm", "activate"):
                await self.command(r, action)
            owner = r.backend.owner
            with (patch.object(r.active.state.journal.stop, "is_set", return_value=busy),
                  patch.object(owner, "snapshot", return_value=dict(active=busy, closed=False)),
                  patch.object(owner, "close") as release):
                with self.assertRaises(ValueError):
                    await self.command(r, "close")
                await r.close()
                release.assert_not_called()
                self.assertIs(r.backend.owner, owner)
                self.assertTrue(r.uncertain and not r.closed)
            owner.close()

    async def test_late_join_cannot_turn_timeout_into_close_ack(self):
        r = resident(template())
        for action in ("deliver", "warm", "activate"):
            await self.command(r, action)
        owner = r.backend.owner
        leave = r.context.__aexit__
        payload = request(r, "close")
        clock = time.time()

        async def late_join(*args):
            nonlocal clock
            await leave(*args)
            clock = payload["expires"] + 1

        with (patch.object(r.context, "__aexit__", late_join),
              patch.object(life.time, "time", lambda: clock),
              patch.object(owner, "close") as release):
            with self.assertRaises(ValueError):
                await r.exchange(KEY, life.signed(KEY, payload))
            self.assertTrue(r.failed and r.uncertain and not r.closed)
            await r.close()
            release.assert_not_called()
        owner.close()

    async def test_owner_refusal_never_loses_reference_or_retries(self):
        r = resident(template())
        for action in ("deliver", "warm", "activate"):
            await self.command(r, action)
        owner = r.backend.owner
        with patch.object(owner, "close", side_effect=ValueError) as release:
            with self.assertRaises(ValueError):
                await self.command(r, "close")
            await r.close()
            release.assert_called_once_with()
        self.assertIs(r.backend.owner, owner)
        self.assertTrue(r.uncertain and not r.closed)
        owner.close()

    async def test_timeout_is_terminal_even_if_sync_warm_returns(self):
        r = resident(template())
        await self.command(r, "deliver")
        warm = r.backend.warm
        clock = time.time()
        payload = request(r, "warm")

        def late():
            nonlocal clock
            clock = payload["expires"] + 1
            return warm()

        with patch.object(r.backend, "warm", late), patch.object(life.time, "time", lambda: clock):
            with self.assertRaises(ValueError):
                await r.exchange(KEY, life.signed(KEY, payload))
        self.assertTrue(r.failed and r.uncertain and not r.closed)
        self.assertFalse(r.backend.owner.snapshot()["closed"])
        with self.assertRaises(ValueError):
            await self.command(r, "warm")
        r.backend.owner.close()


class ModelsPhysicalTests(unittest.TestCase):
    """Physical /models containment: temp tree only, no models read."""

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.models = self.root / "models"
        wd = self.models / "vit"
        wd.mkdir(parents=True)
        (wd / "model.safetensors").write_bytes(b"w")
        (wd / "config.json").write_text("{}")
        (wd / "selected_tags.csv").write_text("name,category\nbow,0\n")
        (self.models / "person.pt").write_bytes(b"y")
        self.settings = dict(
            wd_models={"vit": "/models/vit"},
            yolo_models={"person.pt": "/models/person.pt"}, device="cuda")

    def _symlink(self, link, target):
        try:
            link.symlink_to(target)
        except OSError:
            self.skipTest("no symlink privilege on this host")

    def test_valid_tree_passes(self):
        cuda._check_models_physical(self.settings, str(self.models))

    def test_walk_error_refused(self):
        # os.walk swallows listing errors by default; the physical check
        # must refuse instead of partially passing an unlistable tree.
        def fake_walk(top, onerror=None, **kwargs):
            if onerror is not None:
                onerror(OSError("injected walk failure"))
            yield (str(top), [], [])

        with patch.object(cuda_service.os, "walk", fake_walk):
            with self.assertRaisesRegex(ValueError, "cannot list models tree"):
                cuda._check_models_physical(self.settings, str(self.models))

    def test_missing_settings_path_refused(self):
        settings = dict(self.settings, wd_models={"vit": "/models/absent"})
        with self.assertRaises(ValueError):
            cuda._check_models_physical(settings, str(self.models))

    def test_symlink_component_refused(self):
        outside = self.root / "outside"
        (outside / "wd").mkdir(parents=True)
        self._symlink(self.models / "link", outside)
        settings = dict(self.settings, wd_models={"vit": "/models/link/wd"})
        with self.assertRaises(ValueError):
            cuda._check_models_physical(settings, str(self.models))

    def test_nested_metadata_symlink_refused(self):
        outside = self.root / "outside.txt"
        outside.write_text("outside\n", encoding="utf-8")
        (self.models / "vit" / "config.json").unlink()
        self._symlink(self.models / "vit" / "config.json", outside)
        with self.assertRaises(ValueError):
            cuda._check_models_physical(self.settings, str(self.models))

    def test_symlink_model_file_refused(self):
        (self.models / "person.pt").unlink()
        self._symlink(self.models / "person.pt",
                      self.models / "vit" / "model.safetensors")
        with self.assertRaises(ValueError):
            cuda._check_models_physical(self.settings, str(self.models))


class SeriesConfigReadTests(unittest.TestCase):
    """Safe series.json read: verified fd only, synthetic config only."""

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "series.json"
        self.path.write_text(json.dumps(
            {"role": "prepare", "control_key": "00" * 32}), encoding="utf-8")
        info = self.path.stat()
        self.uid, self.gid = info.st_uid, info.st_gid
        self.mode = stat.S_IMODE(info.st_mode)

    def read(self, path=None, **overrides):
        kwargs = dict(expected_uid=self.uid, expected_gid=self.gid,
                      expected_mode=self.mode)
        kwargs.update(overrides)
        return life._read_series_config(str(path or self.path), **kwargs)

    def test_correct_read(self):
        self.assertEqual(self.read()["role"], "prepare")

    def test_wrong_owner_gid_mode_refused(self):
        wrong_mode = 0o400 if self.mode != 0o400 else 0o600
        for overrides in (dict(expected_uid=self.uid + 1),
                          dict(expected_gid=self.gid + 1),
                          dict(expected_mode=wrong_mode)):
            with self.subTest(**overrides):
                with self.assertRaises(ValueError):
                    self.read(**overrides)

    def test_symlink_refused(self):
        link = self.root / "series-link.json"
        try:
            link.symlink_to(self.path)
        except OSError:
            self.skipTest("no symlink privilege on this host")
        with self.assertRaises(ValueError):
            self.read(path=link)

    def test_directory_and_duplicate_keys_refused(self):
        with self.assertRaises(ValueError):
            self.read(path=self.root)
        self.path.write_text('{"role": "prepare", "role": "search"}',
                              encoding="utf-8")
        with self.assertRaises(ValueError):
            self.read()

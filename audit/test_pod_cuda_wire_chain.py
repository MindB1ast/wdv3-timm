"""In-process linux-cuda-v1 control wire. Only disposable files and model doubles."""
import asyncio
import hashlib
import io
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
import stat
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
import zlib

from manager.pod_client import Session
from manager.pod_transport import SSHTransport
from wdv3_server import cuda_service, lifecycle, lifecycle_cuda as cuda, runtime
from wdv3_server.contract import Plan, digest
from wdv3_server.manifest import Memory, Original
from wdv3_server.receipts import Environment
from wdv3_server.test_cuda_service import CSV, WD_CONFIG
from wdv3_server.test_lifecycle_cuda import KEY, FakeWriter, template
from . import pod_deploy_cuda as deploy, pod_deploy_cuda_relay as host
from .pod_session import Portion, Series
from .test_pod_deploy_cuda_host import approved, container


class HostPath(type(Path())):
    """Linux UID/mode and Unix listener metadata on the isolated test tree."""
    def lstat(self):
        info = super().lstat()
        mode = stat.S_IFMT(info.st_mode) | (0o700 if stat.S_ISDIR(info.st_mode) else 0o400)
        return SimpleNamespace(st_mode=mode, st_uid=10001, st_gid=10001)

    def is_socket(self):
        return self.name == "resident.sock"


def calculators(spec, settings, interrupt, hooks, *, resident):
    """No model loading. Run the real slot, owner, queue, PNG and archive paths."""
    def calculate(store, image, memory_check):
        frame = dict(full_image=dict(decisions=[]), detectors={})
        return dict(caption="fixture", raw=dict(frames=[frame]), result=dict(frame, decisions=[]))

    wd = dict(identity=dict(weights_sha256=hashlib.sha256(b"fixture").hexdigest()))
    calc = SimpleNamespace(inference=dict(wd=wd), categories={0: ["bow"]}, counters={},
                           wd=None, calculate=calculate, close=lambda: None)
    resident.begin_portion([calc], role=spec.plan.role, device=settings["device"])
    return [calc]


class WireChain(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal
        try:
            LowRamMonitor().preflight()
        except LowRamRefusal:
            self.skipTest("768 MiB reserve unavailable")

        self.tmp = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root, self.control, self.secrets = (self.tmp / n for n in ("etc", "control", "secrets"))
        for folder in (self.root, self.control, self.secrets, self.tmp / "state"):
            folder.mkdir(mode=0o700)
        self.env = Environment("pod", "example ssh-ed25519 AAAA", 8189, "a"*32, digest("volume"))
        self.endpoint = SSHTransport("example", "pod", 22, 8189, self.tmp/"data", self.tmp/"hosts", "unused")
        self.endpoint.known_hosts.write_text(self.env.host_pin, "ascii")
        self.endpoint.identity.write_bytes(b"fixture-data")
        identity = self.tmp / "identity"
        identity.write_bytes(b"fixture-control")
        self.approved, self.inspect = approved("tag"), container("tag")
        self.commands, self.requests, self.replies = [], [], []
        self.drop = None
        self.server = None

        self.enterContext(patch.object(host, "Path", HostPath))
        owners = {}

        def metadata(info, mode):
            uid, gid = owners.get(info.st_ino, (0, 0))
            return SimpleNamespace(st_mode=stat.S_IFMT(info.st_mode) | mode, st_uid=uid, st_gid=gid)

        def chown(fd, uid, gid):
            owners[os.fstat(fd).st_ino] = uid, gid

        self.enterContext(patch.object(host, "os", SimpleNamespace(
            lstat=lambda p: metadata(os.lstat(p), 0o700), fstat=lambda fd: metadata(os.fstat(fd), 0o400),
            open=os.open, O_RDONLY=os.O_RDONLY, O_NOFOLLOW=getattr(os, "O_NOFOLLOW", 0),
            fdopen=os.fdopen, close=os.close, fchmod=lambda *_: None, fchown=chown, fsync=os.fsync)))
        self.enterContext(patch.object(host, "_run", self.docker))
        self.enterContext(patch.object(host, "listener", lambda pid: self.assertEqual(pid, 42)))
        self.enterContext(patch.object(host, "socket", SimpleNamespace(
            AF_UNIX=1, SOL_SOCKET=1, SO_PEERCRED=17, socket=self.unix)))
        self.enterContext(patch.object(runtime, "observe_environment", return_value=self.env))
        self.enterContext(patch.object(lifecycle, "memory_limit", return_value=self.approved["memory"]))
        self.enterContext(patch.object(cuda_service, "available_memory", return_value=Memory(1536 << 20, 2 << 30)))
        self.enterContext(patch.object(cuda, "shutil", SimpleNamespace(
            disk_usage=lambda _: SimpleNamespace(free=2 << 30))))
        self.enterContext(patch.object(cuda, "MODELS_ROOT", self.tmp/"models"))
        self.enterContext(patch.object(cuda_service, "Path", self.mounted))

        config = template("tag")
        self.binding = config.pop("binding")
        self.end = config["deadline"]
        slots, limits = config["slots"], config["limits"]
        limits.update(image=self.approved["image"], memory=self.approved["memory"],
                      host_sha256=digest(self.approved), node=self.env.node, environment=self.env.commitment)
        self.images = {}
        parts = self.init_slots(slots, limits)
        resources = cuda.resources_pin("tag", slots, limits)
        ids = [lifecycle.slot_id(p.plan, p.session.journal_id) for p in parts]
        self.manifest = cuda.launch_manifest("tag", limits, resources, digest(ids), hashlib.sha256(KEY).hexdigest())
        budget = deploy.WIRE * (len(parts) + 3)
        self.series = Series(digest("campaign"), parts, limits["image"], resources, budget, budget,
                             30, 30, limits["disk"], limits["ram"], launch_sha256=digest(self.manifest))
        self.store("cuda-approved.json", self.approved)
        code = {m.__name__.split(".")[-1]: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                for m in (lifecycle, cuda, cuda_service)}
        self.image = dict(image=self.approved["image"], code=code)
        self.store("cuda-image.json", self.image)
        self.store("cuda-series-template.json", config)
        self.store("cuda-launch.json", self.manifest)
        self.adapter = deploy.LinuxCuda(identity=identity, control_key=KEY, environment=self.env,
                                        approved=self.approved, limits=limits, slots=slots, manifest=self.manifest)
        self.enterContext(patch.object(asyncio, "create_subprocess_exec", self.ssh))
        self.enterContext(patch.object(deploy, "_require_relay", return_value=None))
        self.addAsyncCleanup(self.shutdown)

    def mounted(self, path):
        value = Path(path).as_posix()
        for prefix in ("/state", "/models"):
            if value == prefix or value.startswith(prefix + "/"):
                return self.tmp / value[1:]
        return Path(path)

    def store(self, name, data):
        (self.root / name).write_bytes(json.dumps(data, allow_nan=False).encode())

    def init_slots(self, slots, limits):
        from PIL import Image
        model = self.tmp / "models" / "vit"
        model.mkdir(parents=True)
        (model/"selected_tags.csv").write_bytes(CSV)
        (model/"config.json").write_text(json.dumps(WD_CONFIG), "ascii")
        (model/"model.safetensors").write_bytes(b"fixture")
        settings = dict(device="cuda", wd_models={"vit": model}, yolo_models={})
        versions = cuda_service._version_pin(settings, Memory(**slots[0]["workspace"]))
        parts = []
        for i, raw in enumerate(slots):
            with Image.new("RGB", (1, 1), (i, 1, 2)) as image, io.BytesIO() as buf:
                image.save(buf, "PNG")
                png = buf.getvalue()
            entry = Original(raw["entries"][0]["ref"], hashlib.sha256(png).hexdigest(), len(png), "png", 1, 1)
            self.images[entry.ref] = png
            plan = replace(Plan(**raw["plan"]), inputs=(entry.commitment,), versions_sha256=versions,
                           vocabulary_sha256=hashlib.sha256(CSV).hexdigest())
            raw["settings"]["wd_models"] = {"vit": "/models/vit"}
            raw.update(plan=asdict(plan), entries=[asdict(entry)], directory=f"/state/{plan.sha256}/export")
            raw["grants"]["plans"] = [plan.sha256]
            init = {k: v for k, v in raw.items() if k not in ("token", "journal_id")}
            jid = cuda_service.init_journal(init, self.tmp/"state"/plan.sha256/"jobs.sqlite")
            raw["journal_id"] = jid
            session = Session(plan.protocol, self.env.node, plan.session_id, plan.generation, jid,
                              "tag", 600, 60, limits["untils"][i])
            parts.append(Portion(session, plan, f"{i+1:032x}", archive_bytes=65536))
        return tuple(parts)

    def docker(self, argv):
        op = argv[2]
        self.commands.append(op)
        if op == "volume":
            return json.dumps([dict(Name="wdv3-state-tag", Driver="local", Options=None)]).encode()
        if op == "container":
            return json.dumps([self.inspect]).encode()
        self.assertEqual(op, "run")
        self.assertIsNone(self.server, "second Docker launch")
        config = json.loads((self.secrets/"series.json").read_bytes())
        self.key = bytes.fromhex(config["control_key"])
        self.server = lifecycle.Resident(cuda.CudaInference(config), config["binding"], config["deadline"])
        return self.inspect["Id"].encode()

    async def shutdown(self):
        if self.server is not None:
            await self.server.close()

    def unix(self, family):
        self.assertEqual(family, host.socket.AF_UNIX)
        channel = MagicMock()
        channel.__enter__.return_value = channel
        channel.getsockopt.return_value = struct.pack("3i", 42, 10001, 10001)

        def sendall(line):
            self.assertEqual(line, self.requests[-1])
            writer = FakeWriter()
            task = asyncio.run_coroutine_threadsafe(self.server.exchange(self.key, line, writer), self.loop)
            task.result(timeout=10)
            ack, = writer.sent
            channel.makefile.return_value = io.BytesIO(ack)

        channel.sendall.side_effect = sendall
        return channel

    async def transport(self, line):
        self.loop = asyncio.get_running_loop()
        self.requests.append(line)
        output = await asyncio.to_thread(host.relay, line, root=str(self.root),
                                         secrets=str(self.secrets), control=str(self.control))
        proof, ack = output.splitlines(keepends=True)
        self.replies.append((proof, ack))
        if self.drop == len(self.requests):
            raise TimeoutError("lost relay ACK")
        return output

    async def ssh(self, *cmd, **kwargs):
        self.assertEqual((cmd[0], cmd[-1]), ("ssh", "wdv3-cuda-v1"))
        reader = asyncio.StreamReader()
        buf = io.BytesIO()

        async def drain():
            reader.feed_data(await self.transport(buf.getvalue()))
            reader.feed_eof()

        return SimpleNamespace(stdin=SimpleNamespace(write=buf.write, drain=drain, close=buf.close),
                               stdout=reader, returncode=0, wait=AsyncMock(return_value=0))

    async def launch(self):
        return await self.adapter.launch(self.series, self.binding, self.endpoint, self.end)

    async def finish_slot(self, part):
        queue = self.server.active.state.journal
        self.assertEqual(queue.identity[0], part.session.journal_id)
        ref, = queue.staging.entries
        (queue.staging.path / ref).write_bytes(self.images[ref])
        job = queue.submit(part.ref, part.plan.request(part.session.journal_id))["job_id"]
        async with asyncio.timeout(5):
            while (state := queue.read(job)["state"]) in ("queued", "running"):
                await asyncio.sleep(.01)
        self.assertEqual(state, "completed")

    async def test_two_tag_slots(self):
        from wdv3_server import inference_core
        self.enterContext(patch.object(inference_core, "calculators", calculators))
        proof = await self.launch()
        self.assertTrue(proof["launched"])
        token = proof["runtime"]
        self.assertEqual(await self.adapter.warm(token, self.end), token)
        owner = self.server.backend.owner
        for part in self.series.portions:
            self.assertEqual(await self.adapter.activate(token, part, self.end), token)
            self.assertIs(self.server.backend.owner, owner)
            await self.finish_slot(part)
        self.assertEqual(await self.adapter.close(token, self.end), token)
        self.assertTrue(owner.snapshot()["closed"] and self.adapter.closed and self.server.closed)
        self.assertEqual(owner.snapshot()["totals"]["portions"], 2)
        self.assertEqual(self.commands.count("run"), 1)
        self.assertEqual(self.commands.count("container"), 11)
        actions = ["deliver", "warm", "activate", "activate", "close"]
        for i, (action, line, reply) in enumerate(zip(actions, self.requests, self.replies, strict=True)):
            request = lifecycle.verified(KEY, line)
            evidence, ack = reply
            self.assertEqual((request["sequence"], request["action"]), (i, action))
            self.assertEqual(json.loads(evidence), dict(self.adapter.host, launched=i == 0))
            self.assertEqual(lifecycle.verified(KEY, ack)["request"], digest(request))

    async def http(self, bearer, method, path, status=200, body=b"", headers=None):
        fields = {"Authorization": "Bearer " + bearer, "Content-Length": str(len(body)), **(headers or {})}
        scope = dict(type="http", asgi=dict(version="3.0", spec_version="2.4"), http_version="1.1",
                     method=method, scheme="http", path=path, raw_path=path.encode(), query_string=b"",
                     root_path="", client=("127.0.0.1", 12345), server=("127.0.0.1", 8189),
                     headers=[(k.lower().encode(), v.encode()) for k, v in fields.items()])
        sent = False
        messages = []

        async def receive():
            nonlocal sent
            if sent:
                await asyncio.Event().wait()  # stay connected during streaming
            sent = True
            return dict(type="http.request", body=body, more_body=False)

        async def send(message):
            messages.append(message)

        async with asyncio.timeout(5):
            await self.server.http(scope, receive, send)
        start, *chunks = messages
        self.assertEqual((start["type"], start["status"]), ("http.response.start", status), path)
        self.assertTrue(chunks and all(c["type"] == "http.response.body" for c in chunks))
        self.assertFalse(chunks[-1].get("more_body", False))
        return b"".join(c.get("body", b"") for c in chunks)

    async def archive_http(self, bearer, part, slot, job):
        from wdv3_server.archive_stream import PodRecords, V2
        from wdv3_server.inference import Inference
        from wdv3_server.inference_export import FRAME

        path = "/v1/jobs/" + job
        envelope = json.loads(await self.http(bearer, "GET", path + "/result"))
        link = envelope["result"]
        plan = part.plan.sha256
        self.assertEqual(envelope, dict(job_id=job, plan_sha256=plan, result=link))
        headers = {"X-Plan-SHA256": plan, "X-Journal-Id": part.session.journal_id,
                   "X-Archive-SHA256": link["sha256"], "X-Archive-Offset": "0"}
        wire = io.BytesIO(await self.http(bearer, "GET", path + "/archive", headers=headers))
        target = self.tmp / (plan + ".jsonl")
        with target.open("xb") as out:
            while frame := wire.read(FRAME.size):
                offset, size, packed, checksum = FRAME.unpack(frame)
                self.assertEqual(offset, out.tell())
                block = zlib.decompress(wire.read(packed))
                self.assertEqual((len(block), hashlib.sha256(block).digest()), (size, checksum))
                out.write(block)
        raw = target.read_bytes()
        self.assertEqual(link, dict(archive=plan, schema=V2, size=len(raw),
                                    sha256=hashlib.sha256(raw).hexdigest()))
        spec = Inference(part.plan, tuple(Original(**e) for e in slot["entries"]), tuple(slot["profiles"]))
        records = PodRecords(target, spec, link["sha256"], link["size"], lambda n: self.assertLess(n, 16 << 20))
        header, row, tail = records.records()
        self.assertEqual((header["schema"], row["caption"], tail["end"]), (V2, "fixture", plan))

    async def test_two_tag_slots_asgi(self):
        from wdv3_server import inference_core
        from wdv3_server.archive_stream import COUNTERS

        calls = []

        def counted(spec, *args, **kwargs):
            calc, = calculators(spec, *args, **kwargs)
            calculate = calc.calculate
            calc.counters.update(dict.fromkeys(COUNTERS, 0))

            def forward(*inputs):
                calls.append(spec.plan.sha256)
                calc.counters["wd_inference"] += 1
                return dict(calculate(*inputs), stages=[dict(stage="wd_full", status="computed")])

            calc.calculate = forward
            return [calc]

        self.enterContext(patch.object(inference_core, "calculators", counted))
        runtime_id = (await self.launch())["runtime"]
        await self.adapter.warm(runtime_id, self.end)
        slots = json.loads((self.root / "cuda-series-template.json").read_bytes())["slots"]
        jobs = []
        for i, (part, slot) in enumerate(zip(self.series.portions, slots, strict=True)):
            self.assertEqual(await self.adapter.activate(runtime_id, part, self.end), runtime_id)
            bearer, foreign = slot["token"], slots[1-i]["token"]
            await self.http(foreign, "GET", "/v1/health", 401)
            if jobs:
                await self.http(foreign, "GET", f"/v1/jobs/{jobs[0]}/result", 401)
                await self.http(bearer, "GET", f"/v1/jobs/{jobs[0]}/result", 404)
            health = json.loads(await self.http(bearer, "GET", "/v1/health"))
            self.assertEqual(health["journal_id"], part.session.journal_id)
            ref = slot["entries"][0]["ref"]
            await self.http(bearer, "PUT", "/v1/inputs/" + ref, 204, self.images[ref],
                            {"X-Plan-SHA256": part.plan.sha256, "Content-Type": "application/octet-stream"})
            body = json.dumps(part.plan.request(part.session.journal_id)).encode()
            headers = {"Idempotency-Key": part.ref, "Content-Type": "application/json"}
            for attempt in range(2):
                ack = json.loads(await self.http(bearer, "POST", "/v1/jobs", body=body, headers=headers))
                if attempt == 0:
                    self.assertNotIn(ack["job_id"], jobs)
                    jobs.append(ack["job_id"])
                self.assertEqual(ack["job_id"], jobs[-1])
            async with asyncio.timeout(5):
                while True:
                    state = json.loads(await self.http(bearer, "GET", "/v1/jobs/" + jobs[-1]))
                    if state["state"] not in ("queued", "running"):
                        break
                    await asyncio.sleep(.01)
            self.assertEqual(state, dict(job_id=jobs[-1], state="completed", completed=1, total=1))
            await self.archive_http(bearer, part, slot, jobs[-1])
        self.assertEqual(await self.adapter.close(runtime_id, self.end), runtime_id)
        await self.http(bearer, "GET", f"/v1/jobs/{jobs[-1]}/result", 503)
        self.assertEqual(calls, [p.plan.sha256 for p in self.series.portions])
        self.assertEqual(self.commands.count("run"), 1)

    async def test_lost_deliver_ack_cannot_relaunch(self):
        self.drop = 1
        with self.assertRaisesRegex(TimeoutError, "lost relay ACK"):
            await self.launch()
        self.assertEqual(self.server.sequence, 1)
        self.assertTrue(self.adapter.uncertain)
        with self.assertRaises(ValueError):
            await self.launch()
        self.assertEqual(len(self.requests), 1)
        # Even with an empty secrets mount the persistent host marker forbids replay.
        (self.secrets/"series.json").unlink()
        with self.assertRaises(FileExistsError):
            await self.transport(self.requests[0])
        self.assertEqual(self.commands.count("run"), 1)

    async def test_wrong_launch_pin_before_docker(self):
        self.store("cuda-launch.json", dict(self.manifest, slots=digest("wrong")))
        with self.assertRaises(ValueError):
            await self.launch()
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.commands, [])
        self.assertTrue(self.adapter.uncertain)

    async def test_image_pins_before_docker(self):
        self.store("cuda-image.json", dict(self.image, image=digest("wrong")))
        with self.assertRaises(ValueError):
            await self.launch()
        line, = self.requests
        lifecycle.verified(KEY, line)
        for module in self.image["code"]:
            with self.subTest(module=module):
                code = dict(self.image["code"], **{module: digest("wrong")})
                self.store("cuda-image.json", dict(self.image, code=code))
                with self.assertRaises(ValueError):
                    await self.transport(line)
        self.assertEqual(self.commands, [])

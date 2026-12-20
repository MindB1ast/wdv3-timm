"""Disposable single-process ASGI run. No Docker, SSH, network, GPU or provider."""
import asyncio
import hashlib
import io
import json
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from manager.pod_transport import SSHTransport
from wdv3_server import lifecycle as life
from wdv3_server.contract import PROTOCOL, Plan, digest
from wdv3_server.manifest import LIMITS, Memory, Original, schedule
from wdv3_server.receipts import Environment, Preparation, verify
from . import pod_deploy_host as host
from .pod_deploy import LinuxPrepare, WIRE


class HostTest(unittest.TestCase):
    def test_pinned_start_and_no_shell(self):
        key = b"c"*32
        deadline = int(time.time()) + 120
        approved = dict(profile="linux-rootful-v1", key=hashlib.sha256(key).hexdigest(),
                        image=digest("image"), memory=2**31, node=digest("node"), environment=digest("env"),
                        resources=digest("resources"), slots=digest("slots"), deadline=deadline)
        rental = dict(instance_id="fixture", session="a"*32, generation=1, deadline=deadline+150)
        config = dict(role="prepare", deadline=deadline, control_key=key.hex())
        request = dict(approved, action="deliver", sequence=0, launch=digest(approved),
                       rental=rental, binding=digest(rental), expires=time.time()+40)
        _, mac = json.loads(life.signed(key, request))
        cid = digest("container")
        volume = [dict(Name=host.VOLUME, Driver="local", Options=None)]
        with patch.object(Path, "read_bytes", side_effect=[json.dumps(approved), json.dumps(config)]*2), \
                patch.object(Path, "iterdir", return_value=[]), patch.object(Path, "touch") as marker, \
                patch.object(Path, "is_socket", return_value=True), patch.object(host, "listener"), \
                patch.object(host, "inspect", return_value=dict(Id=cid, State=dict(Pid=42))), \
                patch.object(host, "install_config") as install, \
                patch.object(host, "docker", side_effect=[json.dumps(volume), cid.encode()]) as docker:
            with self.assertRaises(ValueError):
                host.launch(dict(request, image=digest("other")), mac)
            docker.assert_not_called()
            self.assertEqual(host.launch(request, mac), cid)
            marker.assert_called_once_with(mode=0o600, exist_ok=False)
            install.assert_called_once_with(dict(config, binding=rental))
            args = docker.call_args.args
            self.assertIn("--pull=never", args)
            self.assertIn("--security-opt=no-new-privileges", args)
            self.assertEqual(args[-3:], ("sha256:"+approved["image"], "-m", "wdv3_server.lifecycle"))

    def test_running_image_peer_and_limits(self):
        image = digest("approved")
        flags = dict(NetworkMode="host", CgroupnsMode="private", PidMode="", ReadonlyRootfs=True,
                     Privileged=False, PortBindings={}, CapAdd=[], Devices=[], DeviceRequests=[], Runtime="runc",
                     RestartPolicy={"Name": "no"}, CapDrop=["ALL"], Memory=2**31,
                     SecurityOpt=["no-new-privileges"])
        obj = dict(State=dict(Running=True, Paused=False, Restarting=False, Pid=42, StartedAt="now"),
                   HostConfig=flags, Config=dict(User="10001:10001", Image="sha256:"+image),
                   Path="python", Args=["-m", "wdv3_server.lifecycle"], Image="sha256:"+image, Id=digest(42),
                   Mounts=[dict(Destination="/state", RW=True, Type="volume", Name=host.VOLUME, Driver="local"),
                           dict(Destination="/control", RW=True, Type="bind", Source=host.CONTROL),
                           dict(Destination="/run/secrets", RW=False, Type="bind", Source=host.SECRETS)])
        request = dict(image=image, memory=2**31)
        with patch.object(host, "listener") as listener:
            peer = (42, 10001, 10001)
            self.assertEqual(host.evidence(obj, peer, request)["image_sha256"], image)
            listener.assert_called_once_with(42)
            for container, remote in ((dict(obj, Image="sha256:"+digest("other")), peer),
                                      (obj, (43, 10001, 10001)),
                                      (dict(obj, HostConfig=dict(flags, Memory=0)), peer),
                                      (dict(obj, HostConfig=dict(flags, SecurityOpt=[])), peer),
                                      (dict(obj, Mounts=obj["Mounts"][:2]+[dict(obj["Mounts"][2], Source="/tmp")]), peer),
                                      (dict(obj, Mounts=obj["Mounts"][:2]+[dict(obj["Mounts"][2], Type="volume")]), peer),
                                      (dict(obj, Mounts=obj["Mounts"] + [dict(Destination="/socket")]), peer)):
                with self.assertRaises(ValueError):
                    host.evidence(container, remote, request)

    def test_reject_forged_control_and_unknown_cgroup(self):
        line = life.signed(b"x"*32, {"action": "deliver"})
        with self.assertRaises(ValueError):
            life.verified(b"y"*32, line)
        with patch.object(Path, "read_text", side_effect=["0::/", "max"]), self.assertRaises(ValueError):
            life.memory_limit()


class PrepareTest(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        from wdv3_server.runtime import runtime_challenge

        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        for name in ("control", "data"):
            (root / name).write_text(name)
        (root / "hosts").write_text("fixture ssh-ed25519 AAAA")
        self.endpoint = SSHTransport("fixture", "operator", 22, 8189, root/"data", root/"hosts", "unused")
        self.env = Environment("operator", (root/"hosts").read_text(), 8189, "a"*32, "b"*64)
        self.control = b"c"*32
        self.memory = 2 << 30
        self.enterContext(patch("wdv3_server.runtime.observe_environment", return_value=self.env))
        self.enterContext(patch("wdv3_server.runtime.available", return_value=Memory(1536 << 20, 0)))
        self.enterContext(patch.object(life, "memory_limit", return_value=self.memory))
        self.deadline = int(time.time()) + 120
        self.binding = dict(instance_id="fixture", generation=1, session="d"*32, deadline=self.deadline+150)
        self.specs, self.parts, slots, self.png = [], [], [], {}
        counts = (128, 128, 41) if self._testMethodName == "test_three_real_queues_and_receipts" else (1,)
        for index, count in enumerate(counts):
            entries = []
            for n in range(index*128, index*128+count):
                with Image.new("RGB", (1, 1), (n % 256, n // 256, 1)) as image, io.BytesIO() as raw:
                    image.save(raw, "PNG")
                    data = raw.getvalue()
                ref = f"{n:032x}"
                self.png[ref] = data
                entries.append(Original(ref, hashlib.sha256(data).hexdigest(), len(data), "png", 1, 1))
            entries = tuple(entries)
            challenge = runtime_challenge(f"{index:032x}", self.env, digest("isolation"))
            plan = Plan(PROTOCOL, f"{index:032x}", 1, "prepare", "unassigned", None,
                        tuple(e.commitment for e in entries), schedule(entries), digest("none"),
                        LIMITS, challenge.commitment, digest("labels"))
            self.specs.append(Preparation(plan, entries, challenge))
            config = dict(plans=[asdict(plan)], entries=list(map(asdict, entries)), challenge=asdict(challenge),
                          ssh_user=self.env.ssh_user, host_pin=self.env.host_pin, isolated=True,
                          isolation_sha256=challenge.isolation_sha256, cdn_pins={},
                          grants=dict(protocol=PROTOCOL, session_id=plan.session_id, generation=1,
                                      role="prepare", plans=[plan.sha256]))
            jid = f"{index:032x}"
            if len(counts) > 1:
                from wdv3_server.__main__ import _prepare

                with redirect_stdout(io.StringIO()) as out:
                    _prepare(config, root / plan.sha256 / "jobs.sqlite", (plan,), challenge, True)
                jid = out.getvalue().strip()
            slots.append(dict(config, journal_id=jid, token=digest(["token", index]), mac_key=digest(["mac", index])))
            session = SimpleNamespace(role="prepare", node=self.env.node, journal_id=jid, deadline=self.deadline)
            self.parts.append(SimpleNamespace(plan=plan, session=session))
        self.resident = life.Resident(life.Prepare(root, slots), self.binding, self.deadline)
        self.series = SimpleNamespace(portions=self.parts, image_sha256=digest("image"),
            resources_sha256=life.resources_pin(self.env.commitment, challenge.code_sha256,
                                                challenge.versions_sha256, self.memory),
            ram_bytes=1 << 30, disk_bytes=1 << 20, install_bytes=(2+len(counts))*WIRE,
            setup_download=(2+len(counts))*WIRE)
        self.adapter = LinuxPrepare(identity=root/"control", control_key=self.control,
                                    memory=self.memory, environment=self.env)
        self.adapter.exchange = self.exchange
        self.host = dict(image_sha256=self.series.image_sha256, memory=self.memory,
                         container=digest("container"), pid=42, started="instant")

    async def exchange(self, line):
        self.request = life.verified(self.control, line)
        reply = await self.resident.control(self.request)
        return json.dumps(dict(self.host, launched="launch" in self.request)).encode(), life.signed(self.control, reply)

    def test_launch_requires_independent_pin(self):
        self.series.setup_s = 30
        manifest = dict(profile="linux-rootful-v1", image=self.series.image_sha256,
                        memory=self.memory, resources=self.series.resources_sha256, node=self.env.node,
                        environment=self.env.commitment, key=hashlib.sha256(self.control).hexdigest(),
                        slots=digest(self.resident.ids), deadline=self.deadline)
        self.series.launch_sha256 = digest(manifest)
        with self.assertRaises(ValueError):
            self.adapter.check_launch(self.series)
        self.adapter.manifest = manifest
        with self.assertRaises(ValueError):
            asyncio.run(self.deliver())
        proof = asyncio.run(self.adapter.launch(self.series, self.binding, self.endpoint, self.deadline))
        self.assertTrue(proof["launched"])
        self.assertEqual(self.request["launch"], digest(manifest))

    async def deliver(self):
        return await self.adapter.deliver(self.series, self.binding, self.endpoint, self.deadline)

    def test_three_real_queues_and_receipts(self):
        asyncio.run(self.chain())

    async def chain(self):
        import httpx

        resident = self.resident
        try:
            runtime = (await self.deliver())["runtime"]
            with self.assertRaises(ValueError):
                await resident.control(self.request)
            await self.adapter.warm(runtime, self.deadline)
            with self.assertRaises(ValueError):
                await self.adapter.warm(runtime, self.deadline)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=resident.http),
                                         base_url="http://fixture.invalid", trust_env=False) as client:
                for i, part in enumerate(self.parts):
                    self.assertEqual(await self.adapter.activate(runtime, part, self.deadline), runtime)
                    slot = resident.backend.slots[i]
                    self.assertEqual((await client.get("/v1/health")).status_code, 401)
                    client.headers["Authorization"] = "Bearer " + slot["token"]
                    self.assertEqual((await client.get("/v1/health")).json()["journal_id"], part.session.journal_id)
                    for entry in self.specs[i].entries:
                        resp = await client.put("/v1/inputs/" + entry.ref, content=self.png[entry.ref],
                                                headers={"X-Plan-SHA256": part.plan.sha256})
                        self.assertEqual(resp.status_code, 204)
                    ready = await client.get("/v1/inputs/health", headers={
                        "Idempotency-Key": f"{i:032x}", "X-Input-Probe": "a"*32,
                        "X-Plan-SHA256": part.plan.sha256, "X-Journal-Id": part.session.journal_id})
                    self.assertEqual(ready.status_code, 200)
                    job = await client.post("/v1/jobs", json=part.plan.request(part.session.journal_id),
                                            headers={"Idempotency-Key": f"{i:032x}"})
                    path = "/v1/jobs/" + job.json()["job_id"]
                    async with asyncio.timeout(30):
                        while (state := (await client.get(path)).json()["state"]) in ("running", "queued"):
                            await asyncio.sleep(.02)
                    self.assertEqual(state, "completed")
                    envelope = (await client.get(path + "/result")).json()
                    frames = verify(self.specs[i], envelope["result"], bytes.fromhex(slot["mac_key"]))["frames"]
                    self.assertEqual(len(frames), (128, 128, 41)[i])
            self.assertEqual(len(self.adapter.receipts), 5)
            self.assertEqual({r["process"]["runtime"] for r in self.adapter.receipts}, {runtime})
        finally:
            await resident.close()

    def test_wrong_boot(self):
        with patch("wdv3_server.runtime.observe_environment", return_value=replace(self.env, boot_id="1"*32)):
            with self.assertRaises(ValueError):
                asyncio.run(self.deliver())
        self.assertIsNone(self.resident.active)

    def test_short_budget_and_cuda_never_reach_wire(self):
        self.series.install_bytes -= 1
        with self.assertRaises(ValueError):
            asyncio.run(self.deliver())
        self.series.install_bytes += 1
        self.parts[0].session.role = "search"
        with self.assertRaises(ValueError):
            asyncio.run(self.deliver())
        self.assertEqual(self.resident.sequence, 0)

    def test_control_cannot_reuse_data_key(self):
        self.adapter.identity.write_bytes(self.endpoint.identity.read_bytes())
        with self.assertRaises(ValueError):
            asyncio.run(self.deliver())
        self.assertEqual(self.resident.sequence, 0)

    def test_replaced_host_process_rejected(self):
        runtime = asyncio.run(self.deliver())["runtime"]
        self.host["pid"] += 1
        with self.assertRaises(ValueError):
            asyncio.run(self.adapter.warm(runtime, self.deadline))
        self.assertTrue(self.adapter.failed)

    def test_deadline(self):
        self.resident.stop_at = time.monotonic() - 1
        with self.assertRaises(ValueError):
            asyncio.run(self.deliver())
        self.assertEqual(self.resident.sequence, 0)

    def test_cgroup_mismatch(self):
        with patch.object(life, "memory_limit", return_value=self.memory // 2), self.assertRaises(ValueError):
            asyncio.run(self.deliver())

    def test_insufficient_ram(self):
        with patch("wdv3_server.runtime.available", return_value=Memory(512 << 20, 0)), self.assertRaises(ValueError):
            asyncio.run(self.deliver())

    def test_no_warm_receipt_on_decoder_failure(self):
        runtime = asyncio.run(self.deliver())["runtime"]
        with patch("wdv3_server.prepare.identity", side_effect=ValueError), self.assertRaises(ValueError):
            asyncio.run(self.adapter.warm(runtime, self.deadline))
        with self.assertRaises(ValueError):
            asyncio.run(self.adapter.activate(runtime, self.parts[0], self.deadline))
        self.assertIsNone(self.resident.active)

"""Root provisioning through the real relay, serve bootstrap and search factory."""
import asyncio
from dataclasses import asdict, replace
from hashlib import sha256
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from manager.optimizer_contract import digest as local_digest
from manager.pod_report_preview import Approval
from wdv3_server import cuda_service, lifecycle, lifecycle_cuda as cuda, report_preview as wire
from wdv3_server.contract import Plan, digest
from wdv3_server.cuda_preview import PreviewBinding
from wdv3_server.manifest import Original
from wdv3_server.test_lifecycle_cuda import KEY, template
from . import pod_deploy_cuda as deploy, pod_deploy_cuda_relay as host
from . import test_pod_cuda_wire_chain as chain
from .pod_session_preview import RemoteHandoff, RemotePreview
from .test_pod_deploy_cuda_host import approved, container


class PreviewChain(unittest.IsolatedAsyncioTestCase):
    # Reuse the disposable mounts, SSH and Linux descriptor doubles, not the
    # tag fixture's direct CudaInference constructor.
    mounted = chain.WireChain.mounted
    store = chain.WireChain.store
    init_slots = chain.WireChain.init_slots
    unix = chain.WireChain.unix
    ssh = chain.WireChain.ssh
    launch = chain.WireChain.launch

    def setUp(self):
        chain.WireChain.setUp(self)
        self.approved, self.inspect = approved("search"), container("search")
        self.image["image"] = self.approved["image"]
        self.store("cuda-approved.json", self.approved)
        self.store("cuda-image.json", self.image)
        config = self.config = template("search")
        self.binding = config.pop("binding")
        self.end = config["deadline"]
        limits = config["limits"]
        limits.update(image=self.approved["image"], memory=self.approved["memory"],
                      host_sha256=digest(self.approved), node=self.env.node, environment=self.env.commitment,
                      untils=[self.end])
        slot = config["slots"][0]
        config["slots"] = [slot]
        slot["settings"]["wd_models"] = {"vit": "/models/vit"}
        slot["entries"][0].update(width=10, height=8)
        entries = tuple(Original(**e) for e in slot["entries"])
        previous = self.series.portions[0]
        plan = replace(Plan(**slot["plan"]), inputs=tuple(e.commitment for e in entries),
                       versions_sha256=previous.plan.versions_sha256,
                       vocabulary_sha256=previous.plan.vocabulary_sha256)
        limits["search_inputs_sha256"] = digest(plan.inputs)
        slot.update(plan=asdict(plan), directory=f"/state/{plan.sha256}/export")
        slot["grants"]["plans"] = [plan.sha256]
        init = {k: v for k, v in slot.items() if k not in ("token", "journal_id")}
        jid = cuda_service.init_journal(init, self.tmp/"state"/plan.sha256/"jobs.sqlite")
        slot["journal_id"] = jid
        session = replace(previous.session, role="search", journal_id=jid, deadline=self.end)
        part = replace(previous, session=session, plan=plan, grant="grant", run="b"*32)
        frame = wire.Frame(entries[0].ref, local_digest("local-frame"), entries[0].image_sha256,
                           digest("pixels"), 10, 8, (wire.Region(digest("eye"), (1, 2, 4, 5)),))
        selection = wire.BeforeReplay(plan.sha256, plan.split_sha256, local_digest(part.run),
                                      digest("split pin"), digest("search"), (frame,))
        approval = Approval(selection, ("local-frame",), frozenset(e.image_sha256 for e in entries), "d"*32)
        self.handoff = RemoteHandoff(approval, b"p"*32, digest("private token"))
        spec = RemotePreview(sha256(approval.header()).hexdigest(), sha256(self.handoff.key).hexdigest(),
                             wire.MAX_PACKAGE, 7, 5, sha256(self.handoff.token.encode()).hexdigest())
        series = replace(self.series, portions=(part,), split=approval.split_id, preview=spec,
                         image_sha256=limits["image"])
        binding = deploy.preview_binding(series, self.handoff, config["slots"], limits, KEY)
        self.record = binding.private_record()
        config["preview_sha256"] = digest(self.record)
        pin = cuda.resources_pin("search", config["slots"], limits, preview=binding)
        manifest = cuda.launch_manifest("search", limits, pin, digest([lifecycle.slot_id(plan, jid)]),
                                        sha256(KEY).hexdigest())
        self.series = replace(series, resources_sha256=pin, launch_sha256=digest(manifest))
        self.store("cuda-preview.json", self.record)
        self.store("cuda-series-template.json", config)
        self.store("cuda-launch.json", manifest)
        self.adapter = deploy.LinuxCuda(identity=self.adapter.identity, control_key=KEY, environment=self.env,
                                        approved=self.approved, limits=limits, slots=config["slots"],
                                        manifest=manifest, handoff=self.handoff)
        self.key = KEY
        self.done = asyncio.Event()
        self.task = None

    async def transport(self, line):
        # Each SSH child has a short-lived loop; serve on the persistent test loop.
        result = asyncio.run_coroutine_threadsafe(chain.WireChain.transport(self, line), self.main)
        return await asyncio.wrap_future(result)

    def docker(self, argv):
        if argv[2] == "volume":
            self.commands.append("volume")
            return json.dumps([dict(Name="wdv3-state-search", Driver="local", Options=None)]).encode()
        if argv[2] != "run":
            return chain.WireChain.docker(self, argv)
        self.commands.append("run")
        asyncio.run_coroutine_threadsafe(self.boot(), self.main).result(timeout=10)
        return self.inspect["Id"].encode()

    async def boot(self):
        import uvicorn

        read = lifecycle._read_series_config
        linux = SimpleNamespace(**vars(host.os), getpid=lambda: 1, geteuid=lambda: 10001,
                                getegid=lambda: 10001, umask=lambda _: None)
        self.enterContext(patch.object(lifecycle, "os", linux))
        self.enterContext(patch.object(lifecycle, "threading", MagicMock()))
        self.enterContext(patch.object(lifecycle, "SOCKET", str(self.control/"resident.sock")))
        self.enterContext(patch.object(lifecycle, "_read_series_config",
                                       lambda **kw: read(self.secrets/"series.json", **kw)))
        self.enterContext(patch.object(asyncio, "start_unix_server", AsyncMock(return_value=MagicMock()),
                                       create=True))

        async def running():
            await self.done.wait()

        def fake_server(config):
            self.server = config.app.__self__
            return SimpleNamespace(serve=running)

        self.enterContext(patch.object(uvicorn, "Server", fake_server))
        self.task = asyncio.create_task(lifecycle.serve())
        self.addAsyncCleanup(self.shutdown)  # close before restoring socket path and OS
        while self.server is None:
            if self.task.done():
                await self.task
                self.fail("no resident")
            await asyncio.sleep(0)

    async def shutdown(self):
        if getattr(self, "task", None) is not None:
            self.done.set()
            task, self.task = self.task, None
            await task

    async def test_signed_launch_to_real_final_route(self):
        self.main = asyncio.get_running_loop()
        runtime = (await self.launch())["runtime"]
        await self.adapter.warm(runtime, self.end)
        await self.adapter.activate(runtime, self.series.portions[0], self.end)
        self.assertIn("/v1/jobs/{job}/report-preview", {r.path for r in self.server.active.routes})
        approval = self.server.backend._preview.approval
        self.assertEqual(approval.private_record(), self.record)
        await self.adapter.close(runtime, self.end)
        self.assertTrue(approval._revoked.is_set())
        self.assertEqual(self.commands.count("run"), 1)
        self.assertEqual(len(self.replies), 4)
        self.assertEqual(len(self.adapter.receipts), 4)
        channels = {
            "requests": b"".join(self.requests),
            "replies": b"".join(line for pair in self.replies for line in pair),
            "receipts": json.dumps(self.adapter.receipts).encode(),
            "launch": (self.root/"cuda-launch.json").read_bytes(),
        }
        frame, = self.handoff.approved.selection.frames
        for name, payload in channels.items():
            with self.subTest(channel=name):
                for value in (self.handoff.token, self.handoff.key.hex(), self.handoff.key.decode("ascii"),
                              "preview", "local-frame", self.series.split, "originals", "frame_ids",
                              frame.frame_sha256, frame.image_sha256, frame.pixel_sha256,
                              frame.regions[0].region_sha256):
                    self.assertNotIn(value.encode(), payload)
        for value in ("local-frame", self.series.split, "originals", "frame_ids"):
            self.assertNotIn(value, json.dumps(self.record))

    async def test_plain_search_through_serve_without_preview(self):
        config = self.config_without_pin()
        slots, limits = config["slots"], config["limits"]
        part, = self.series.portions
        pin = cuda.resources_pin("search", slots, limits)
        self.assertNotEqual(pin, self.series.resources_sha256)
        ids = [lifecycle.slot_id(part.plan, part.session.journal_id)]
        manifest = cuda.launch_manifest("search", limits, pin, digest(ids), sha256(KEY).hexdigest())
        self.series = replace(self.series, preview=None, resources_sha256=pin, launch_sha256=digest(manifest))
        (self.root/"cuda-preview.json").unlink()
        self.store("cuda-series-template.json", config)
        self.store("cuda-launch.json", manifest)
        self.adapter = deploy.LinuxCuda(identity=self.adapter.identity, control_key=KEY, environment=self.env,
                                        approved=self.approved, limits=limits, slots=slots, manifest=manifest)
        self.main = asyncio.get_running_loop()
        runtime = (await self.launch())["runtime"]
        await self.adapter.warm(runtime, self.end)
        await self.adapter.activate(runtime, part, self.end)
        self.assertIsNone(self.server.backend._preview)
        routes = {r.path for r in self.server.active.routes}
        self.assertIn("/v1/environment", routes)
        self.assertIn("/v1/jobs", routes)
        self.assertFalse(any(path.endswith("/report-preview") for path in routes))
        installed = json.loads((self.secrets/"series.json").read_bytes())
        self.assertNotIn("preview", installed)
        self.assertNotIn("preview_sha256", installed)
        await self.adapter.close(runtime, self.end)
        self.assertTrue(self.server.closed)

    async def test_root_substitution_and_duplicate_fields_refused_before_docker(self):
        self.main = asyncio.get_running_loop()
        self.store("cuda-preview.json", dict(self.record, timeout_s=6))
        with self.assertRaises(ValueError):
            await self.launch()
        self.assertFalse(self.commands)
        path = self.root/"cuda-preview.json"
        path.write_text('{"key":"duplicate",' + json.dumps(self.record)[1:], encoding="ascii")
        with self.assertRaises(ValueError):
            host._preview_record(self.root, self.config)

    def test_domain_limits_and_destination(self):
        header = self.record["header"].copy()
        del header["scope"]
        header.update(manifest_sha256=digest("manifest"), run_sha256=digest("replay"))
        replay = PreviewBinding.from_record(dict(self.record, header=header))
        self.assertIs(type(replay.selection), wire.Selection)
        for change in (dict(maximum=100), dict(timeout_s=True), dict(close_reserve_s=4),
                       dict(header=dict(header, scope="pod-report-before-replay-v1")),
                       dict(header=dict(header, local_id=12)), dict(key=self.handoff.token)):
            with self.assertRaises(ValueError):
                PreviewBinding.from_record(dict(self.record, **change))
        for change in (dict(journal_id="a"*32), dict(key=KEY.hex()), dict(node=digest("other")),
                       dict(preview_token=self.config["slots"][0]["token"])):
            with self.assertRaises(ValueError):
                cuda.CudaInference(dict(self.config_without_pin(), binding=self.binding),
                                   preview=PreviewBinding.from_record(dict(self.record, **change)))
        with self.assertRaises(ValueError):
            self.adapter.check_launch(replace(self.series, preview=None))
        with self.assertRaises(ValueError):
            self.adapter.check_launch(replace(self.series, preview=replace(self.series.preview, timeout_s=6)))
        self.adapter._handoff = None
        with self.assertRaises(ValueError):
            self.adapter.check_launch(self.series)

    def config_without_pin(self):
        return {k: v for k, v in self.config.items() if k != "preview_sha256"}

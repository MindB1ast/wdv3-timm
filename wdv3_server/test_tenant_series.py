"""In-memory operator control and ASGI; real snapshot, journals and resident owner."""
import asyncio
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from manager.optimizer_contract import validate_profile
from . import inference, tenant_series as tenant
from .contract import PROTOCOL, Plan, digest
from .journal import Conflict, binding_path, initialize
from .manifest import LIMITS, Memory, Original, schedule
from .test_cuda_service import CSV, PROFILE, WD_CONFIG, asgi_get, fake_torch


class TenantTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        wd = self.root / "vit"
        wd.mkdir()
        (wd / "selected_tags.csv").write_bytes(CSV)
        (wd / "config.json").write_text(json.dumps(WD_CONFIG), encoding="utf-8")
        (wd / "model.safetensors").write_bytes(b"fixture")
        self.profile = validate_profile(PROFILE)
        deadline = int(time.time()) + 600
        self.config = dict(directory=str(self.root), wd_models=str(self.root), yolo_models=str(self.root),
                           device="cuda", workspace=dict(ram=1024, vram=1024), profile=self.profile,
                           max_entries=2, max_bytes=1024, deadline=deadline, slots=[])
        self.commands = []
        self.paths = []
        for i in range(2):
            entries = (Original(f"{i:032x}", digest(i), 10, "png", 1, 1),)
            plan = Plan(PROTOCOL, f"{i+1:032x}", 1, "tag", "ordinary", None,
                        tuple(e.commitment for e in entries), schedule(entries), digest([self.profile]),
                        LIMITS, digest("versions"), hashlib.sha256(CSV).hexdigest())
            grants = dict(protocol=PROTOCOL, role="tag", session_id=plan.session_id,
                          generation=1, plans=[plan.sha256])
            path = self.root / plan.sha256 / "jobs.sqlite"
            path.parent.mkdir(mode=0o700)
            self.paths.append(path)
            journal_id = initialize(path, (plan,), grants)
            self.config["slots"].append(dict(plan=json.loads(json.dumps(asdict(plan))),
                                              entries=list(map(asdict, entries)), grants=grants,
                                              journal_id=journal_id, token=digest(["token", i]),
                                              until=deadline))
            self.commands.append(dict(action="activate", index=i, plan_sha256=plan.sha256,
                                      journal_id=journal_id))
        torch = fake_torch(True)
        self.device = SimpleNamespace(type="cuda", index=0)
        torch.empty = lambda *a, **kw: SimpleNamespace(device=self.device)
        self.enterContext(patch.dict(sys.modules, torch=torch))
        self.enterContext(patch.object(tenant.Series, "available", return_value=Memory(2 << 30, 2 << 30)))
        self.pin = self.enterContext(patch.object(tenant, "version_pin", return_value=digest("versions")))
        self.lifetime = self.enterContext(ExitStack())

    def test_strict_bootstrap(self):
        for raw in (b'{"x":1,"x":2}\n', b'{"a":NaN}\n', b"{}", b"[]\n", b" " * 64 + b"{}\n"):
            with self.assertRaises(ValueError):
                tenant.decode(raw, 64)
        for field, value in (("device", "cpu"), ("deadline", 1), ("max_bytes", True),
                             ("role", "tag"), ("slots", [])):
            with self.assertRaises(ValueError):
                tenant.Series(dict(self.config, **{field: value}))
        for field in ("token", "journal_id", "entries", "grants"):
            config = deepcopy(self.config)
            config["slots"][1][field] = config["slots"][0][field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                tenant.Series(config)

    def test_witness_checked_before_warm(self):
        db = sqlite3.connect(binding_path(self.paths[1]))
        try:
            with db:
                db.execute("UPDATE identity SET grants=?", (digest("wrong"),))
        finally:
            db.close()
        with self.assertRaises(ValueError):
            tenant.Series(self.config)
        self.pin.assert_not_called()

    def nested_snapshot(self):
        relative = tenant.cuda_service._REVISION_CACHE
        source = self.root / "vit" / relative
        source.parent.mkdir(parents=True)
        source.write_text("a" * 40 + "\n", encoding="ascii")
        series = tenant.Series(self.config)
        series.warm(self.lifetime)
        metadata = self.root / "models" / "wd" / relative
        self.assertIn(metadata, series.model_pin)
        self.assertIn(metadata.parent, series.model_pin)
        self.assertEqual(metadata.read_bytes(), source.read_bytes())
        return series, metadata

    def test_revision_cache_only_exact_nested_leaves(self):
        series, metadata = self.nested_snapshot()
        series.verify()
        extra = metadata.parent / "other.metadata"
        extra.touch()
        try:
            with self.assertRaises(ValueError):
                series.snapshot_pin()
        finally:
            extra.unlink()
        extra.mkdir()
        try:
            with self.assertRaises(ValueError):
                series.snapshot_pin()
        finally:
            extra.rmdir()
        metadata.write_bytes(b"b" * 40 + b"\n")
        with self.assertRaises(ValueError):
            series.verify()

    @unittest.skipUnless(sys.platform == "linux", "Linux directory descriptors")
    def test_revision_cache_replaced_file_and_directory(self):
        series, metadata = self.nested_snapshot()
        for path in (metadata, metadata.parent):
            moved = self.root / "original"
            path.rename(moved)
            try:
                path.symlink_to(moved, target_is_directory=moved.is_dir())
                try:
                    with self.assertRaises((ValueError, OSError)):
                        series.snapshot_pin()
                finally:
                    path.unlink()
                if moved.is_dir():
                    path.mkdir()
                    (moved / metadata.name).rename(metadata)
                else:
                    path.write_bytes(moved.read_bytes())
                try:
                    with self.assertRaises(ValueError):
                        series.verify()
                finally:
                    if moved.is_dir():
                        metadata.rename(moved / metadata.name)
                        path.rmdir()
                    else:
                        path.unlink()
            finally:
                moved.rename(path)

    async def test_first_until_bounds_warm_and_claim(self):
        until = self.config["deadline"] - 200
        self.config["slots"][0]["until"] = until
        series = tenant.Series(self.config)
        with patch.object(tenant.time, "time", return_value=until):
            with self.assertRaises(ValueError):
                series.warm(self.lifetime)
        self.assertFalse((self.root / "models").exists())
        series.warm(self.lifetime)
        with patch.object(tenant.time, "time", return_value=until):
            with self.assertRaises(ValueError):
                await series.activate(self.commands[0])
        self.assertFalse((self.paths[0].parent / ".claimed").exists())

    async def test_expiry_after_claim_before_worker(self):
        series = tenant.Series(self.config)
        series.warm(self.lifetime)
        build = tenant.create_tag_app

        def expire(**options):
            app = build(**options)
            self.enterContext(patch.object(tenant.time, "time", return_value=series.until))
            return app

        with patch.object(tenant, "create_tag_app", expire), patch("threading.Thread.start") as start:
            with self.assertRaises(ValueError):
                await series.activate(self.commands[0])
            start.assert_not_called()
        self.assertTrue((self.paths[0].parent / ".claimed").exists())
        self.assertIsNone(series.active)

    async def complete(self, series):
        # Replace GPU computation only. Exercise staging, dispatch, publication,
        # acceptance, result encoding and the independent consumption witness.
        def calculate(spec, settings, workspace, available, upload, pins, directory,
                      out, progress, cancelled, event, hooks, resident):
            calc = SimpleNamespace(inference={"wd": {"identity": {"weights_sha256": digest("wd")}}},
                                   counters={})
            resident.begin_portion([calc], role="tag", device="cuda")
            out.section("fixture", {"plan": spec.plan.sha256})
            progress(len(spec.entries))
            return [calc]

        queue = series.active.state.journal
        plan = next(iter(queue.plans.values()))
        for entry in queue.staging.entries.values():
            (queue.staging.path / entry.ref).write_bytes(bytes(entry.size))
        with patch.object(inference, "_series", calculate):
            job = queue.submit("c"*32, plan.request(queue.identity[0]))["job_id"]
            async with asyncio.timeout(5):
                while queue.read(job)["state"] in ("queued", "running"):
                    await asyncio.sleep(.01)
            self.assertEqual(queue.read(job)["state"], "completed")
            self.assertEqual(json.loads(queue.read(job, result=True))["result"]["schema"], tenant.V2)
        return job

    async def test_null_result_even_with_consumed_witness_refused(self):
        series = tenant.Series(self.config)
        series.warm(self.lifetime)
        await series.activate(self.commands[0])
        try:
            await self.complete(series)
            with series.active.state.journal.transaction() as db:
                db.execute("UPDATE jobs SET result=NULL")
            with self.assertRaises(Conflict):
                await series.activate(self.commands[1])
            self.assertFalse((self.paths[1].parent / ".claimed").exists())
        finally:
            await series.retire()

    async def test_second_until_rechecked_after_journal_validation(self):
        self.config["slots"][0]["until"] -= 100
        series = tenant.Series(self.config)
        series.warm(self.lifetime)
        await series.activate(self.commands[0])
        pristine = tenant._pristine
        timers = []

        def expire(*args):
            pins = pristine(*args)
            self.enterContext(patch.object(tenant.time, "time", return_value=self.config["deadline"]))
            return pins

        try:
            await self.complete(series)
            with patch.object(tenant, "_pristine", expire), self.assertRaises(ValueError):
                await series.activate(self.commands[1], arm=lambda _, end: timers.append(end))
            self.assertEqual(timers, [self.config["deadline"]])
            self.assertFalse((self.paths[1].parent / ".claimed").exists())
        finally:
            await series.retire()

    async def test_completed_without_consumed_witness_refused(self):
        series = tenant.Series(self.config)
        series.warm(self.lifetime)
        await series.activate(self.commands[0])
        queue = series.active.state.journal
        try:
            await self.complete(series)
            with queue.transaction(), queue.bindings as witness:
                witness.execute("UPDATE bindings SET consumed=0")
            with self.assertRaises(RuntimeError):
                await series.activate(self.commands[1])
            self.assertTrue(queue.broken)
            self.assertFalse((self.paths[1].parent / ".claimed").exists())
        finally:
            with self.assertRaises(RuntimeError):
                await series.retire()
            self.assertTrue(queue.stop.is_set())

    async def test_no_skip_replay_or_early_advance(self):
        series = tenant.Series(self.config)
        first, second = self.commands
        with self.assertRaises(ValueError):
            await series.activate(first)
        series.warm(self.lifetime)
        with self.assertRaises(ValueError):
            series.warm(self.lifetime)
        for command in (second, dict(first, index=False), dict(first, journal_id=second["journal_id"])):
            with self.assertRaises(ValueError):
                await series.activate(command)
        await series.activate(first)
        try:
            for command in (first, second):
                with self.assertRaises(ValueError):
                    await series.activate(command)
        finally:
            await series.retire()
        with self.assertRaises(ValueError):
            tenant.Series(self.config)

    async def test_recheck_before_exposing_inputs(self):
        series = tenant.Series(self.config)
        series.warm(self.lifetime)
        self.pin.return_value = digest("changed")
        with self.assertRaises(ValueError):
            await series.activate(self.commands[0])
        self.pin.return_value = digest("versions")
        self.device = SimpleNamespace(type="cuda", index=1)
        with self.assertRaises(ValueError):
            await series.activate(self.commands[0])
        self.device = SimpleNamespace(type="cuda", index=0)
        csv = self.root / "models" / "wd" / "selected_tags.csv"
        csv.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            await series.activate(self.commands[0])
        self.assertIsNone(series.active)
        self.assertFalse((self.paths[0].parent / ".claimed").exists())

    async def test_eof_stops_worker_without_closed_ack(self):
        import uvicorn

        until = self.config["deadline"] - 100
        self.config["slots"][0]["until"] = until
        series = tenant.Series(self.config)
        reader = asyncio.StreamReader()
        reader.feed_data(b'{"action":"warm"}\n')
        reader.feed_data(json.dumps(self.commands[0]).encode() + b"\n")
        reader.feed_eof()
        queues, timers = [], []

        def reply(**fields):
            if fields["state"] == "active":
                queues.append(series.active.state.journal)

        with patch.object(uvicorn.Server, "serve", fake_serve), self.lifetime:
            with self.assertRaises(ValueError):
                await tenant._serve(series, reader, reply, self.lifetime, lambda *a: timers.append(a))
        self.assertTrue(queues[0].stop.is_set())
        self.assertIsNone(series.active)
        self.assertTrue(series.owner.snapshot()["closed"])
        self.assertTrue(all(end == until for _, end in timers))
        self.assertIn((None, until), timers)
        self.assertEqual(timers[-1], (30, until))

    async def test_two_slots_one_owner_and_distinct_health(self):
        import uvicorn

        series = tenant.Series(self.config)
        reader = asyncio.StreamReader()
        replies, owners, queues = [], [], []

        def send(command):
            reader.feed_data(json.dumps(command).encode() + b"\n")

        async def operator():
            send(dict(action="warm"))
            for i, command in enumerate(self.commands):
                send(command)
                while len(replies) < 3 + i:
                    await asyncio.sleep(.01)
                slot = self.config["slots"][i]
                owners.append(series.owner)
                queue = series.active.state.journal
                queues.append(queue)
                self.assertTrue(queue.fresh_only)
                status, health = await asgi_get(series.http, slot["token"])
                self.assertEqual((status, health["journal_id"]), (200, slot["journal_id"]))
                wrong = self.config["slots"][1-i]["token"]
                self.assertEqual((await asgi_get(series.http, wrong))[0], 401)
                await self.complete(series)
            send(dict(action="close"))

        with patch.object(uvicorn.Server, "serve", fake_serve), self.lifetime:
            async with asyncio.timeout(10):
                async with asyncio.TaskGroup() as group:
                    group.create_task(operator())
                    await tenant._serve(series, reader, lambda **r: replies.append(r),
                                        self.lifetime, lambda *args: None)
        self.assertEqual([r["state"] for r in replies], ["started", "warm", "active", "active"])
        self.assertIs(owners[0], owners[1])
        self.assertTrue(series.owner.snapshot()["closed"])
        self.assertEqual(series.owner.snapshot()["totals"]["portions"], 2)
        self.assertTrue(all(q.stop.is_set() for q in queues))
        self.assertEqual(self.pin.call_count, 3)
        self.assertFalse((self.root / "models").exists())


async def fake_serve(server):
    server.started = True
    sock = SimpleNamespace(getsockname=lambda: ("127.0.0.1", tenant.PORT))
    server.servers = [SimpleNamespace(sockets=[sock])]
    await server.main_loop()


if __name__ == "__main__":
    unittest.main()

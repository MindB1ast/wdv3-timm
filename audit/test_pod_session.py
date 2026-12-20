"""In-process provider fixture, disposable journals, no SSH, Docker or model imports."""
import asyncio
import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from manager.pod_preparation import Campaign
from manager import pod_client, pod_api
from .pod_session_manager import ManagerOperator, Materials
from .pod_session_recovery import release_unsent
from .pod_session_limits import exchange, paid_inputs, preflight
from wdv3_server.contract import PROTOCOL, digest
from wdv3_server.inference import Inference
from wdv3_server.archive_stream import V1, V2
from wdv3_server.manifest import Original, schedule
from wdv3_server.receipts import Challenge
from . import pod_session as pod
from . import test_remote_rental as fixture


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.fake = fixture.Fake()
        self.r = pod.Rental(fixture.GPU(self.fake, prefix_matches=lambda p: p == "fixture"), self.root / "db")
        self.enterContext(pod.locked(self.r.path.with_suffix(".nonce.lock")))
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            self.r._watch_cycle("nonce")
        quote = replace(fixture.RESTARTABLE, prepare_s=30, work_s=100, export_s=30,
                        download_bytes=200_000_000, budget_kop=300)
        terms = self.r.terms("create", quote)
        self.r.apply(terms, "create " + fixture.digest(terms))
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            self.initial = self.r._watch_cycle("nonce")
        pin = self.root / "known_hosts"
        pin.write_text("host ssh-ed25519 AAAA")
        self.ssh = pod.SSHTransport("host", "root", 22, 8189, self.root / "key", pin, "test")
        self.enterContext(patch("Scripts.low_ram_monitor.LowRamMonitor.preflight", return_value={"ok": True}))
        self.imported = self.enterContext(patch("manager.pod_preparation.import_receipt"))
        self.enterContext(patch("audit.pod_session.asyncio.sleep", autospec=True))
        candidates = tuple(SimpleNamespace(original=Original(f"{i:032x}", digest(i), 1, "png", 1, 1))
                           for i in range(297))
        inventory = SimpleNamespace(candidates=candidates, commitment=digest("campaign"), vocabulary_sha256=digest(1))
        sessions = [(f"{i:032x}", 1, Challenge(f"{i:032x}", self.ssh.node, *[digest(i)]*4)) for i in range(3)]
        self.campaign = Campaign.build(inventory, sessions)
        parts = []
        for i, spec in enumerate(self.campaign.requests):
            session = pod.Session(PROTOCOL, self.ssh.node, spec.plan.session_id, 1, f"{i:032x}", "prepare",
                                  10, 1, int(time.time()) + 120)
            folder = self.root / session.session_id
            folder.mkdir()
            ref, = pod_client.provision(folder / "pod-jobs.sqlite", session, [pod_client.Plan(spec.plan.sha256, 1)])
            parts.append(pod.Portion(session, spec.plan, ref))
        self.lease = pod.GuardLease(self.directory(parts[0]) / "pod-lease.json")
        self.series = pod.Series(inventory.commitment, tuple(parts), digest("image"), digest("weights"),
                                 1024, 1024, 5, 15, 4096, 2**30)
        self.events = []
        self.mode = ""
        self.path = self.root / ("pod-" + self.series.campaign)

    def execute(self):
        return pod.run_series(self.r, self.initial, self.series, catalog=self.root, endpoint=self.ssh,
                              operator=self, approval=self.series.approval(self.initial))

    def directory(self, part):
        return self.root / part.session.session_id

    def manifest(self, part):
        return next(s for s in self.campaign.requests if s.plan == part.plan)

    async def deliver(self, series, binding, endpoint, deadline):
        self.events.append("deliver")
        return dict(image_sha256=digest("bad" if self.mode == "bad" else "image"),
                    resources_sha256=digest("weights"), free_ram=2**31, free_disk=10000,
                    node=self.ssh.node, runtime="a"*32)

    async def warm(self, runtime, deadline):
        self.events.append("warm")
        # A competing old CLI cannot claim this generation or stop its owner.
        with self.assertRaises(pod.Blocked), self.r.guard(expected=self.r._binding(self.initial)):
            self.fail("double claim")
        self.assertEqual(self.fake.calls, ["create"])
        return runtime

    async def activate(self, runtime, part, deadline):
        self.events.append(len(part.plan.inputs))
        if self.mode == "idle":
            self.enterContext(patch.object(pod.Window, "now", return_value=deadline + 1))
        self.lease = pod.GuardLease(self.directory(part) / "pod-lease.json")
        client = Mock(session=part.session, lease=self.lease, transport=self.ssh)
        client.approval.campaign = self.campaign
        client.approval.catalog.open.return_value = nullcontext(None)
        client.preparation_envelope.return_value = dict(job_id=part.ref, plan_sha256=part.plan.sha256, result={})

        def call(ref, action, **kwargs):
            self.events.append(action)
            if self.mode == "lost":
                return dict(link="offline" if action == "submit" else "unconfirmed")
            if self.mode == "recover" and action == "status" and self.events.count("status") == 1:
                raise ConnectionResetError
            n = len(part.plan.inputs)
            return dict(ref=ref, state="running" if action == "submit" else "completed",
                        completed=n, total=n, link="online", result={})

        client.call.side_effect = call
        return runtime, client

    async def inputs(self, client, part, deadline):
        self.assertTrue(client.lease.active(part.session))
        self.assertTrue((self.path / f"claim-{self.imported.call_count}").exists())
        with self.assertRaises(TimeoutError), pod.locked(self.path / "lock"):
            self.fail("second writer")
        if self.mode == "budget":
            client.transport.request("GET", "/v1/health")

    def test_one_guard_three_portions_and_status_recovery(self):
        self.mode = "recover"
        report = self.execute()
        self.assertTrue(report["success"] and report["billing_verified"])
        self.assertEqual(self.fake.calls, ["create", "stop"])
        self.assertEqual(self.events[:2], ["deliver", "warm"])
        self.assertEqual([x for x in self.events if isinstance(x, int)], [128, 128, 41])
        self.assertEqual([self.events.count(k) for k in ("deliver", "warm", "submit", "status")], [1, 1, 3, 4])
        self.assertEqual([c.args[3] for c in self.imported.call_args_list], [0, 1, 2])
        pod.next_position(self.path, report["confirmed"])
        with self.assertRaises(pod.Blocked):
            pod.next_position(self.path, ())
        self.assertFalse(self.lease.active(self.series.portions[-1].session))

    def test_lost_ack_keeps_position(self):
        self.mode = "lost"
        self.series = replace(self.series, portions=(replace(self.series.portions[0], input_retries=1),))
        with self.assertRaisesRegex(pod.Blocked, "unconfirmed"):
            self.execute()
        self.assertEqual(self.events[-2:], ["submit", "status"])
        self.assertEqual(self.fake.calls, ["create", "stop"])
        with self.assertRaises(pod.Blocked):
            pod.next_position(self.path, ())
        report = json.loads(next(self.path.glob("summary-*")).read_bytes())
        self.assertTrue(report["billing_verified"] and not report["success"])
        self.assertFalse(self.lease.active(self.series.portions[0].session))

    def test_last_import_overruns_export(self):
        def late(db, campaign, keys, position, **kwargs):
            if position == 2:
                self.enterContext(patch.object(pod.Window, "now", return_value=time.time()+32))
        self.imported.side_effect = late
        with self.assertRaisesRegex(pod.Blocked, "time"):
            self.execute()
        self.assertEqual(self.fake.calls, ["create", "stop"])
        report = json.loads(next(self.path.glob("summary-*")).read_bytes())
        self.assertFalse(report["success"])
        self.assertEqual(len(report["confirmed"]), 2)
        with self.assertRaises(pod.Blocked):
            pod.next_position(self.path, report["confirmed"])
        self.assertEqual(self.events.count("submit"), 3)

    def timed_stop(self, seconds):
        clock = Mock(return_value=time.time())
        finish = self.r.finish

        def imported(db, campaign, keys, position, **kwargs):
            if position == 2:
                clock.return_value += 28  # export_s=30

        def stop(*args):
            clock.return_value += seconds
            return finish(*args)

        self.imported.side_effect = imported
        with patch.object(pod.Window, "now", clock), patch.object(self.r, "finish", stop):
            return self.execute()

    def test_stop_uses_own_reserve_after_timely_import(self):
        report = self.timed_stop(5)
        self.assertTrue(report["success"])
        self.assertEqual(report["export_deadline"] - report["work_finished"], 2)
        self.assertEqual(report["stop_checked"] - report["work_finished"], 5)
        self.assertLess(report["stop_checked"], report["stop_deadline"])
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_stop_cannot_restart_its_budget_at_reconciliation(self):
        with self.assertRaisesRegex(pod.Blocked, "billing"):
            self.timed_stop(121)
        report = json.loads(next(self.path.glob("summary-*")).read_bytes())
        self.assertFalse(report["success"])
        self.assertEqual(report["stop_error"], "TimeoutError")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_launch_failure_before_attach_stops_once(self):
        from .pod_deploy import LinuxPrepare
        self.series = replace(self.series, launch_sha256=digest("launch"))
        self.deployment = LinuxPrepare(identity=self.root/"control", control_key=b"a"*32,
                                       memory=2**31, environment=None)
        self.launch = unittest.mock.AsyncMock(side_effect=TimeoutError)
        with patch.object(LinuxPrepare, "check_launch"), self.assertRaises(TimeoutError):
            self.execute()
        self.launch.assert_awaited_once()
        self.assertEqual(self.events, [])
        self.assertEqual(self.fake.calls, ["create", "stop"])
        self.assertFalse((self.path / "claim-0").exists())

    def test_traffic_includes_control_before_ssh(self):
        self.mode = "budget"
        self.series = replace(self.series, setup_download=200_000_000)
        with patch.object(pod.SSHTransport, "response") as wire, self.assertRaisesRegex(pod.Blocked, "traffic"):
            self.execute()
        wire.assert_not_called()
        self.assertFalse(self.events)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_wrong_image(self):
        self.mode = "bad"
        with self.assertRaisesRegex(pod.Blocked, "deployment"):
            self.execute()
        self.assertEqual(self.events, ["deliver"])
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_idle(self):
        self.mode = "idle"
        with self.assertRaisesRegex(pod.Blocked, "idle"):
            self.execute()
        self.assertNotIn("submit", self.events)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_billing_unknown_blocks_prefix(self):
        with patch.object(pod, "stopped", side_effect=TimeoutError), self.assertRaisesRegex(pod.Blocked, "billing"):
            self.execute()
        report = json.loads(next(self.path.glob("summary-*")).read_bytes())
        self.assertFalse(report["billing_verified"] or report["success"])
        self.assertEqual(self.fake.calls, ["create", "stop"])
        with self.assertRaises(pod.Blocked):
            pod.next_position(self.path, report["confirmed"])

    def test_spent_budget_stops_before_delivery(self):
        self.fake.nodes[0]["cost_so_far_kop"] = 300
        with self.assertRaises(pod.Blocked):
            self.execute()
        self.assertFalse(self.events)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_mixed_roles(self):
        a, b, c = self.series.portions
        b = replace(b, plan=replace(b.plan, role="tag", partition="ordinary"), session=replace(b.session, role="tag"))
        self.series = replace(self.series, portions=(a, b, c))
        with self.assertRaisesRegex(pod.Blocked, "mixed"):
            self.execute()
        self.assertFalse(self.events)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_stop_reserve(self):
        p = self.series.portions[0]
        self.series = replace(self.series, portions=(replace(p, session=replace(
            p.session, deadline=int(self.initial["deadline"]))),))
        with self.assertRaises(pod.Blocked):
            self.execute()
        self.assertFalse(self.events)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def tag_bridge(self):
        part = self.series.portions[0]
        session = replace(part.session, role="tag")
        raw = b"synthetic"
        vocabulary = self.root / "selected_tags.csv"
        vocabulary.write_bytes(b"name,category\nbow,0\nhero,4\nsafe,9\n")
        entry = Original("1"*32, hashlib.sha256(raw).hexdigest(), len(raw), "png", 1, 1)
        profiles = (dict(schema_version=1, name="fixture", tagger=dict(model="wd", weights_sha256=digest("wd")),
                         full=dict(gen_threshold=0.35, char_threshold=0.75), detectors=[]),)
        plan = replace(part.plan, inputs=(entry.commitment,), ends=(1,), role="tag", partition="ordinary",
                       profiles_sha256=digest(profiles), vocabulary_sha256=hashlib.sha256(vocabulary.read_bytes()).hexdigest())
        ref, = pod_client.provision(self.root / "pod-jobs.sqlite", session, [pod_client.Plan(plan.sha256, 1)])
        part = pod.Portion(session, plan, ref, archive_bytes=1024)
        self.series = replace(self.series, portions=(part,))
        spec = Inference(plan, (entry,), profiles)
        source = self.root / "input"
        source.write_bytes(raw)
        (self.root / "pod-token").write_text("test")
        (self.root / "pod-known-hosts").write_text(self.ssh.known_hosts.read_text())
        config = dict(session=asdict(session), ssh=dict(host="host", user="root", ssh_port=22, api_port=8189),
                      tag_spec=dict(plan=asdict(plan), entries=[asdict(entry)]))
        (self.root / "pod-v1.json").write_text(json.dumps(config))
        deploy = Mock(deliver=self.deliver, warm=self.warm)

        async def activate(runtime, part, deadline):
            return runtime

        deploy.activate = activate
        return ManagerOperator(deploy, {plan.sha256: Materials(self.root, spec, {entry.commitment: source},
                                                              vocabulary, self.root / "archive",
                                                              schema=V2, versions_sha256=plan.versions_sha256)})

    def test_manager_bridge_one_post_real_ledger_and_put(self):
        self.bridge_run(0)

    def test_verified_missing_staging_reuploads_once(self):
        self.bridge_run(1)

    def test_preinsert_rejection_reuploads_with_same_key(self):
        self.bridge_run(1, at_post=True)

    def test_retry_reservation_before_delivery(self):
        bridge = self.tag_bridge()
        part, = self.series.portions
        quote = pod.QuotePlan(**self.initial["quote"]["plan"])
        _, up, down = preflight(self.series, bridge, quote, set())
        series = replace(self.series, portions=(replace(part, input_retries=1),))
        with self.assertRaisesRegex(pod.Blocked, "traffic"):
            preflight(series, bridge, replace(quote, upload_bytes=up), set())
        _, more_up, more_down = preflight(series, bridge, quote, set())
        self.assertEqual(more_up-up, 4*exchange(1024)[0]+len(b"synthetic"))
        self.assertEqual(more_down-down, 4*exchange(1024)[1])

    def test_repeated_loss_pauses_without_post(self):
        self.bridge_run(2)

    def test_revoked_during_put_spawn(self):
        self.bridge_run(0, revoke=True)

    def cuda_fixture(self, bridge, outcome="ok"):
        # Isolate the control contract from both GPU and host dependencies.
        from .pod_deploy import WIRE
        case = self

        class FakeCuda:
            def check_launch(self, series):
                case.assertEqual(series.launch_sha256, digest("approved CUDA"))

            async def launch(self, series, binding, endpoint, deadline):
                return dict(await case.deliver(series, binding, endpoint, deadline), launched=True)

            async def warm(self, runtime, deadline):
                if outcome == "warm":
                    case.events.append("warm")
                    raise TimeoutError
                return await case.warm(runtime, deadline)

            async def activate(self, runtime, portion, deadline):
                case.events.append("activate")
                if outcome == "activate":
                    raise TimeoutError
                return runtime

            async def close(self, runtime, deadline):
                case.events.append("close")
                case.assertTrue((case.path / "receipt-0").is_file())
                case.assertEqual(case.fake.calls, ["create"])
                case.assertLessEqual(deadline, case.initial["deadline"] - 120 - pod.STOP_MARGIN)
                if outcome == "lost":
                    raise TimeoutError
                return "b"*32 if outcome == "changed" else runtime

        self.enterContext(patch.dict(sys.modules, {"audit.pod_deploy_cuda":
                              SimpleNamespace(LinuxCuda=FakeCuda, WIRE=WIRE)}))
        bridge.deployment = FakeCuda()
        budget = WIRE * (len(self.series.portions) + 3)
        self.series = replace(self.series, launch_sha256=digest("approved CUDA"),
                              setup_s=15, install_bytes=budget, setup_download=budget)

    def test_cuda_close_after_archive_before_stop(self):
        self.bridge_run(0, cuda="ok")

    def test_cuda_failed_stop_blocks_prefix(self):
        self.bridge_run(0, cuda="ok")
        path, = self.path.glob("summary-*")
        report = json.loads(path.read_bytes())
        path.write_text(json.dumps(dict(report, stop_error="TimeoutError")))
        with self.assertRaisesRegex(pod.Blocked, "unsuccessful CUDA"):
            pod.next_position(self.path, report["confirmed"])

    def test_cuda_final_charge_over_budget_blocks_prefix(self):
        finish = self.r.finish
        charge = self.initial["initial_cost"] + self.initial["quote"]["plan"]["budget_kop"] + 1

        def final_charge(*args):
            result = finish(*args)
            self.fake.nodes[0]["cost_so_far_kop"] = charge
            return result

        with patch.object(self.r, "finish", final_charge), self.assertRaisesRegex(pod.Blocked, "billing"):
            self.bridge_run(0, cuda="ok")
        report = json.loads(next(self.path.glob("summary-*")).read_bytes())
        self.assertEqual(report["cost_kop"], charge)
        self.assertTrue(report["stopped"] and report["billing_verified"] and report["cuda_close"])
        self.assertNotIn("stop_error", report)
        self.assertFalse(report["success"])
        with self.assertRaisesRegex(pod.Blocked, "unsuccessful CUDA"):
            pod.next_position(self.path, report["confirmed"])

    def test_cuda_tag_generation_two_cannot_repay_with_extra_pins(self):
        bridge = self.bridge_run(0, cuda="ok")
        report = json.loads(next(self.path.glob("summary-*")).read_bytes())
        prefix = tuple(report["confirmed"])
        completed = pod.next_position(self.path, prefix)
        first, = self.series.portions
        data = bridge.materials[first.plan.sha256]
        profile, = data.spec.profiles
        session = replace(first.session, generation=2, session_id="e"*32, journal_id="f"*32)
        entry = replace(data.spec.entries[0], ref="2"*32)
        quote = pod.QuotePlan(**self.initial["quote"]["plan"])
        for tagger, reason in ((dict(profile["tagger"], labels_sha256=first.plan.vocabulary_sha256,
                                     preprocess={"size": 224}, model="alias"), "already paid"),
                               (dict(model="wd"), "ambiguous CUDA tagger")):
            profiles = (dict(profile, tagger=tagger),)
            plan = replace(first.plan, generation=2, session_id=session.session_id, inputs=(entry.commitment,),
                           profiles_sha256=digest(profiles))
            second = replace(first, session=session, plan=plan, ref="d"*32)
            bridge.materials[plan.sha256] = replace(data, spec=Inference(plan, (entry,), profiles),
                                                    sources={entry.commitment: self.root / "input"})
            with self.assertRaisesRegex(pod.Blocked, reason):
                preflight(replace(self.series, portions=(second,), prefix=prefix), bridge, quote, completed)

    def test_cuda_old_paid_schema_blocks_resume_even_with_valid_receipts(self):
        with patch.object(pod, "CUDA_PAID_SCHEMA", "cuda-paid-inputs-v1"):
            self.bridge_run(0, cuda="ok")
        report = json.loads(next(self.path.glob("summary-*")).read_bytes())
        with self.assertRaisesRegex(pod.Blocked, "ambiguous CUDA paid prefix"):
            pod.next_position(self.path, report["confirmed"])

    def test_cuda_archive_capacity_shared_device(self):
        bridge = self.tag_bridge()
        first, = self.series.portions
        first = replace(first, archive_bytes=3 << 20)
        data = bridge.materials[first.plan.sha256]
        session = replace(first.session, session_id="e"*32, journal_id="f"*32)
        source = self.root / "input-2"
        source.write_bytes(b"syntheti2")
        entry = replace(data.spec.entries[0], ref="2"*32, image_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        plan = replace(first.plan, session_id=session.session_id, inputs=(entry.commitment,))
        second = replace(first, session=session, plan=plan, ref="d"*32, archive_bytes=2 << 20)
        other = self.root / "another-archive"
        bridge.materials[plan.sha256] = replace(data, spec=Inference(plan, (entry,), data.spec.profiles),
                                                sources={entry.commitment: source}, archive_root=other)
        self.series = replace(self.series, portions=(first, second))
        self.cuda_fixture(bridge)
        quote = pod.QuotePlan(**self.initial["quote"]["plan"])
        # Either slot fits on its own. Both outputs plus the largest sort do not.
        with patch("wdv3_server.runtime.shutil.disk_usage") as usage:
            usage.return_value.free = (64 + 10) << 20
            with self.assertRaisesRegex(OSError, "insufficient private disk"):
                preflight(self.series, bridge, quote, set())
            self.assertEqual(data.archive_root.stat().st_dev, other.stat().st_dev)
            usage.return_value.free = (64 + 12) << 20
            preflight(self.series, bridge, quote, set())
        self.assertFalse(self.events)

    def test_cuda_materials_before_delivery(self):
        bridge = self.tag_bridge()
        self.cuda_fixture(bridge)
        part, = self.series.portions
        data = bridge.materials[part.plan.sha256]
        quote = pod.QuotePlan(**self.initial["quote"]["plan"])
        wrong = self.root / "wrong"
        wrong.write_bytes(b"synthetiX")
        for bad in (replace(data, sources={}), replace(data, sources=dict.fromkeys(data.sources, wrong)),
                    replace(data, vocabulary=wrong), replace(data, archive_root=None),
                    replace(data, archive_root=wrong), replace(data, spec=self.campaign.requests[0])):
            bridge.materials[part.plan.sha256] = bad
            with self.assertRaises((pod.Blocked, pod_client.Denied, OSError, ValueError)):
                preflight(self.series, bridge, quote, set())
        bridge.materials[part.plan.sha256] = data
        data.archive_root.mkdir(mode=0o700)
        (data.archive_root / f".{part.plan.sha256}.partial").mkdir()
        with self.assertRaisesRegex(pod.Blocked, "archive already present"):
            preflight(self.series, bridge, quote, set())
        self.assertEqual(self.events, [])

    def test_cuda_close_lost_no_retry(self):
        self.bridge_run(0, cuda="lost")

    def test_cuda_close_runtime_change(self):
        self.bridge_run(0, cuda="changed")

    def test_cuda_activation_unknown_no_release(self):
        self.bridge_run(0, cuda="activate")

    def test_cuda_unknown_before_first_claim_blocks_restart(self):
        self.bridge_run(0, cuda="warm")
        self.assertFalse((self.path / "claim-0").exists())
        self.assertEqual(self.events, ["deliver", "warm"])

    def test_cuda_strict_route_and_control_reserve(self):
        bridge = self.tag_bridge()
        self.cuda_fixture(bridge)
        quote = pod.QuotePlan(**self.initial["quote"]["plan"])
        for field in ("install_bytes", "setup_download"):
            short = replace(self.series, **{field: getattr(self.series, field)-1})
            with self.assertRaisesRegex(pod.Blocked, "traffic"):
                preflight(short, bridge, quote, set())
        with self.assertRaisesRegex(pod.Blocked, "approval"):
            preflight(replace(self.series, launch_sha256=""), bridge, quote, set())
        with self.assertRaisesRegex(pod.Blocked, "unsupported CUDA"):
            preflight(self.series, replace(bridge, deployment=Mock()), quote, set())
        with patch.dict(sys.modules, {"audit.pod_deploy_cuda": None}), self.assertRaisesRegex(
                pod.Blocked, "unavailable"):
            preflight(self.series, bridge, quote, set())
        self.assertFalse(self.events)

    def test_cuda_tag_rejects_reused_ref_or_image(self):
        bridge = self.tag_bridge()
        first, = self.series.portions
        data = bridge.materials[first.plan.sha256]
        original, = data.spec.entries
        session = replace(first.session, session_id="e"*32, journal_id="f"*32)
        quote = pod.QuotePlan(**self.initial["quote"]["plan"])
        for entry, reason in ((replace(original, image_sha256=digest("new")), "duplicate tag ref"),
                              (replace(original, ref="2"*32), "already paid")):
            plan = replace(first.plan, session_id=session.session_id, inputs=(entry.commitment,))
            second = replace(first, session=session, plan=plan, ref="d"*32)
            spec = Inference(plan, (entry,), data.spec.profiles)
            bridge.materials[plan.sha256] = replace(data, spec=spec)
            self.series = replace(self.series, portions=(first, second))
            self.cuda_fixture(bridge)
            with self.assertRaisesRegex(pod.Blocked, reason):
                preflight(self.series, bridge, quote, set())

    def test_cuda_search_scope_order_and_paid_profiles(self):
        bridge = self.tag_bridge()
        base, = self.series.portions
        data = bridge.materials[base.plan.sha256]
        entries = tuple(Original(f"{i:032x}", hashlib.sha256(bytes([i])).hexdigest(), 1, "png", 1, 1)
                        for i in range(100))
        sources = {}
        for i, entry in enumerate(entries):
            source = self.root / f"input-{i}"
            source.write_bytes(bytes([i]))
            sources[entry.commitment] = source
        quote = pod.QuotePlan(**self.initial["quote"]["plan"])

        def part(i, model, profiles=None):
            profiles = profiles or (dict(data.spec.profiles[0], name=f"variant{i}",
                                         tagger=dict(model=model, weights_sha256=digest(model))),)
            session = replace(base.session, session_id=f"{i:032x}", journal_id=f"{i:032x}", role="search")
            plan = replace(base.plan, session_id=session.session_id, role="search", partition="search",
                           split_sha256=digest("split"), inputs=tuple(e.commitment for e in entries),
                           ends=schedule(entries), profiles_sha256=digest(profiles))
            spec = Inference(plan, entries, profiles)
            bridge.materials[plan.sha256] = replace(data, spec=spec, sources=sources)
            return replace(base, session=session, plan=plan, grant="grant", run="a"*32, ref=f"{i:032x}")

        a, b = part(1, "wd"), part(2, "other")
        self.series = replace(self.series, portions=(a, b), split="c"*32)
        self.cuda_fixture(bridge)
        for changed in (replace(b, grant="other"), replace(b, run="b"*32),
                        replace(b, plan=replace(b.plan, inputs=b.plan.inputs[::-1]))):
            with self.assertRaisesRegex(pod.Blocked, "search scope"):
                preflight(replace(self.series, portions=(a, changed)), bridge, quote, set())
        with self.assertRaisesRegex(pod.Blocked, "already paid"):
            preflight(replace(self.series, portions=(a, part(3, "wd"))), bridge, quote, set())
        profile, = bridge.manifest(a).profiles
        filtered = dict(profile, name="filter", full=dict(gen_threshold=.9, char_threshold=.8))
        shared = part(7, "wd", (profile, filtered))
        self.assertEqual(paid_inputs(shared, bridge.manifest(shared)), paid_inputs(a, bridge.manifest(a)))
        with self.assertRaisesRegex(pod.Blocked, "duplicate search profile"):
            preflight(replace(self.series, portions=(shared, b)), bridge, quote, set())
        alias = dict(profile, name="alias", full=dict(gen_threshold=.9, char_threshold=.8),
                     tagger=dict(profile["tagger"], model="alias", labels_sha256=a.plan.vocabulary_sha256,
                                 preprocess={"size": 224}))
        duplicate = part(4, "wd", (profile, alias))
        with self.assertRaisesRegex(pod.Blocked, "duplicate search profile"):
            preflight(replace(self.series, portions=(duplicate, b)), bridge, quote, set())
        with self.assertRaisesRegex(pod.Blocked, "already paid"):
            preflight(replace(self.series, portions=(a, part(5, "wd", (alias,)))), bridge, quote, set())
        with self.assertRaisesRegex(pod.Blocked, "ambiguous"):
            unpinned = part(6, "wd", (dict(profile, tagger=dict(model="wd")),))
            preflight(replace(self.series, portions=(a, unpinned)), bridge, quote, set())
        detector = dict(name="person", kind="yolo", model_path="person.pt", confidence=.4, classes=[0])
        ambiguous = part(8, "wd", (dict(profile, detectors=[detector]),))
        with self.assertRaisesRegex(pod.Blocked, "ambiguous CUDA detector"):
            preflight(replace(self.series, portions=(a, ambiguous)), bridge, quote, set())
        with self.assertRaisesRegex(pod.Blocked, "missing search access"):
            preflight(self.series, bridge, quote, set())
        bridge.catalog = MagicMock(data=self.root)
        access_path = self.root / "optimizer-access.json"
        versions = dict.fromkeys(("models", "rules", "code", "metric_policy"), digest("version"))
        grant = dict(token_sha256=digest("token"), pod_only=True, split_id=self.series.split, versions=versions)
        config = dict(schema_version=1, operator_token_sha256=digest("operator"), grants={"grant": grant})
        access_path.write_text(json.dumps(config))
        bridge.access = pod_api.access_from_storage(bridge.catalog)
        rows = [(dict(image_sha256=e.image_sha256), e.ref) for e in entries]
        record = dict(body='{"pod_preparation":true}', manifest_digest=a.plan.split_sha256)
        from manager.optimizer_data import AccessContext
        with patch("manager.pod_api.run_access_in_transaction",
                   return_value=(AccessContext("queue", self.series.split, a.run), a.run)) as authorize, \
                patch("manager.optimizer_data._split", return_value=record), \
                patch("manager.optimizer_data._bound_run"), \
                patch("manager.optimizer_data.assert_search_open"), \
                patch("manager.optimizer_data._eligible_frames", return_value=rows):
            paid, _, _ = preflight(self.series, bridge, quote, set())
            self.assertIsNot(authorize.call_args.args[0], bridge.access)
            self.assertTrue(set(paid[a.ref]).isdisjoint(paid[b.ref]))
            rows.append((dict(image_sha256=digest(101)), "d"*32))
            with self.assertRaisesRegex(pod.Blocked, "incomplete search"):
                preflight(self.series, bridge, quote, set())
            rows.pop()
            grant["pod_only"] = False
            access_path.write_text(json.dumps(config))
            client = Mock(approval=pod_api.Approval(bridge.catalog, None, (), {}, bridge.access))
            with patch("audit.pod_session_manager.upload") as put, \
                    patch("manager.pod_archive.import_archive") as archive:
                with self.assertRaises(pod_client.Denied):
                    asyncio.run(bridge.activate("runtime", a, a.session.deadline))
                with self.assertRaises(pod_client.Denied):
                    asyncio.run(bridge.inputs(client, a, a.session.deadline))
                with self.assertRaises(pod_client.Denied):
                    asyncio.run(bridge.archive(client, a, a.session.deadline))
                put.assert_not_called()
                archive.assert_not_called()
                self.assertFalse(self.events)
            access_path.unlink()
            with self.assertRaises(pod_client.Denied):
                preflight(self.series, bridge, quote, set())

    def test_revoke_between_active_and_replace_blocks_before_ssh(self):
        part = self.series.portions[0]
        guard = pod.Window(self.r, self.initial, self.series, dict(upload=0, download=0))
        guard.part = part
        guard.lease = self.lease.exclusive()
        client = Mock(lease=guard.lease, session=part.session)
        client.transport = pod.MeteredSSH(**asdict(self.ssh), guard=guard, owner=guard.lease,
                                          client=client, portion=part)
        replace_file = pod.os.replace

        def interleave(source, target):
            if target == self.lease.path:
                self.assertTrue(guard.lease.active(part.session))
                self.lease.revoke(part.session)  # independent writer without owner secret
            replace_file(source, target)

        with patch.object(guard, "supervise"), patch.object(pod.SSHTransport, "response") as wire:
            guard.checkpoint(issue=True)
            with patch.object(pod.os, "replace", interleave), self.assertRaises(pod.Blocked):
                client.transport.request("GET", "/v1/health")
            self.assertTrue(json.loads(self.lease.path.read_bytes())["active"])
            self.assertFalse(guard.lease.active(part.session))
            with self.assertRaises(pod.Blocked):
                client.transport._before_write()
            with self.assertRaises(pod.Blocked):
                guard.checkpoint(issue=True)
            wire.assert_not_called()
            self.assertFalse(self.lease.revoked(replace(part.session, generation=2)))

    def bridge_run(self, losses, revoke=False, at_post=False, cuda=None):
        bridge = self.tag_bridge()
        if cuda:
            self.cuda_fixture(bridge, cuda)
        part, = self.series.portions
        if losses:
            part = replace(part, input_retries=1)
            self.series = replace(self.series, portions=(part,))
        session, plan = part.session, part.plan
        raw = b"synthetic"
        stale = pod_api.configured_client(self.root)
        calls = []
        keys = set()
        original = pod.SSHTransport.response
        proc = MagicMock()
        proc.__enter__.return_value = proc

        def spawn(*args, **kwargs):
            pod.GuardLease(self.root/"pod-lease.json").revoke(session)
            return proc

        @contextmanager
        def response(transport, method, path, headers, blocks, size, seconds):
            calls.append(method)
            if method == "PUT" and revoke:
                with original(transport, method, path, headers, blocks, size, seconds) as reply:
                    yield reply
                return
            transport._before_write()
            body = b"".join(blocks)
            if method == "PUT":
                self.assertEqual(body, raw)
                with self.assertRaises(pod_client.Denied):
                    pod_api.configured_client(self.root)
                self.assertFalse(stale.lease.active(session))
                with self.assertRaises(pod_client.Denied):
                    stale.transport.request("GET", "/v1/health")
                with self.assertRaises(TimeoutError):
                    stale.call(part.ref, "submit")
                yield SimpleNamespace(status=204)
                return
            if path in ("/v1/inputs/health", "/v1/jobs"):
                h = dict(row.split(": ", 1) for row in headers.splitlines())
                keys.add(h["Idempotency-Key"])
            if path == ("/v1/jobs" if at_post else "/v1/inputs/health") and calls.count("PUT") <= losses:
                proof = digest([session.journal_id, plan.sha256, h["Idempotency-Key"], h["X-Input-Probe"]])
                yield SimpleNamespace(status=412, length=0,
                                      read=lambda n: json.dumps(dict(not_submitted=proof)).encode())
                return
            if path.endswith("health"):
                reply = dict(**session.identity(), protocol=PROTOCOL, ready=True)
            elif path.endswith("result"):
                reply = dict(job_id="1"*32, plan_sha256=plan.sha256, result={"size": 20})
            else:
                self.assertEqual(json.loads(body), plan.request(session.journal_id))
                reply = dict(job_id="1"*32, completed=1, total=1, state="completed")
            yield SimpleNamespace(status=200, read=lambda n: json.dumps(reply).encode(), length=0)

        with patch.object(pod.SSHTransport, "response", response), patch("subprocess.Popen", side_effect=spawn), patch(
                "manager.pod_archive.import_archive",
                return_value=dict(plan=plan.sha256, journal=session.journal_id,
                                  link=dict(schema=V2, archive=plan.sha256))) as archive:
            def execute():
                return pod.run_series(self.r, self.initial, self.series, catalog=self.root, endpoint=self.ssh,
                                      operator=bridge, approval=self.series.approval(self.initial))
            if cuda in ("lost", "changed", "activate", "warm"):
                with self.assertRaises(pod.Blocked if cuda == "changed" else TimeoutError):
                    execute()
                report = json.loads(next(self.path.glob("summary-*")).read_bytes())
                closing = cuda in ("lost", "changed")
                self.assertEqual(report["cuda_unknown"], "close" if closing else cuda)
                self.assertNotIn("activation_failed", report)
                self.assertNotIn("cuda_close", report)
                self.assertEqual(self.events.count("close"), int(closing))
                self.assertEqual(calls.count("POST"), int(closing))
                self.assertEqual(self.fake.calls, ["create", "stop"])
                with self.assertRaisesRegex(pod.Blocked, "unresolved CUDA"):
                    pod.next_position(self.path, report["confirmed"])
                return
            if revoke or losses == 2:
                with self.assertRaises(pod_client.Denied if revoke else pod.Blocked):
                    execute()
                if revoke:
                    proc.kill.assert_called_once()
                    proc.stdin.write.assert_not_called()
                else:
                    self.assertEqual(calls, ["GET", "PUT", "GET"]*2)
                self.assertEqual(self.fake.calls, ["create", "stop"])
                return
            report = execute()
        self.assertEqual(len(keys), 1)
        first = ["GET", "PUT", "GET"] + (["POST"] if at_post else [])
        self.assertEqual(calls, first*losses + ["GET", "PUT", "GET", "POST", "GET", "GET"])
        self.assertGreater(report["download"], 6 * 65536)
        self.assertTrue(report["success"])
        if cuda:
            self.assertEqual(self.events, ["deliver", "warm", "activate", "close"])
            self.assertEqual(self.fake.calls, ["create", "stop"])
            closed = next(self.path.glob("cuda-close-*"))
            self.assertEqual(report["cuda_close"], digest(json.loads(closed.read_bytes())))
            pod.next_position(self.path, report["confirmed"])
        archive.assert_called_once()
        self.assertEqual(archive.call_args.kwargs["schema"], V2)
        cached = pod_api.configured_client(self.root)
        self.assertIsNone(cached.transport)
        self.assertEqual(cached.call(part.ref, "result")["result"], {"size": 20})
        return bridge

    def test_v2_only_no_downgrade(self):
        import asyncio

        bridge = self.tag_bridge()
        part, = self.series.portions
        pin = part.plan.sha256
        data = bridge.materials[pin]
        for bad in (replace(data, schema=V1), replace(data, schema=None),
                    replace(data, versions_sha256=digest("wrong version"))):
            bridge.materials[pin] = bad
            with self.assertRaises(pod.Blocked):
                bridge.manifest(part)
        bridge.materials[pin] = data
        with patch("manager.pod_archive.import_archive", side_effect=ValueError) as call:
            with self.assertRaises(ValueError):
                asyncio.run(bridge.archive(Mock(), part, part.session.deadline))
            call.assert_called_once()
            self.assertEqual(call.call_args.kwargs["schema"], V2)
        search = replace(part.plan, role="search", partition="search", split_sha256=digest("sealed"))
        member = replace(part, plan=search, session=replace(part.session, role="search"), grant="fixture")
        spec = Inference(search, data.spec.entries, data.spec.profiles)
        bridge.materials[search.sha256] = replace(data, spec=spec)
        receipt = dict(plan=search.sha256, journal=member.session.journal_id,
                       link=dict(schema=V1, archive=search.sha256))
        approval = pod_api.Approval(Mock(), None, (), {})
        with patch("manager.pod_archive.import_archive", return_value=receipt) as call, \
                patch("audit.pod_session_manager._search_access"):
            with self.assertRaises(pod.Blocked):
                asyncio.run(bridge.archive(Mock(session=member.session, approval=approval), member, member.session.deadline))
            call.assert_called_once()
            self.assertEqual(call.call_args.kwargs["schema"], V2)

    def test_operator_lease_excludes_fresh_process(self):
        self.tag_bridge()
        part, = self.series.portions
        lease = pod.GuardLease(self.root / "pod-lease.json").exclusive()
        pod.write(lease.path, dict(active=True, operator=lease.owner, session=asdict(part.session),
                                   until=int(time.time())+50))
        self.assertTrue(lease.active(part.session))
        code = """import sys
from pathlib import Path
from manager.pod_api import configured_client
from manager.pod_client import Denied
try:
    configured_client(Path(sys.argv[1]))
except Denied:
    sys.exit(0)
sys.exit(1)
"""
        subprocess.run([sys.executable, "-B", "-c", code, str(self.root)], timeout=10, check=True)

    def test_overlapping_regrouped_inputs_ref_change(self):
        bridge = self.tag_bridge()
        part, = self.series.portions
        spec = bridge.manifest(part)
        a = spec.entries[0]
        b = replace(a, ref="2"*32, image_sha256=digest("B"))
        c = replace(a, ref="3"*32, image_sha256=digest("C"))
        quote = pod.QuotePlan(**self.initial["quote"]["plan"])

        def group(entries, generation, paid, profiles=spec.profiles):
            plan = replace(part.plan, generation=generation, inputs=tuple(e.commitment for e in entries),
                           ends=(2,), profiles_sha256=digest(profiles))
            p = replace(part, plan=plan, session=replace(part.session, generation=generation))
            m = Inference(plan, entries, profiles)
            return preflight(replace(self.series, portions=(p,)), Mock(manifest=lambda _: m), quote, paid)

        paid, _, _ = group((a, b), 1, set())
        with self.assertRaisesRegex(pod.Blocked, "already paid"):
            group((replace(b, ref="4"*32), c), 2, set(paid[part.ref]))
        renamed = dict(spec.profiles[0], name="renamed", full=dict(gen_threshold=0.8, char_threshold=0.6))
        with self.assertRaisesRegex(pod.Blocked, "already paid"):
            group((b, c), 2, set(paid[part.ref]), (renamed,))
        group((b, c), 2, set(paid[part.ref]), (dict(renamed, tagger=dict(model="other")),))

    def test_archive_budget_refuses_before_delivery(self):
        bridge = self.tag_bridge()
        part, = self.series.portions
        maximum = 6 << 20
        self.assertEqual(exchange(archive=maximum)[1], 2*maximum + 131072)
        self.series = replace(self.series, portions=(replace(part, archive_bytes=maximum),))
        quote = replace(pod.QuotePlan(**self.initial["quote"]["plan"]), download_bytes=10 << 20)
        with self.assertRaisesRegex(pod.Blocked, "traffic"):
            self.series.validate(quote, self.initial["deadline"])
        with self.assertRaisesRegex(pod.Blocked, "traffic"):
            preflight(self.series, bridge, quote, set())
        with self.assertRaisesRegex(pod.Blocked, "traffic"):
            preflight(self.series, bridge, replace(quote, download_bytes=2*exchange(archive=maximum)[1]), set())
        self.assertFalse(self.events)

    def release(self):
        summary = json.loads(next(self.path.glob("summary-*")).read_bytes())
        return release_unsent(self.r, self.initial, self.series, catalog=self.root,
                              directory=self.directory(self.series.portions[0]), summary_sha256=digest(summary))

    def test_proven_failed_activation_only(self):
        self.mode = "idle"
        with self.assertRaisesRegex(pod.Blocked, "idle"):
            self.execute()
        pin = self.release()
        self.assertEqual(pin, digest(json.loads(next(self.path.glob("unsent-*")).read_bytes())))
        self.assertEqual(pod.next_position(self.path, ()), set())

    def test_changed_ledger_prevents_release(self):
        self.mode = "idle"
        with self.assertRaises(pod.Blocked):
            self.execute()
        with sqlite3.connect(self.directory(self.series.portions[0]) / "pod-jobs.sqlite") as db:
            db.execute("UPDATE jobs SET sent=1")
        db.close()
        with self.assertRaises(pod.Blocked):
            self.release()
        self.assertTrue((self.path / "claim-0").exists())

    def test_unknown_never_releases_even_with_pristine_local_fixture(self):
        self.mode = "lost"
        with self.assertRaises(pod.Blocked):
            self.execute()
        with self.assertRaises(pod.Blocked):
            self.release()
        self.assertTrue((self.path / "claim-0").exists())

    def test_incomplete_claim_history_or_wrong_pin_prevents_release(self):
        self.mode = "idle"
        with self.assertRaises(pod.Blocked):
            self.execute()
        with self.assertRaises(pod.Blocked):
            release_unsent(self.r, self.initial, self.series, catalog=self.root,
                           directory=self.directory(self.series.portions[0]), summary_sha256=digest("wrong"))
        claim = self.path / "claim-0"
        claim.write_text(json.dumps(dict(json.loads(claim.read_bytes()), pristine=digest("replacement"))))
        with self.assertRaises(pod.Blocked):
            self.release()
        self.assertTrue(claim.exists())

    def test_no_release_without_verified_stop(self):
        self.mode = "idle"
        with patch.object(pod, "stopped", side_effect=TimeoutError), self.assertRaises(pod.Blocked):
            self.execute()
        with self.assertRaises(pod.Blocked):
            self.release()

"""3.1.2: disposable rental and Manager journals, no provider, SSH or GPU.

Docker exercises the pinned prepare launch. Python exercises a provisioned
standalone tag plan at the deliver-only boundary, NOT a paid launch adapter.
The negative launch test keeps that distinction observable.
"""
from contextlib import ExitStack, nullcontext, redirect_stdout
from dataclasses import asdict, replace
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from manager import pod_client
from manager.optimizer_contract import validate_profile
from wdv3_server import lifecycle
from wdv3_server.contract import PROTOCOL, Plan, digest
from wdv3_server.inference import Inference
from wdv3_server.manifest import LIMITS, Original
from wdv3_server.receipts import Challenge, Environment, Preparation
from . import pod_session as pod
from . import remote_rental as rental
from .pod_deploy import LinuxPrepare, WIRE
from .pod_standalone_bundle import TARGET
from .pod_standalone_ssh import _plan
from .test_remote_rental import Fake, RESTARTABLE


QUOTE = replace(RESTARTABLE, prepare_s=40, work_s=100, export_s=30,
                download_bytes=200_000_000, budget_kop=300, expected_traffic_kop_gb=3)


def provider(fake):
    return rental.GPU(fake, prefix_matches=lambda value: value == "fixture")


class BillingProvider(Fake):
    final_cost = 13

    def __call__(self, path, body=None, key=None):
        response = super().__call__(path, body, key)
        if path == "/mcp" and body["method"] == "tools/call" and self.calls[-1] == "stop":
            # A cached pre-Stop read (7 kop) must not pass as reconciliation.
            self.nodes[0]["cost_so_far_kop"] = self.final_cost
        return response


def watch_process(path, pipe):
    """Step the production monitor in a different OS process, even on Windows.

    Only the simulated provider snapshot and wall time cross the pipe. Both
    owners use the same journal and real exclusive locks, never a forged PID.
    """
    fake = BillingProvider()
    now, fake.nodes, fake.final_cost = pipe.recv()
    monitor = rental.Rental(provider(fake), path, lambda: now)

    def next_cycle(delay):
        nonlocal now
        pipe.send((fake.nodes, fake.calls))
        fake.calls.clear()
        now, fake.nodes, fake.final_cost = pipe.recv()
        if now is None:
            raise SystemExit(0)

    # Step only the loop's sleep. watch() owns both locks and exit cleanup.
    with pipe, redirect_stdout(io.StringIO()), patch.object(rental, "time", wraps=time) as clock:
        clock.sleep.side_effect = next_cycle
        monitor.watch()


def lost_owner(path, channel):
    """Crash inside guard: neither guard.__exit__ nor Python cleanup may Stop."""
    now = channel.recv()
    fake = BillingProvider()
    owner = rental.Rental(provider(fake), path, lambda: now)
    terms = owner.terms("create", QUOTE)
    initial = owner.apply(terms, "create " + rental.digest(terms))
    fake.nodes[0]["cost_so_far_kop"] = 7
    channel.send(fake)
    if channel.recv() != initial["session"]:
        raise AssertionError("watch verified another session")
    with owner.guard(expected=owner._binding(initial)):
        channel.send(fake)
        os._exit(17)


def autonomous_watch(path, channel, boundary):
    """The owner is the only peer. After EOF only the watch loop drives time."""
    now = time.time()
    fake = BillingProvider()
    monitor = rental.Rental(provider(fake), path, lambda: now)
    cycles = 0

    def sleep(delay):
        nonlocal cycles, now
        cycles += 1
        if cycles == 1:
            # First heartbeat authorizes Create, not claim.
            channel.send(now)
            snapshot = channel.recv()
            fake.nodes, fake.calls = snapshot.nodes, snapshot.calls
            return
        if cycles == 2:
            with monitor.locked() as state:
                if state.get("watch_startup") or state["status"] != "running":
                    raise AssertionError("startup was not verified")
                session = state["session"]
            channel.send(session)
            snapshot = channel.recv()
            try:
                channel.recv()
            except EOFError:
                channel.close()
            else:
                raise AssertionError("unexpected command after claim")
            fake.nodes, fake.calls = snapshot.nodes, snapshot.calls
            return
        if cycles == 3:
            with monitor.locked() as state:
                if state["status"] != "running" or state["claimed"] != state["session"]:
                    raise AssertionError("no live claimed rental after owner loss")
                if boundary == "deadline":
                    now = state["deadline"] - QUOTE.stop_s - rental.STOP_MARGIN
                else:
                    fake.nodes[0]["cost_so_far_kop"] = 259
                    fake.final_cost = 265
            return
        # Capture BEFORE watch's finally: a cleanup Stop cannot satisfy the test.
        with monitor.locked() as state:
            evidence = dict(state=state, calls=fake.calls, node=fake.nodes[0], now=now)
        path.with_suffix(".json").write_text(json.dumps(evidence), encoding="utf-8")
        raise SystemExit(0)

    with channel, redirect_stdout(io.StringIO()), patch.object(rental, "time", wraps=time) as clock:
        clock.sleep.side_effect = sleep
        monitor.watch()


def cleanup_process(process):
    if process.is_alive():
        process.kill()
        process.join(3)
    if process.is_alive():
        raise TimeoutError("fixture process did not exit")
    process.close()


def check_watched_stop(case, state, node, calls, reason, cost):
    case.assertEqual(calls, ["create", "stop"])
    case.assertEqual((node["status"], node["desired_state"], node["cost_so_far_kop"]),
                     ("stopped", "stopped", cost))
    case.assertEqual((state["reason"], state["status"], state["observed"], state["desired"]),
                     (reason, "stopped", "stopped", "stopped"))
    case.assertIsNone(state["pending"])
    case.assertFalse(state.get("billing_unverified"))
    case.assertEqual((state["initial_cost"], state["cost_kop"], state["disk_kop_h"], state["disk_kop_day"]),
                     (0, cost, 10, 240))


class AutonomousWatch(unittest.TestCase):
    def test_owner_crash_without_parent_commands(self):
        ctx = multiprocessing.get_context("spawn")
        for boundary, cost in (("deadline", 13), ("budget", 265)):
            with self.subTest(boundary=boundary), TemporaryDirectory() as directory, ExitStack() as cleanup:
                path = Path(directory) / "rental"
                left, right = ctx.Pipe()
                end = time.monotonic() + 30
                with left, right:
                    owner = ctx.Process(target=lost_owner, args=(path, left), daemon=True)
                    watch = ctx.Process(target=autonomous_watch, args=(path, right, boundary), daemon=True)
                    for process in (owner, watch):
                        process.start()
                        cleanup.callback(cleanup_process, process)
                for process, code in ((owner, 17), (watch, 0)):
                    process.join(max(0, end - time.monotonic()))
                    self.assertFalse(process.is_alive(), "owner/watch timeout")
                    self.assertEqual(process.exitcode, code)
                evidence = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                state = evidence["state"]
                self.assertEqual(state["claimed_watch"][-2], watch.pid)
                self.assertEqual(state["claimed"], state["session"])
                remaining = state["deadline"] - evidence["now"]
                if boundary == "deadline":
                    self.assertEqual(remaining, QUOTE.stop_s + rental.STOP_MARGIN)
                else:
                    self.assertGreater(remaining, QUOTE.stop_s + rental.STOP_MARGIN)
                check_watched_stop(self, state, evidence["node"], evidence["calls"], boundary, cost)


class RentalCases:
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.now = time.time()
        self.fake = BillingProvider()
        self.r = rental.Rental(provider(self.fake), self.root / "rental", lambda: self.now)
        self.terms = self.r.terms("create", QUOTE)
        self.consent = "create " + rental.digest(self.terms)
        self.events = []
        self.failure = ""
        self.enterContext(patch("audit.pod_session.asyncio.sleep", autospec=True))
        self.enterContext(patch("Scripts.low_ram_monitor.LowRamMonitor.preflight", return_value={"ok": True}))

    def watch(self):
        if not hasattr(self, "pipe"):
            ctx = multiprocessing.get_context("spawn")
            self.pipe, child = ctx.Pipe()
            process = ctx.Process(target=watch_process, args=(self.r.path, child), daemon=True)
            process.start()
            child.close()
            self.addCleanup(self.close_watch, process)
            self.pid = process.pid
        self.pipe.send((self.now, self.fake.nodes, self.fake.final_cost))
        self.assertTrue(self.pipe.poll(30), "watch did not respond")
        self.fake.nodes, calls = self.pipe.recv()
        self.fake.calls.extend(calls)
        return calls

    def close_watch(self, process):
        try:
            if process.is_alive():
                self.pipe.send((None, self.fake.nodes, self.fake.final_cost))
        finally:
            self.pipe.close()
            process.join(5)
            code = process.exitcode
            cleanup_process(process)
            self.assertEqual(code, 0)

    def create(self):
        self.watch()
        self.initial = self.r.apply(self.terms, self.consent)
        self.assertEqual(self.watch(), [])
        with self.r.locked() as state:
            self.assertEqual(state["session"], self.initial["session"])
            self.assertNotIn("watch_startup", state)
            self.initial = state.copy()
        self.assertEqual(self.initial["watch"]["pid"], self.pid)
        self.fake.nodes[0]["ssh"]["user"] = "operator"
        self.fake.nodes[0]["cost_so_far_kop"] = 7
        pin = self.root / "hosts"
        pin.write_text("host ssh-ed25519 AAAA", encoding="ascii")
        identity = self.root / "data"
        identity.write_bytes(b"fixture")
        self.endpoint = pod.SSHTransport("host", "operator", 22, 8189, identity, pin, "fixture")
        self.build(Original("1"*32, digest("input"), 10, "png", 2, 2))

    def configure(self, spec, image, resources):
        self.spec = spec
        plan = spec.plan
        session = pod.Session(PROTOCOL, self.endpoint.node, plan.session_id, 1, "e"*32,
                              plan.role, 10, 1, int(self.now) + 120)
        ref, = pod_client.provision(self.root / "pod-jobs.sqlite", session, [pod_client.Plan(plan.sha256, 1)])
        self.part = pod.Portion(session, plan, ref, archive_bytes=1024, max_polls=3)
        self.series = pod.Series(digest("campaign"), (self.part,), image, resources,
                                 4*WIRE, 4*WIRE, 20, 10, 4096, 1 << 30)

    def directory(self, part):
        return self.root

    def manifest(self, part):
        return self.spec

    def check_claim(self, binding):
        self.assertEqual(self.watch(), [])
        with self.r.locked() as state:
            self.assertEqual(state["claimed"], binding["session"])
            self.assertEqual(state["claimed_watch"][-2], self.pid)
            self.assertEqual(state["installation"]["bytes"], self.series.install_bytes)
        with self.assertRaises(pod.Blocked), self.r.guard(expected=self.r._binding(self.initial)):
            self.fail("competing claim")
        self.assertEqual(self.fake.calls, ["create"])

    async def activate(self, runtime, part, deadline):
        if self.failure == "idle":
            self.enterContext(patch.object(pod.Window, "now", return_value=deadline))
        if part.plan.role == "prepare":
            runtime = await self.deployment.activate(runtime, part, deadline)
        lease = pod.GuardLease(self.root / "pod-lease.json")
        client = Mock(session=part.session, lease=lease, transport=self.endpoint)
        client.call.side_effect = self.call
        client.approval.campaign.requests = [self.spec]
        client.approval.campaign.inventory.commitment = self.series.campaign
        client.approval.catalog.open.return_value = nullcontext(None)
        client.preparation_envelope.return_value = dict(job_id=part.ref)
        return runtime, client

    async def inputs(self, client, part, deadline):
        self.assertTrue(client.lease.active(part.session))

    def call(self, ref, action, **kwargs):
        self.events.append(action)
        if self.failure == "cancel":
            raise KeyboardInterrupt
        if self.failure == "disconnect":
            raise ConnectionResetError
        return dict(ref=ref, link="online", state="running" if action == "submit" else "completed",
                    completed=1, total=1, result=dict(size=10))

    def export(self, *args, **kwargs):
        self.events.append("export")
        if self.failure == "export":
            raise OSError("export failed")
        return digest("receipt")

    def execute(self, approval=None):
        self.approval = approval or self.series.approval(self.initial)
        return pod.run_series(self.r, self.initial, self.series, catalog=self.root,
                              endpoint=self.endpoint, operator=self, approval=self.approval)

    def check_stop(self, reason):
        self.assertEqual(self.fake.calls, ["create", "stop"])
        with self.r.locked() as state:
            self.assertEqual(state["reason"], reason)
            self.assertEqual(state["status"], "stopped")
            self.assertIsNone(state["pending"])
            self.assertEqual(state["cost_kop"], 13)
        path = self.root / ("pod-" + self.series.campaign) / ("summary-" + self.approval)
        if not path.exists():
            path, = self.root.glob("pod-failure-*")
        report = json.loads(path.read_bytes())
        self.assertEqual(report["approval"], self.approval)
        self.assertTrue(report["stopped"] and report["billing_verified"])
        self.assertEqual((report["observed"], report["desired"]), ("stopped", "stopped"))
        self.assertEqual((report["initial_cost"], report["cost_kop"]), (0, 13))
        self.assertEqual((report["disk_kop_h"], report["disk_kop_day"]), (10, 240))
        self.assertEqual(report["success"], reason == "complete")
        if "stop_deadline" in report:
            self.assertLess(report["stop_checked"], report["stop_deadline"])
            self.assertLessEqual(report["stop_deadline"], self.initial["deadline"] - pod.STOP_MARGIN)
        return report

    def test_create_gates(self):
        q = self.terms["quote"]
        # 290 s -> 5 min at 611 kop/h, 2+1 decimal GB, one hour retained.
        self.assertEqual((q["minutes"], q["running_kop_h"], q["transfer_kop"],
                          q["storage_kop"], q["total_kop"]), (5, 611, 9, 11, 71))
        with self.assertRaisesRegex(pod.Blocked, "Budget"):
            self.r.terms("create", replace(QUOTE, budget_kop=70))
        with self.assertRaisesRegex(pod.Blocked, "independent watch"):
            self.r.apply(self.terms, self.consent)
        self.watch()
        with self.assertRaisesRegex(pod.Blocked, "digest"):
            self.r.apply(self.terms, "")
        self.fake.offer["price"]["on_demand_kop_h"] += 1
        with self.assertRaisesRegex(pod.Blocked, "Changed terms"):
            self.r.apply(self.terms, self.consent)
        self.assertEqual(self.fake.calls, [])

    def test_wrong_series_approval(self):
        self.create()
        with self.assertRaisesRegex(pod.Blocked, "unapproved session"):
            self.execute(digest("other"))
        self.assertFalse(self.events)
        self.check_stop("failure")

    def test_poll_traffic_rejected_before_delivery(self):
        self.create()
        self.series = replace(self.series, portions=(replace(self.part, max_polls=1000),))
        with self.assertRaisesRegex(pod.Blocked, "traffic budget"):
            self.execute()
        self.assertFalse(self.events)
        self.check_stop("failure")

    def test_watch_owns_stop_at_reserve(self):
        self.create()
        with self.r.guard(expected=self.r._binding(self.initial)):
            self.now = self.initial["deadline"] - QUOTE.stop_s - pod.STOP_MARGIN
            self.assertEqual(self.watch(), ["stop"])
            with self.r.locked() as state:
                check_watched_stop(self, state, self.fake.nodes[0], self.fake.calls, "deadline", 13)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_watch_includes_transfer_storage_and_stop_in_budget(self):
        self.create()
        # 120 s Stop at actual 605 kop/h -> 21 kop; transfer + storage = 20.
        self.fake.nodes[0]["cost_so_far_kop"] = 259
        self.fake.final_cost = 265
        self.assertEqual(self.watch(), ["stop"])
        with self.r.locked() as state:
            check_watched_stop(self, state, self.fake.nodes[0], self.fake.calls, "budget", 265)

    def test_running_tariff_blocks_claim(self):
        self.create()
        self.fake.nodes[0]["price"]["running_kop_h"] = 612
        with self.assertRaisesRegex(pod.Blocked, "Session unavailable"):
            self.execute()
        self.assertFalse(self.events)
        self.assertEqual(self.fake.calls, ["create", "stop"])
        with self.r.locked() as state:
            self.assertNotIn("claimed", state)
            self.assertEqual((state["status"], state["cost_kop"]), ("stopped", 13))

    def test_missing_final_cost_blocks_success(self):
        self.missing_final_cost(pod.Blocked, "billing")

    def test_export_failure_with_unknown_billing(self):
        self.failure = "export"
        report = self.missing_final_cost(OSError, "export failed")
        self.assertEqual(self.events[-2:], ["result", "export"])
        self.assertEqual(report["original_error"], "OSError")
        self.assertEqual(report["confirmed"], [])
        self.assertFalse((self.root / ("pod-" + self.series.campaign) / "receipt-0").exists())

    def missing_final_cost(self, error, message):
        self.create()
        self.fake.final_cost = None
        # Advance only the reconciliation retry clock, not the guard or work.
        clock = SimpleNamespace(time=time.time, monotonic=time.monotonic)

        def expire(delay):
            clock.monotonic = lambda: time.monotonic() + QUOTE.stop_s

        clock.sleep = expire
        with patch("audit.remote_cohort_session.time", clock), self.assertRaisesRegex(error, message):
            self.execute()
        self.assertEqual(self.fake.calls, ["create", "stop"])
        with self.r.locked() as state:
            self.assertEqual(state["status"], "stopped")
            self.assertEqual(state["reason"], "failure" if self.failure else "complete")
            self.assertTrue(state["billing_unverified"])
        path = self.root / ("pod-" + self.series.campaign) / ("summary-" + self.approval)
        report = json.loads(path.read_bytes())
        self.assertFalse(report["success"])
        self.assertFalse(report["billing_verified"])
        self.assertEqual((report["observed"], report["desired"]), ("stopped", "stopped"))
        self.assertEqual(report["stop_error"], "TimeoutError")
        return report

    def test_success(self):
        self.create()
        report = self.execute()
        self.assertEqual(report, self.check_stop("complete"))
        self.assertEqual(self.events, ["deliver", "submit", "status", "result", "export"])
        self.assertEqual(len(report["confirmed"]), 1)
        self.assertEqual(report["stop_deadline"] - report["work_finished"], QUOTE.stop_s)

    def failed(self, failure, error, message=""):
        self.create()
        self.failure = failure
        with self.assertRaisesRegex(error, message):
            self.execute()
        report = self.check_stop("cancel" if failure == "cancel" else "failure")
        self.assertEqual(report["original_error"], error.__name__)
        self.assertEqual(report["confirmed"], [])

    def test_cancel(self):
        self.failed("cancel", KeyboardInterrupt)
        self.assertEqual(self.events, ["deliver", "submit"])

    def test_disconnect(self):
        self.failed("disconnect", pod.Blocked, "connection lost")
        self.assertEqual(self.events, ["deliver", "submit", "status", "status"])

    def test_export_failure(self):
        self.failed("export", OSError, "export failed")
        self.assertEqual(self.events[-2:], ["result", "export"])

    def test_idle(self):
        self.failed("idle", pod.Blocked, "idle limit")
        self.assertEqual(self.events, ["deliver"])


class PythonStandalone(RentalCases, unittest.TestCase):
    def build(self, entry):
        profile = validate_profile(dict(schema_version=1, name="ready", detectors=[],
            tagger=dict(model="vit", labels_sha256=digest("labels"), weights_sha256=digest("wd")),
            full=dict(gen_threshold=.6, char_threshold=.7)))
        root, sid = "/home/operator", "a"*32
        self.config = dict(session_id=sid, generation=1, device="cuda", entries=[asdict(entry)],
                           directory=f"{root}/sessions/{sid}-1", wd_models=root+"/models/wd",
                           yolo_models=root+"/models/yolo", workspace=dict(ram=2 << 30, vram=4 << 30),
                           profile=profile)
        plan = _plan(self.config, root, digest("versions"))
        self.configure(Inference(plan, (entry,), (profile,)), digest(TARGET), digest(self.config))

    async def deliver(self, series, binding, endpoint, deadline):
        self.check_claim(binding)
        self.events.append("deliver")
        return dict(runtime="a"*32, image_sha256=digest(TARGET), resources_sha256=digest(self.config),
                    node=endpoint.node, free_ram=2 << 30, free_disk=10000)

    async def warm(self, runtime, deadline):
        return runtime

    async def archive(self, client, part, deadline):
        return self.export()

    def test_standalone_cannot_claim_cuda_launch(self):
        self.create()
        self.series = replace(self.series, launch_sha256=digest(self.config))
        with self.assertRaisesRegex(pod.Blocked, "unsupported CUDA host"):
            self.execute()
        self.assertFalse(self.events)
        self.check_stop("failure")


class Docker(RentalCases, unittest.TestCase):
    def build(self, entry):
        sid = "a"*32
        env = Environment("operator", "host ssh-ed25519 AAAA", 8189, "b"*32, digest("volume"))
        challenge = Challenge(sid, env.node, digest("code"), digest("versions"), digest("isolation"),
                              env.commitment)
        plan = Plan(PROTOCOL, sid, 1, "prepare", "unassigned", None, (entry.commitment,), (1,),
                    digest("none"), LIMITS, challenge.commitment, digest("labels"))
        resources = lifecycle.resources_pin(env.commitment, challenge.code_sha256, challenge.versions_sha256, 2 << 30)
        self.configure(Preparation(plan, (entry,), challenge), digest("image"), resources)
        control = self.root / "control"
        control.write_bytes(b"control")
        key = b"c"*32
        manifest = dict(profile="linux-rootful-v1", image=self.series.image_sha256, memory=2 << 30,
                        resources=self.series.resources_sha256, node=env.node, environment=env.commitment,
                        key=hashlib.sha256(key).hexdigest(), deadline=self.part.session.deadline,
                        slots=digest([lifecycle.slot_id(plan, self.part.session.journal_id)]))
        self.series = replace(self.series, launch_sha256=digest(manifest))
        self.deployment = LinuxPrepare(identity=control, control_key=key, memory=2 << 30,
                                       environment=env, manifest=manifest)
        self.deployment.exchange = self.exchange
        self.launch = self.deployment.launch
        self.warm = self.deployment.warm
        self.enterContext(patch("manager.pod_preparation.import_receipt", side_effect=self.export))

    async def exchange(self, line):
        key = self.deployment.key
        request = lifecycle.verified(key, line)
        launch = request["action"] == "deliver"
        if launch:
            self.assertEqual(request["launch"], self.series.launch_sha256)
            self.check_claim(request["rental"])
            self.events.append("deliver")
        host = dict(image_sha256=request["image"], memory=request["memory"], container=digest("cid"),
                    pid=42, started="instant", launched=launch)
        facts = {k: request[k] for k in ("role", "deadline", "until", "environment", "node", "memory")}
        facts.update(request=digest(request), runtime="a"*32, resources_sha256=request["resources"],
                     mode="prepare-codecs" if request["action"] == "warm" else None,
                     free_ram=2 << 30, free_disk=10000)
        return json.dumps(host).encode(), lifecycle.signed(key, facts)

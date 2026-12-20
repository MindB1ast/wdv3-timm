"""Rental guard, tenant SSH state machine, Manager ledger and V2 import, offline."""
import asyncio
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
import http.client
import io
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import zlib

from manager import pod_client
from manager.optimizer_contract import validate_profile
from wdv3_server.archive_stream import V2
from wdv3_server.contract import PROTOCOL, Plan, digest
from wdv3_server.inference import Inference
from wdv3_server.inference_export import FRAME, MEDIA
from wdv3_server.manifest import LIMITS, Original
from wdv3_server.receipts import Environment
from . import pod_deploy_tenant as deploy, pod_session as pod, remote_rental as rental
from .pod_session_limits import check_launch, exchange
from .pod_session_manager import ManagerOperator, Materials
from .test_pod_archive import counters, full_row
from .test_pod_archive_integrity import v2_bytes
from .test_pod_rental_matrix import BillingProvider, QUOTE, RentalCases, provider
from .test_pod_tenant_ssh import _Peer, _uvicorn


class TenantRental(unittest.TestCase):
    watch = RentalCases.watch
    close_watch = RentalCases.close_watch
    create = RentalCases.create
    check_claim = RentalCases.check_claim
    check_stop = RentalCases.check_stop
    test_create_gates = RentalCases.test_create_gates
    test_wrong_series_approval = RentalCases.test_wrong_series_approval
    test_running_tariff_blocks_claim = RentalCases.test_running_tariff_blocks_claim
    test_watch_owns_stop_at_reserve = RentalCases.test_watch_owns_stop_at_reserve
    test_watch_includes_transfer_storage_and_stop_in_budget = RentalCases.test_watch_includes_transfer_storage_and_stop_in_budget

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.now = time.time()
        self.fake = BillingProvider()
        self.r = rental.Rental(provider(self.fake), self.root / "rental", lambda: self.now)
        self.terms = self.r.terms("create", QUOTE)
        self.consent = "create " + rental.digest(self.terms)
        self.events = []
        self.health_pipes = []
        self.failure = ""

    def build_offline(self):
        # Direct launch tests never enter run_series, which owns rental Stop.
        pin, identity = self.root / "hosts", self.root / "data"
        pin.write_text("host ssh-ed25519 AAAA", encoding="ascii")
        identity.write_bytes(b"fixture")
        self.endpoint = pod.SSHTransport("host", "operator", 22, 8189, identity, pin, "fixture")
        self.build(None)

    def build(self, _entry):
        self.env = Environment("operator", self.endpoint.known_hosts.read_text(), 8189,
                               "b"*32, digest("volume"))
        vocabulary = self.root / "labels.csv"
        vocabulary.write_bytes(b"name,category\nbow,0\n")
        labels = sha256(vocabulary.read_bytes()).hexdigest()
        profile = validate_profile(dict(schema_version=1, name="fixture", detectors=[],
            tagger=dict(model="vit", weights_sha256="a"*64, labels_sha256=labels),
            full=dict(gen_threshold=.4, char_threshold=.7)))
        root = "/home/operator"
        until = int(self.now) + 120
        self.config = dict(directory=root + "/sessions/" + "f"*32, wd_models=root + "/models/wd",
                           yolo_models=root + "/models/yolo", device="cuda", profile=profile,
                           workspace=dict(ram=1 << 30, vram=2 << 30), max_bytes=1024, max_entries=2,
                           deadline=until, slots=[])
        materials, parts = {}, []
        self.archives = {}
        for i in range(2):
            folder = self.root / str(i)
            folder.mkdir()
            source = folder / "input"
            source.write_bytes(bytes([i])*4)
            entry = Original(f"{i:032x}", sha256(source.read_bytes()).hexdigest(), 4, "png", 2, 1)
            plan = Plan(PROTOCOL, f"{i+1:032x}", 1, "tag", "ordinary", None, (entry.commitment,),
                        (1,), digest([profile]), LIMITS, digest("versions"), labels)
            slot_end = getattr(self, "first_until", until) if i == 0 else until
            session = pod.Session(PROTOCOL, self.env.node, plan.session_id, 1, f"{i+10:032x}",
                                  "tag", 10, 1, slot_end)
            ref, = pod_client.provision(folder / "pod-jobs.sqlite", session, [pod_client.Plan(plan.sha256, 1)])
            parts.append(pod.Portion(session, plan, ref, archive_bytes=1 << 20))
            spec = Inference(plan, (entry,), (profile,))
            materials[plan.sha256] = Materials(folder, spec, {entry.commitment: source}, vocabulary,
                                               self.root / "archive", V2, plan.versions_sha256)
            token = digest(["secret", i])
            (folder / "pod-token").write_text(token)
            (folder / "pod-known-hosts").write_text(self.env.host_pin)
            settings = dict(session=asdict(session), ssh=dict(host="host", user="operator", ssh_port=22,
                            api_port=8189), tag_spec=dict(plan=asdict(plan), entries=[asdict(entry)]))
            (folder / "pod-v1.json").write_text(json.dumps(settings))
            grants = dict(protocol=PROTOCOL, role="tag", session_id=plan.session_id, generation=1,
                          plans=[plan.sha256])
            self.config["slots"].append(dict(**settings["tag_spec"], grants=grants, token=token,
                                             journal_id=session.journal_id, until=slot_end))
            self.archives[token] = (parts[-1], v2_bytes(spec, [full_row(spec, 0)], [counters(1)]))
        install = digest("standalone manifest bytes")
        manifest = deploy.launch_manifest(root, install, self.env, self.config, parts, 2 << 30, 4096)
        self.series = pod.Series(digest("tenant"), tuple(parts), install, digest(self.config),
                                 *deploy.setup_budget(self.config), 20, 10, 4096, 2 << 30,
                                 launch_sha256=digest(manifest))
        self.args = dict(root=root, installation_sha256=install, environment=self.env,
                         config=self.config, manifest=manifest)
        self.operator = ManagerOperator(deploy.TenantPython(**self.args), materials)

    def installation(self, manifest, binding=None):
        if binding is not None:
            self.check_claim(binding)
            return self.proof(manifest, binding)

    def proof(self, manifest, binding):
        issued = time.time()
        return dict(binding=digest(binding), launch=digest(manifest), installation=self.series.image_sha256,
                    environment=self.env.commitment, free_disk=10000, free_ram=3 << 30, free_vram=4 << 30,
                    issued=issued, expires=issued + 5)

    def test_failed_attempt_blocks_reentry_and_retry(self):
        self.build_offline()
        tenant = self.operator.deployment
        args = self.series, dict(deadline=self.config["deadline"] + 10), self.endpoint, time.time() + 20

        def verify(manifest, binding=None):
            if binding is None:
                return
            self.assertIsNone(tenant._series)
            self.assertIsNone(tenant._server)
            with self.assertRaises(ValueError):
                tenant.launch(*args).send(None)
            raise RuntimeError("observation failed")

        with patch.object(deploy, "_require_installation", side_effect=verify) as gate, \
                patch.object(asyncio, "create_subprocess_exec") as spawn:
            with self.assertRaisesRegex(RuntimeError, "observation failed"):
                asyncio.run(tenant.launch(*args))
            with self.assertRaises(ValueError):
                asyncio.run(tenant.launch(*args))
            with self.assertRaises(ValueError):
                tenant.check_launch(self.series)
            self.assertEqual(gate.call_count, 2)
            spawn.assert_not_called()
        self.assertIsNone(tenant._series)
        self.assertIsNone(tenant._server)

    def test_recheck_after_proof_before_ssh(self):
        self.first_until = int(time.time()) + 15
        self.build_offline()
        for change in ("binding", "manifest", "config", "expired", "stale", "setup", "slot"):
            tenant = deploy.TenantPython(**self.args)
            binding = dict(generation=1, deadline=self.config["deadline"] + 10)
            deadline = time.time() + (20 if change == "slot" else 10)

            def verify(manifest, current=None):
                if current is None:
                    return
                proof = self.proof(manifest, current)
                if change == "binding":
                    binding["generation"] += 1
                elif change == "manifest":
                    tenant._manifest["slots"] = digest("other")
                elif change == "config":
                    tenant._config["slots"][0]["token"] = digest("other")
                elif change == "expired":
                    proof["expires"] = proof["issued"]
                elif change == "stale":
                    proof["issued"] -= 10
                elif change == "slot":
                    proof["expires"] = self.series.portions[0].session.deadline + 1
                    self.assertLess(proof["expires"], deadline)
                else:
                    proof["expires"] = deadline + 1
                return proof

            with self.subTest(change=change), patch.object(deploy, "_require_installation", side_effect=verify) as gate, \
                    patch.object(asyncio, "create_subprocess_exec") as spawn:
                with self.assertRaises(ValueError):
                    asyncio.run(tenant.launch(self.series, binding, self.endpoint, deadline))
                self.assertEqual(gate.call_count, 2)
                spawn.assert_not_called()
                self.assertIsNone(tenant._series)
                self.assertIsNone(tenant._server)

    def test_spawn_consumes_proof_ttl_on_either_clock(self):
        self.build_offline()
        for change in ("utc", "monotonic", "binding"):
            tenant = deploy.TenantPython(**self.args)
            binding = dict(generation=1, deadline=self.config["deadline"] + 10)
            wall = time.time()
            clock = SimpleNamespace(utc=wall, ticks=100.)
            clock.time = lambda: clock.utc
            clock.monotonic = lambda: clock.ticks

            def verify(manifest, current=None):
                if current is not None:
                    return dict(self.proof(manifest, current), issued=wall, expires=wall + 5)

            async def spawn(*args, **kwargs):
                peer = await self.spawn(*args, **kwargs)
                if change == "utc":
                    clock.utc += 5
                elif change == "monotonic":
                    clock.ticks += 5
                else:
                    binding["generation"] += 1
                return peer

            with self.subTest(change=change), patch.object(deploy, "time", clock), \
                    patch.object(deploy, "_require_installation", verify), \
                    patch.object(asyncio, "create_subprocess_exec", side_effect=spawn):
                with self.assertRaises(RuntimeError if change == "binding" else TimeoutError):
                    asyncio.run(tenant.launch(self.series, binding, self.endpoint, wall + 20))
                self.assertEqual(self.peer.lines, [])
                self.assertTrue(self.peer.closed and self.peer.waited)
                self.assertEqual(tenant._server._state, "aborted")
                self.assertIsNone(tenant._runtime)

    def test_concurrent_launch_does_not_interrupt_first(self):
        self.build_offline()
        tenant = self.operator.deployment
        binding = dict(generation=1, deadline=self.config["deadline"] + 10)

        async def run():
            spawning, release = asyncio.Event(), asyncio.Event()

            async def spawn(*args, **kwargs):
                spawning.set()
                await release.wait()
                return await self.spawn(*args, **kwargs)

            def verify(manifest, current=None):
                if current is not None:
                    return self.proof(manifest, current)

            args = self.series, binding, self.endpoint, time.time() + 20
            with patch.object(deploy, "_require_installation", side_effect=verify) as gate, \
                    patch.object(asyncio, "create_subprocess_exec", side_effect=spawn) as ssh:
                first = asyncio.create_task(tenant.launch(*args))
                await asyncio.wait_for(spawning.wait(), 2)
                try:
                    with self.assertRaises(ValueError):
                        await tenant.launch(*args)
                finally:
                    release.set()
                started = await first
                self.assertTrue(started["launched"])
                self.assertEqual(gate.call_count, 2)
                ssh.assert_awaited_once()
                self.assertEqual(len(self.peer.lines), 1)
                await tenant.abort()

        asyncio.run(run())

    def test_binding_changed_during_ack_leaves_launch_unknown(self):
        self.create()
        tenant = self.operator.deployment
        launch = tenant.launch

        async def intercept(series, binding, endpoint, deadline):
            async def rotate():
                self.assertEqual(len(self.peer.lines), 1)
                binding["generation"] += 1

            with patch.object(_Peer, "drain", side_effect=rotate):
                return await launch(series, binding, endpoint, deadline)

        with patch.object(tenant, "launch", intercept), self.assertRaises(ValueError):
            self.execute()
        report = self.check_stop("failure")
        self.assertEqual(report["cuda_unknown"], "launch")
        self.assertNotIn("cuda_close", report)
        self.assertIsNone(tenant._runtime)
        self.assertIs(tenant._series, self.series)
        self.assertEqual(tenant._server._state, "aborted")
        self.assertTrue(self.peer.closed and self.peer.waited)
        self.assertEqual(len(self.peer.lines), 1)
        with self.assertRaisesRegex(pod.Blocked, "unresolved CUDA"):
            pod.next_position(pod.registry(self.root, self.series, create=False), [])

    async def spawn(self, *args, **kwargs):
        if "-W" in args:
            self.assertEqual(args[-3:-1], ("-W", "127.0.0.1:8189"))
            part = self.series.portions[len(self.health_pipes)]
            pipe = _Peer()
            body = pod_client.canonical(dict(protocol=PROTOCOL, ready=True, **part.session.identity()))
            pipe.replies = [_uvicorn(body)]
            self.health_pipes.append(pipe)
            return pipe
        self.events.append("launch")
        peer = self.peer = _Peer()
        first = self.series.portions[0].plan
        peer.replies = [dict(pid=42, state="started", port=8189, series_sha256=digest(self.config)),
                        dict(pid=42, state="warm", device="cuda", versions_sha256=first.versions_sha256,
                             vocabulary_sha256=first.vocabulary_sha256)]
        for i, part in enumerate(self.series.portions):
            peer.replies.append(dict(pid=42, state="active", port=8189, device="cuda", index=i,
                                     versions_sha256=first.versions_sha256,
                                     **part.plan.request(part.session.journal_id)))
        peer.replies.append(dict(pid=42, state="closed"))
        if self.failure == "disconnect":
            peer.replies[1] = b""
        if self.failure == "close":
            peer.replies[-1]["pid"] += 1
        if self.failure == "rotate":
            (self.root / "1" / "pod-token").write_text(digest("wrong"))
        if self.failure == "revoke":
            pod.GuardLease(self.root / "1" / "pod-lease.json").revoke(self.series.portions[1].session)
        if self.failure == "idle":
            peer.replies[2] = None
        return peer

    def execute(self, approval=None):
        self.approval = approval or self.series.approval(self.initial)
        original = pod.SSHTransport.response

        @contextmanager
        def response(ssh, method, path, headers, blocks, size, seconds):
            if self.failure == "dead" and method == "PUT":
                def disconnect(*args, **kwargs):
                    self.peer.returncode = 1
                    self.peer.stdout.feed_eof()
                    self.pipe_mock = MagicMock()
                    self.pipe_mock.__enter__.return_value = self.pipe_mock
                    return self.pipe_mock
                with patch("subprocess.Popen", side_effect=disconnect), \
                        original(ssh, method, path, headers, blocks, size, seconds) as reply:
                    yield reply
                return
            ssh._before_write()
            part, raw = self.archives[ssh.token]
            plan = part.plan
            self.events.append((method, path, part.ref))
            status, media = 200, "application/json"
            if path.endswith("health"):
                body = pod_client.canonical(dict(protocol=PROTOCOL, ready=True, **part.session.identity()))
            elif method == "PUT":
                self.assertEqual(sha256(b"".join(blocks)).hexdigest(),
                                 self.operator.manifest(part).entries[0].image_sha256)
                status, body = 204, b""
            elif method == "POST":
                if self.failure == "cancel":
                    raise KeyboardInterrupt
                body = pod_client.canonical(dict(job_id=part.ref, state="completed", completed=1, total=1))
            elif path.endswith("/result"):
                link = dict(archive=plan.sha256, schema=V2, size=len(raw), sha256=sha256(raw).hexdigest())
                body = pod_client.canonical(dict(job_id=part.ref, plan_sha256=plan.sha256, result=link))
            else:
                self.assertTrue(path.endswith("/archive"))
                if self.failure == "export":
                    raise OSError("export failed")
                packed = zlib.compress(raw)
                media = MEDIA
                body = FRAME.pack(0, len(raw), len(packed), sha256(raw).digest()) + packed
            head = f"HTTP/1.1 {status} OK\r\nContent-Length: {len(body)}\r\nContent-Type: {media}\r\n\r\n"
            sock = SimpleNamespace(makefile=lambda *_: io.BytesIO(head.encode() + body))
            with http.client.HTTPResponse(sock) as reply:
                reply.begin()
                yield reply

        with patch.object(deploy, "_require_installation", self.installation), \
                patch.object(asyncio, "create_subprocess_exec", self.spawn), \
                patch.object(pod.SSHTransport, "response", response):
            return pod.run_series(self.r, self.initial, self.series, catalog=self.root,
                                  endpoint=self.endpoint, operator=self.operator, approval=self.approval)

    def test_success(self):
        self.create()
        report = self.execute()
        self.assertEqual(report, self.check_stop("complete"))
        self.assertEqual(len(report["confirmed"]), 2)
        self.assertEqual(self.peer.lines[0], pod_client.canonical(self.config) + b"\n")
        self.assertEqual(self.peer.lines[-1], b'{"action":"close"}\n')
        self.assertTrue(self.peer.waited and self.peer.closed)
        self.assertEqual(self.events.count("launch"), 1)
        for pipe, slot in zip(self.health_pipes, self.config["slots"], strict=True):
            self.assertTrue(pipe.closed and pipe.waited and pipe.returncode == 0)
            request, = pipe.lines
            self.assertTrue(request.startswith(b"GET /v1/health HTTP/1.1\r\n"))
            self.assertIn(f"Authorization: Bearer {slot['token']}\r\n".encode(), request)
        self.assertIn("cuda_close", report)
        path = pod.registry(self.root, self.series, create=False)
        self.assertEqual(len(pod.next_position(path, report["confirmed"])), 2)
        for part in self.series.portions:
            self.assertTrue((self.root / "archive" / part.plan.sha256 / "receipt.json").is_file())
            self.assertEqual(self.events.count(("POST", "/v1/jobs", part.ref)), 1)

    def failed(self, failure, error, confirmed=0):
        self.create()
        self.failure = failure
        if failure == "idle":
            self.series = replace(self.series, idle_s=1)
        with self.assertRaises(error):
            self.execute()
        report = self.check_stop("cancel" if failure == "cancel" else "failure")
        self.assertEqual(len(report["confirmed"]), confirmed)
        self.assertNotIn("cuda_close", report)
        with self.assertRaisesRegex(pod.Blocked, "unresolved CUDA"):
            pod.next_position(pod.registry(self.root, self.series, create=False), report["confirmed"])
        self.assertTrue(self.peer.closed and self.peer.waited)
        self.assertEqual(self.peer.returncode, 1 if failure == "dead" else -9)

    def test_cancel(self):
        self.failed("cancel", KeyboardInterrupt)

    def test_disconnect(self):
        self.failed("disconnect", RuntimeError)

    def test_idle_activation(self):
        self.failed("idle", TimeoutError)

    def test_export_failure(self):
        self.failed("export", OSError)

    def test_close_unconfirmed(self):
        self.failed("close", RuntimeError, 2)

    def test_control_dies_between_spawn_and_put(self):
        self.failed("dead", pod_client.Denied)
        self.pipe_mock.stdin.write.assert_not_called()

    def test_changed_second_token_after_launch(self):
        self.failed("rotate", pod.Blocked, 1)
        self.assertEqual(len(self.health_pipes), 1)
        self.assertFalse(any(event[-1] == self.series.portions[1].ref for event in self.events))

    def test_second_lease_revoked_after_bootstrap(self):
        self.failed("revoke", pod.Blocked, 1)
        self.assertEqual(len(self.health_pipes), 1)

    def refused_before_bootstrap(self, reason):
        with self.assertRaisesRegex(pod.Blocked, reason):
            self.execute()
        self.assertFalse(self.events)
        self.assertFalse(self.health_pipes)
        report = self.check_stop("failure")
        self.assertEqual(report["confirmed"], [])
        self.assertEqual((report["upload"], report["download"]), (0, 0))
        path = pod.registry(self.root, self.series, create=False)
        self.assertFalse((path / "cuda-pending").exists())
        self.assertFalse((path / "claim-0").exists())

    def test_busy_second_lease_before_bootstrap(self):
        self.create()
        session = self.series.portions[1].session
        lease = pod.GuardLease(self.root / "1" / "pod-lease.json").exclusive()
        pod.write(lease.path, dict(active=True, operator=lease.owner, session=asdict(session),
                                   until=int(time.time()) + 45))
        self.refused_before_bootstrap("busy Manager")

    def test_revoked_second_lease_before_bootstrap(self):
        self.create()
        pod.GuardLease(self.root / "1" / "pod-lease.json").revoke(self.series.portions[1].session)
        self.refused_before_bootstrap("revoked Manager lease")

    def test_second_job_already_sent_before_bootstrap(self):
        self.create()
        with closing(sqlite3.connect(self.root / "1" / "pod-jobs.sqlite")) as db, db:
            db.execute("UPDATE jobs SET sent=1")
        self.refused_before_bootstrap("unproven unsent position")

    def test_second_job_wrong_owner_before_bootstrap(self):
        self.create()
        with closing(sqlite3.connect(self.root / "1" / "pod-jobs.sqlite")) as db, db:
            db.execute("UPDATE jobs SET owner='other'")
            pin = pod_client._reservation(db, self.series.portions[1].session)
            db.execute("UPDATE reservation SET pin=?", (pin,))
        self.refused_before_bootstrap("unproven unsent position")

    def test_wrong_second_tag_spec_before_bootstrap(self):
        self.create()
        path = self.root / "1" / "pod-v1.json"
        settings = json.loads(path.read_bytes())
        settings["tag_spec"] = json.loads((self.root / "0" / "pod-v1.json").read_bytes())["tag_spec"]
        path.write_text(json.dumps(settings))
        self.refused_before_bootstrap("tag manifest missing")

    def test_wrong_second_client_before_bootstrap(self):
        self.create()
        (self.root / "1" / "pod-token").write_text(digest("wrong"))
        self.refused_before_bootstrap("tenant client")

    def test_wrong_second_node_before_bootstrap(self):
        self.create()
        (self.root / "1" / "pod-known-hosts").write_text("host ssh-ed25519 BBBB")
        self.refused_before_bootstrap("tenant client")

    def test_no_attach_or_live_admission(self):
        self.create()
        with self.assertRaisesRegex(pod.Blocked, "not verified"):
            check_launch(self.series, self.operator)
        with self.assertRaisesRegex(pod.Blocked, "approval"):
            check_launch(replace(self.series, launch_sha256=""), self.operator)
        with patch.object(deploy, "_require_installation", self.installation):
            for name in ("install_bytes", "setup_download"):
                with self.assertRaisesRegex(pod.Blocked, "traffic"):
                    check_launch(replace(self.series, **{name: getattr(self.series, name)-1}), self.operator)
            self.assertGreaterEqual(self.series.setup_download, 2 * exchange()[1])
            for change in (dict(environment=replace(self.env, boot_id="c"*32)),
                           dict(installation_sha256=digest("other")),
                           dict(config=dict(self.config, max_bytes=1)),
                           dict(manifest=dict(self.args["manifest"], slots=digest("other")))):
                altered = deploy.TenantPython(**dict(self.args, **change))
                with self.assertRaises(ValueError):
                    check_launch(self.series, replace(self.operator, deployment=altered))
        self.series = replace(self.series, launch_sha256="")
        with self.assertRaisesRegex(pod.Blocked, "approval"):
            self.execute()
        self.check_stop("failure")

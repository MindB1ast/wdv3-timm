"""Synthetic search series, local Manager packets and the in-process Rental fake."""
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
import json
import sqlite3
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import DEFAULT, patch

from manager import pod_api, pod_client, pod_preparation, pod_preview_client, pod_report_preview as manager
from manager.pod_transport import _deadline
from wdv3_server import report_preview as wire_preview
from wdv3_server.archive_stream import V2
from wdv3_server.contract import digest
from wdv3_server.inference import Inference
from wdv3_server.manifest import Original, schedule

from . import pod_session as pod, pod_session_preview as preview
from . import test_pod_report_preview as packets, test_pod_session as sessions
from .cohort_registry import root
from .pod_deploy import WIRE
from .pod_session_limits import OVERHEAD, archive_limit, exchange
from .pod_session_manager import Materials
from .test_pod_preview_client import MemoryHTTP


class SessionPreview(unittest.TestCase):
    def setUp(self):
        case = self.case = sessions.SessionTest()
        source = packets.ReportPreview()
        for fixture in (case, source):
            self.addCleanup(fixture.doCleanups)
            fixture.setUp()
        bridge = case.tag_bridge()
        base, = case.series.portions
        profile, = bridge.materials[base.plan.sha256].spec.profiles
        entries = source.entries + tuple(Original(f"{i:032x}", digest(i), 1, "png", 1, 1)
                                         for i in range(99))
        parts, specs = [], {}
        for i in (4, 5):
            sid = f"{i:032x}"
            session = replace(base.session, session_id=sid, journal_id=sid, role="search")
            profiles = (dict(profile, tagger=dict(model="wd", weights_sha256=digest(i))),)
            plan = replace(base.plan, session_id=sid, role="search", partition="search",
                           split_sha256=source.selection.sealed_manifest_sha256,
                           inputs=tuple(e.commitment for e in entries), ends=schedule(entries),
                           profiles_sha256=digest(profiles))
            directory = case.root / sid
            directory.mkdir()
            job = pod_client.Plan(plan.sha256, 1, "operator", "a"*32)
            ref, = pod_client.provision(directory / "pod-jobs.sqlite", session, [job])
            parts.append(pod.Portion(session, plan, ref, job.grant, job.run, archive_bytes=1024))
            specs[ref] = Inference(plan, entries, profiles)
        selection = replace(source.selection, plan_sha256=plan.sha256, run_id_sha256=digest(job.run))
        approved = replace(source.approved, selection=selection, split_id="c"*32,
                           originals=frozenset(e.image_sha256 for e in entries))
        grant = dict(source.auth["grant"], session_id=sid, plans=[plan.sha256])
        packet = source.produce(selection, plan=plan, grant=grant, entries=entries)
        self.source, self.grant = source, grant
        self.handoff = preview.Handoff(approved, packets.KEY, packet)
        limits = preview.Preview(sha256(approved.header()).hexdigest(), sha256(packets.KEY).hexdigest(),
                                 len(packet), 1, 10)
        self.series = replace(case.series, portions=tuple(parts), split="c"*32, launch_sha256=digest("launch"),
                              install_bytes=5*WIRE, setup_download=5*WIRE, preview=limits)
        self.directory = root(dict(catalog=case.root, split=self.series.split))
        self.order = []
        self.enterContext(patch("audit.pod_session_limits.check_launch"))
        self.enterContext(patch("audit.pod_session_manager.refresh_search"))
        case.manifest = lambda part: specs[part.ref]
        case.check_search = lambda series: None
        activate = case.activate

        async def open_slot(runtime, part, deadline):
            _, client = await activate(runtime, part, deadline)
            client.approval.access.grants = {part.grant: dict(split_id=self.series.split)}
            return runtime, client

        async def launch(*args):
            return dict(await case.deliver(*args), launched=True)

        async def inputs(client, part, deadline):
            send, receive = self.series.preview.traffic()
            self.assertEqual(client.transport.guard.report["upload"], self.series.install_bytes + send)
            self.assertEqual(client.transport.guard.report["download"],
                             self.series.setup_download + receive)

        async def archive(client, part, deadline):
            self.order.append("archive")
            return digest(part.ref)

        async def close(runtime, deadline):
            self.order.append("close")
            self.assertEqual(case.fake.calls, ["create"])
            return runtime

        case.activate, case.launch, case.inputs, case.archive, case.close = open_slot, launch, inputs, archive, close
        revoke = pod.GuardLease.revoke

        def release(lease, session):
            self.order.append("revoke")
            return revoke(lease, session)

        self.enterContext(patch.object(pod.GuardLease, "revoke", release))

    def execute(self, *, approval=None):
        c = self.case
        return pod.run_series(c.r, c.initial, self.series, catalog=c.root, endpoint=c.ssh, operator=c,
                              approval=self.series.approval(c.initial) if approval is None else approval,
                              handoff=self.handoff)

    def remote(self, *, wrong_job=False, stall=None, stall_method="GET"):
        """Real provisioned ledger, permission adapter and receive; no SSH process."""
        case = self.case
        last = self.series.portions[-1]
        packet = self.handoff.packet
        token = "ed"*32
        spec = preview.RemotePreview(**asdict(self.series.preview), token_sha256=sha256(token.encode()).hexdigest())
        self.series = replace(self.series, preview=spec)
        self.handoff = preview.RemoteHandoff(self.handoff.approved, self.handoff.key, token)
        self.job = "e"*32
        self.requests = []
        self.timeouts = []
        self.phases = []
        self.http = MemoryHTTP()
        self.http.body = packet
        self.http.headers = f"Content-Type: application/octet-stream\r\nContent-Length: {len(packet)}\r\n"
        material = Materials(case.directory(last), case.manifest(last), {}, archive_root=case.root / "archive")
        case.materials = {last.plan.sha256: material}
        self.db = case.directory(last) / "pod-jobs.sqlite"
        activate, archive = case.activate, case.archive

        async def open_slot(runtime, part, deadline):
            _, fake = await activate(runtime, part, deadline)
            if part is not last:
                return runtime, fake
            grant = dict(protocol=part.session.protocol, session_id=part.session.session_id,
                         generation=part.session.generation, role="search", plans=[part.plan.sha256])
            access = SimpleNamespace(catalog=object(), grants=fake.approval.access.grants)
            approval = pod_api.Approval(access.catalog, None, (), {part.ref: (part.plan, grant)}, access)
            client = pod_client.PodClient(self.db, part.session, fake.lease, fake.transport, approval=approval)
            client.call = fake.call
            self.client = client
            return runtime, client

        async def imported(client, part, deadline):
            # ManagerOperator.archive has already loaded this module and
            # verified the published receipt before the preview clock starts.
            from manager import pod_archive

            imported_pin = await archive(client, part, deadline)
            if part is not last:
                return imported_pin
            plan = part.plan.sha256
            link = dict(schema=V2, archive=plan, size=1, sha256=sha256(b"x").hexdigest())
            folder = material.archive_root / part.plan.sha256
            folder.mkdir(parents=True)
            with closing(sqlite3.connect(self.db)) as db, db:
                key, cost = db.execute("SELECT request_key,cost FROM jobs WHERE ref=?", (part.ref,)).fetchone()
                pin = digest(dict(ref=part.ref, session=asdict(part.session), job=self.job, key=key,
                                  plan=plan, link=link, owner=part.grant, run=part.run,
                                  root=str(material.archive_root.resolve()), cost=cost,
                                  maximum=part.archive_bytes, traffic_limit=archive_limit(part.archive_bytes)))
                receipt = dict(schema="pod-import-v1", status="imported", job=self.job, pin=pin, link=link,
                               journal=part.session.journal_id, plan=plan, reserved_cost=cost, traffic=1)
                marker = folder / "receipt.json"
                marker.write_bytes(pod_client.canonical(receipt))
                self.assertEqual(pod_archive._load(marker), receipt)
                count = len(material.spec.entries)
                db.execute("""UPDATE jobs SET sent=1, remote=?, state='completed', completed=?,
                              total=?, result=? WHERE ref=?""",
                           ("f"*32 if wrong_job else self.job, count, count, pod_client.canonical(link), part.ref))
                db.execute("CREATE TABLE archive_transfer(ref TEXT PRIMARY KEY, pin TEXT, state BLOB)")
                state = dict(offset=link["size"], prefix=link["sha256"], traffic=1, receipt=digest(receipt))
                db.execute("INSERT INTO archive_transfer VALUES (?,?,?)",
                           (part.ref, pin, pod_client.canonical(state)))
            self.phases.append("imported")
            return digest(receipt)

        @contextmanager
        def search_scope(access, name, *, write, surface):
            self.assertEqual((name, surface), (last.grant, "queue"))
            scope = SimpleNamespace(split_id=self.series.split, run_id=last.run, surface=surface)
            # The worker must enter a fresh transaction, not reuse the
            # importer's connection or a context manager created on its loop.
            with closing(sqlite3.connect(":memory:")) as db, db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db, scope, last.run

        def authorize(db, scope, campaign, keys, *, search_environment, node_sha256, plan, grant):
            self.phases.append("permission")
            self.assertTrue(db.in_transaction)
            self.assertEqual((scope.run_id, plan), (last.run, last.plan))
            search_environment.observe(node_sha256)
            self.phases.append("environment")
            return material.spec.entries

        @contextmanager
        def wire(transport, method, path, headers, blocks, size, seconds):
            self.timeouts.append(seconds)
            if stall is not None and method == stall_method:
                entered, release = stall
                entered.set()
                if not release.wait(5):
                    raise TimeoutError
            transport._before_write()
            self.requests.append((method, path))
            http = self.http
            if (method, path) == ("POST", "/v1/environment"):
                env = dict(ssh_user=case.ssh.user, host_pin=case.ssh.known_hosts.read_text().strip(),
                           api_port=case.ssh.api_port, boot_id="1"*32, volume_id=digest("volume"))
                http = MemoryHTTP(environment_body=pod_client.canonical(dict(json.loads(blocks[0]), environment=env)))
            with http.response(method, path, headers, blocks, size, seconds) as response:
                yield response

        case.activate, case.archive = open_slot, imported
        self.enterContext(patch.object(pod_preparation, "authorize_search", authorize))
        self.enterContext(patch.object(pod_api, "access_from_storage"))
        self.enterContext(patch.object(pod_api, "search_access", search_scope))
        self.enterContext(patch.object(pod, "search_access", search_scope))
        self.enterContext(patch.object(pod.SSHTransport, "response", wire))
        self.receive = self.enterContext(patch.object(pod_preview_client, "receive",
                                                      wraps=pod_preview_client.receive))

    def verified_remote(self):
        with patch.object(manager, "save", wraps=manager.save) as save, \
                patch.object(manager, "reload", wraps=manager.reload) as reload:
            report = self.execute()
        # A redacted Denied and a missed deadline both produce 'incomplete'.
        # Report only the local checkpoints, never the token or request headers.
        self.assertEqual(report["preview"]["status"], "complete",
                         dict(phases=self.phases, receive=self.receive.call_count, requests=self.requests,
                              timeouts=self.timeouts, save=save.call_count, reload=reload.call_count))
        self.assertEqual(self.phases, ["imported", "permission", "environment"])
        self.assertEqual((self.receive.call_count, save.call_count, reload.call_count), (1, 1, 1))
        self.assertEqual(self.requests, [("POST", "/v1/environment"), ("GET", f"/v1/jobs/{self.job}/report-preview")])
        return report

    def test_remote_one_get_with_prepaid_probe_and_no_second_charge(self):
        self.remote()
        quote = pod.QuotePlan(**self.case.initial["quote"]["plan"])
        _, up, down = pod.preflight(self.series, self.case, quote, set())
        report = self.verified_remote()
        self.assertTrue(0 < self.timeouts[1] <= self.timeouts[0] <= self.series.preview.timeout_s)
        self.assertEqual(self.http.calls[0][2], f"X-WDV3-Preview: {self.handoff.token}\r\n")
        send, receive = exchange(1024)
        send += OVERHEAD
        receive += OVERHEAD + self.series.preview.maximum
        self.assertEqual((report["preflight_upload"], report["preflight_download"]), (up + send, down + receive))
        self.assertEqual((report["upload"], report["download"]),
                         (self.series.install_bytes + send, self.series.setup_download + receive))
        self.assertNotIn(self.handoff.token, json.dumps([report, asdict(self.series)]))
        self.assertTrue(self.client.lease.revoked(self.client.session))
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT job, token_sha256 FROM preview_claims").fetchall(),
                             [(self.job, self.series.preview.token_sha256)])

    def test_remote_before_replay_records_only_the_initial_journal(self):
        approved = self.handoff.approved
        s = approved.selection
        early = wire_preview.BeforeReplay(s.plan_sha256, s.sealed_manifest_sha256, s.run_id_sha256,
                                          s.split_sha256, s.search_sha256, s.frames)
        approved = replace(approved, selection=early)
        last = self.series.portions[-1]
        packet = self.source.produce(early, plan=last.plan, grant=self.grant, entries=self.case.manifest(last).entries)
        self.handoff = replace(self.handoff, approved=approved, packet=packet)
        self.series = replace(self.series, preview=replace(self.series.preview, maximum=len(packet),
                              selection_sha256=sha256(approved.header()).hexdigest()))
        self.remote()
        receipt = self.verified_remote()["preview"]
        self.assertEqual(receipt["journal_sha256"], manager.journal_pin(
            approved=approved, package_sha256=sha256(packet).hexdigest()))
        self.assertNotIn("run_sha256", receipt)
        self.assertNotIn("manifest_sha256", receipt)

    def test_remote_worker_preserves_expired_parent_deadline(self):
        self.remote()
        stage = preview.stage
        deadline = time.monotonic() - 1
        observed = []

        def on_receive(*args, **kwargs):
            observed.append(_deadline.get())
            return DEFAULT  # Continue through the wrapped real receive().

        self.receive.side_effect = on_receive

        async def expired(*args):
            token = _deadline.set(deadline)
            try:
                return await stage(*args)
            finally:
                _deadline.reset(token)

        with patch.object(preview, "stage", expired):
            self.incomplete(self.execute())
        self.receive.assert_called_once()
        self.assertEqual(observed, [deadline])
        self.assertFalse(self.requests)
        self.assertTrue(self.client.lease.revoked(self.client.session))

    def test_remote_budget_must_cover_probe_upload(self):
        self.remote()
        quote = pod.QuotePlan(**self.case.initial["quote"]["plan"])
        _, up, _ = pod.preflight(self.series, self.case, quote, set())
        self.series = replace(self.series, install_bytes=self.series.install_bytes + quote.upload_bytes - up - OVERHEAD)
        with self.assertRaisesRegex(pod.Blocked, "traffic"):
            self.execute()
        self.assertFalse(self.case.events)
        self.assertFalse(self.requests)

    def test_remote_budget_must_cover_probe_download(self):
        self.remote()
        quote = pod.QuotePlan(**self.case.initial["quote"]["plan"])
        _, _, down = pod.preflight(self.series, self.case, quote, set())
        spare = quote.download_bytes - down - self.series.preview.maximum - OVERHEAD
        self.series = replace(self.series, setup_download=self.series.setup_download + spare)
        with self.assertRaisesRegex(pod.Blocked, "traffic"):
            self.execute()
        self.assertFalse(self.case.events)
        self.assertFalse(self.requests)

    def test_remote_permission_without_live_probe_cannot_send_token(self):
        self.remote()
        last = self.series.portions[-1]
        with patch.object(pod_preparation, "authorize_search", return_value=self.case.manifest(last).entries):
            self.incomplete(self.execute())
        self.receive.assert_called_once()
        self.assertFalse(self.requests)

    def test_remote_no_export_window_no_permission_or_get(self):
        self.remote()
        self.series = replace(self.series, preview=replace(self.series.preview, close_reserve_s=30))
        self.incomplete(self.execute())
        self.receive.assert_not_called()
        self.assertFalse(self.requests)
        self.assertTrue(self.client.lease.revoked(self.client.session))

    def test_remote_rejects_replaced_job_before_wire(self):
        self.remote(wrong_job=True)
        self.incomplete(self.execute())
        self.assertFalse(self.requests)
        self.receive.assert_not_called()

    def test_remote_rejects_replaced_secret_before_launch(self):
        self.remote()
        self.handoff = replace(self.handoff, token="d"*64)
        with self.assertRaisesRegex(pod.Blocked, "token mismatch"):
            self.execute()
        self.assertFalse(self.case.events)
        self.assertFalse(self.requests)

    def test_remote_refuses_mac_key_as_transfer_token(self):
        self.remote()
        token = self.handoff.key.hex()
        self.handoff = replace(self.handoff, token=token)
        self.series = replace(self.series, preview=replace(self.series.preview,
                              token_sha256=sha256(token.encode()).hexdigest()))
        with self.assertRaisesRegex(pod.Blocked, "token mismatch"):
            self.execute()
        self.assertFalse(self.case.events)
        self.assertFalse(self.requests)

    def test_remote_old_detached_approval_does_not_authorize_get(self):
        approval = self.series.approval(self.case.initial)
        self.remote()
        with self.assertRaisesRegex(pod.Blocked, "unapproved session"):
            self.execute(approval=approval)
        self.assertFalse(self.case.events)
        self.assertFalse(self.requests)

    def test_remote_hung_before_write_cannot_send_after_stop(self):
        self.hung_exchange("GET", [("POST", "/v1/environment")])

    def test_remote_hung_permission_cannot_probe_or_get_after_stop(self):
        self.hung_exchange("POST", [])

    def hung_exchange(self, method, expected):
        entered, release, finished = Event(), Event(), Event()
        self.remote(stall=(entered, release), stall_method=method)
        worker = preview._stage

        def track(*args):
            try:
                worker(*args)
            finally:
                finished.set()

        with patch.object(preview, "_stage", track):
            try:
                report = self.execute()
                self.incomplete(report)
                self.assertTrue(entered.is_set())
                self.assertFalse(finished.is_set())
                self.assertTrue(self.client.lease.revoked(self.client.session))
                self.assertIsNone(self.client.transport)
            finally:
                release.set()
            self.assertTrue(finished.wait(3))
        self.receive.assert_called_once()
        self.assertEqual(self.requests, expected)
        self.assertFalse(list(self.directory.glob(".preview-*")))

    def test_remote_redaction_does_not_hide_guard_denial(self):
        self.remote()
        supervise = pod.Window.supervise

        def refuse(window, *, immediate=False):
            if immediate and self.requests:
                raise pod.Blocked("preview supervisor refused")
            return supervise(window, immediate=immediate)

        with patch.object(pod.Window, "supervise", refuse), self.assertRaisesRegex(pod.Blocked, "supervisor refused"):
            self.execute()
        self.assertEqual(self.requests, [("POST", "/v1/environment")])
        self.assertEqual(self.case.fake.calls, ["create", "stop"])
        self.assertTrue(self.client.lease.revoked(self.client.session))
        summary = json.loads(next(self.directory.glob("summary-*")).read_bytes())
        self.assertFalse(summary["success"])
        self.assertEqual(len(summary["confirmed"]), 2)
        self.assertEqual(summary["preview"], {"status": "incomplete"})

    def test_remote_broken_response_does_not_retry_or_import_again(self):
        self.remote()
        self.http.body = self.http.body[:-1]
        self.incomplete(self.execute())
        self.receive.assert_called_once()
        self.assertEqual(len(self.http.calls), 1)

    def incomplete(self, report):
        self.assertTrue(report["success"])
        self.assertEqual(report["preview"], {"status": "incomplete"})
        self.assertEqual(self.case.fake.calls, ["create", "stop"])
        self.assertEqual(self.case.events.count("submit"), 2)
        self.assertEqual(self.order, ["archive", "revoke", "archive", "revoke", "close"])
        self.assertEqual(len(report["confirmed"]), 2)
        pod.next_position(self.directory, report["confirmed"])

    def test_order_and_verified_publication(self):
        save, reload = manager.save, manager.reload

        def stage(*args, **kwargs):
            self.order.append("save")
            return save(*args, **kwargs)

        def verify(*args, **kwargs):
            self.assertEqual(self.case.fake.calls, ["create", "stop"])
            self.order.append("reload")
            return reload(*args, **kwargs)

        with patch.object(manager, "save", stage), patch.object(manager, "reload", verify):
            report = self.execute()
        self.assertEqual(self.order, ["archive", "revoke", "archive", "save", "revoke", "close", "reload"])
        evidence = report["preview"]
        self.assertEqual(evidence["status"], "complete")
        self.assertEqual(evidence["receipt"], report["confirmed"][-1])
        self.assertEqual((self.directory / evidence["spool"]).read_bytes(), self.handoff.packet)
        self.assertNotIn(self.handoff.approved.frame_ids[0], json.dumps(report))

    def test_hung_save_never_joins_or_publishes_late(self):
        release, finished = Event(), Event()
        save, worker = manager.save, preview._stage

        def hang(*args, **kwargs):
            if not release.wait(5):
                raise TimeoutError
            return save(*args, **kwargs)

        def track(*args):
            try:
                worker(*args)
            finally:
                finished.set()

        with patch.object(manager, "save", side_effect=hang) as call, patch.object(preview, "_stage", track):
            try:
                report = self.execute()
                self.incomplete(report)
                call.assert_called_once()
                self.assertFalse(finished.is_set())
            finally:
                release.set()
            self.assertTrue(finished.wait(3))
        self.assertFalse(list(self.directory.glob(".preview-*")))
        summary = json.loads(next(self.directory.glob("summary-*")).read_bytes())
        self.assertEqual(summary["preview"], {"status": "incomplete"})

    def test_timeout_does_not_retry_archive(self):
        with patch.object(manager, "save", side_effect=TimeoutError) as save:
            self.incomplete(self.execute())
            save.assert_called_once()

    def test_digest_without_file_is_not_success(self):
        with patch.object(manager, "save", return_value=sha256(self.handoff.packet).hexdigest()):
            self.incomplete(self.execute())

    def test_broken_packet_keeps_receipts(self):
        self.handoff = replace(self.handoff, packet=self.handoff.packet[:-1] + bytes([self.handoff.packet[-1] ^ 1]))
        self.incomplete(self.execute())

    def test_failed_reload_keeps_receipts(self):
        with patch.object(manager, "reload", side_effect=ValueError) as reload:
            self.incomplete(self.execute())
            reload.assert_called_once()

    def test_hung_reload_cannot_publish_after_timeout(self):
        release, finished = Event(), Event()
        reload, worker = manager.reload, preview._reload
        late = []

        def hang(*args, **kwargs):
            if not release.wait(5):
                raise TimeoutError
            return reload(*args, **kwargs)

        def track(path, pin, handoff, result):
            try:
                worker(path, pin, handoff, result)
                late.append(result.result())
            finally:
                finished.set()

        with patch.object(manager, "reload", side_effect=hang) as call, patch.object(preview, "_reload", track):
            try:
                report = self.execute()
                self.incomplete(report)
                call.assert_called_once()
                self.assertFalse(finished.is_set())
                summary = next(self.directory.glob("summary-*"))
                before = summary.read_bytes()
            finally:
                release.set()
            self.assertTrue(finished.wait(3))
        self.assertEqual(len(late), 1)
        self.assertTrue(pod.is_hex(late[0], 64))
        self.assertEqual(report["preview"], {"status": "incomplete"})
        self.assertEqual(json.loads(before)["preview"], report["preview"])
        self.assertEqual(summary.read_bytes(), before)

    def test_failed_last_archive_never_stages(self):
        async def archive(client, part, deadline):
            return digest(part.ref) if part is self.series.portions[0] else None

        self.case.archive = archive
        with patch.object(manager, "save") as save, self.assertRaisesRegex(pod.Blocked, "verified import"):
            self.execute()
        save.assert_not_called()
        self.assertEqual(self.case.fake.calls, ["create", "stop"])

    def test_tag_is_not_eligible(self):
        self.series = replace(self.case.series, preview=self.series.preview)
        with self.assertRaisesRegex(pod.Blocked, "preview scope"):
            self.execute()
        self.assertEqual(self.case.events, [])

    def test_no_close_reserve_skips_export(self):
        self.series = replace(self.series, preview=replace(self.series.preview, close_reserve_s=30))
        with patch.object(manager, "save") as save:
            self.incomplete(self.execute())
            save.assert_not_called()

    def test_stage_wait_is_capped_by_close_reserve(self):
        # The fixture has a 30s export window including archive and close.
        self.series = replace(self.series, preview=replace(self.series.preview, timeout_s=10, close_reserve_s=28))
        wait = preview.asyncio.wait
        with patch.object(preview.asyncio, "wait", wraps=wait) as bounded:
            report = self.execute()
        bounded.assert_awaited_once()
        self.assertGreater(bounded.await_args.kwargs["timeout"], 0)
        self.assertLessEqual(bounded.await_args.kwargs["timeout"], 2)
        self.assertEqual(report["preview"]["status"], "complete")

    def test_first_guard_refusal_after_save_propagates_after_receipt(self):
        saved = Event()
        checkpoint, save = pod.Window.checkpoint, manager.save
        checks = []

        def record(*args, **kwargs):
            pin = save(*args, **kwargs)
            saved.set()
            return pin

        def refuse_once(window, **kwargs):
            if saved.is_set() and not checks:
                checks.append((window.lease, len(window.report["confirmed"])))
                raise pod.Blocked("guard refused")
            return checkpoint(window, **kwargs)

        with patch.object(manager, "save", record), patch.object(pod.Window, "checkpoint", refuse_once), \
                patch.object(manager, "reload") as reload:
            with self.assertRaisesRegex(pod.Blocked, "guard refused"):
                self.execute()
            reload.assert_not_called()
        self.assertEqual(checks, [(None, 2)])
        self.assertEqual(self.order, ["archive", "revoke", "archive", "revoke"])
        self.assertEqual(self.case.fake.calls, ["create", "stop"])
        summary = json.loads(next(self.directory.glob("summary-*")).read_bytes())
        self.assertFalse(summary["success"])
        self.assertEqual(summary["preview"], {"status": "incomplete"})

    def test_wrong_run_even_with_new_selection_pin(self):
        approved = self.handoff.approved
        foreign = replace(approved, selection=replace(approved.selection, run_id_sha256=digest("b"*32)))
        self.handoff = replace(self.handoff, approved=foreign)
        self.series = replace(self.series, preview=replace(self.series.preview,
                              selection_sha256=sha256(foreign.header()).hexdigest()))
        with self.assertRaisesRegex(pod.Blocked, "preview binding"):
            self.execute()
        self.assertEqual(self.case.events, [])
        self.assertEqual(self.case.fake.calls, ["create", "stop"])

    def test_substituted_selection_never_reaches_launch(self):
        approved = self.handoff.approved
        changed = replace(approved.selection, manifest_sha256=digest("other"))
        self.handoff = replace(self.handoff, approved=replace(approved, selection=changed))
        with self.assertRaisesRegex(pod.Blocked, "preview binding"):
            self.execute()
        self.assertEqual(self.case.events, [])

    def test_unconfirmed_stop_cannot_publish(self):
        with patch.object(pod, "stopped", side_effect=TimeoutError), patch.object(manager, "reload") as reload:
            with self.assertRaisesRegex(pod.Blocked, "billing"):
                self.execute()
            reload.assert_not_called()
        summary = json.loads(next(self.directory.glob("summary-*")).read_bytes())
        self.assertEqual(summary["preview"], {"status": "incomplete"})
        self.assertEqual(self.case.fake.calls, ["create", "stop"])

    def test_stop_without_billing_cannot_publish(self):
        with patch.object(pod, "stopped", return_value=dict(stopped=True, billing_verified=False)), \
                patch.object(manager, "reload") as reload:
            with self.assertRaisesRegex(pod.Blocked, "billing"):
                self.execute()
            reload.assert_not_called()
        summary = json.loads(next(self.directory.glob("summary-*")).read_bytes())
        self.assertTrue(summary["stopped"])
        self.assertFalse(summary["billing_verified"])
        self.assertFalse(summary["success"])
        self.assertEqual(len(summary["confirmed"]), 2)
        self.assertEqual(summary["preview"], {"status": "incomplete"})
        self.assertEqual(self.case.fake.calls, ["create", "stop"])

    def test_handoff_with_legacy_approval_is_rejected(self):
        legacy = replace(self.series, preview=None)
        with self.assertRaisesRegex(pod.Blocked, "unapproved session"):
            self.execute(approval=legacy.approval(self.case.initial))
        self.assertEqual(self.case.events, [])
        self.assertEqual(self.case.fake.calls, ["create", "stop"])

    def test_handoff_cannot_be_added_to_legacy_series(self):
        self.series = replace(self.series, preview=None)
        with self.assertRaisesRegex(pod.Blocked, "unapproved preview handoff"):
            self.execute()
        self.assertEqual(self.case.events, [])
        self.assertEqual(self.case.fake.calls, ["create", "stop"])

    def test_approval_and_legacy_bytes(self):
        initial = self.case.initial
        legacy = replace(self.series, preview=None)
        body = asdict(legacy)
        del body["preview"]
        self.assertEqual(legacy.approval(initial), digest(dict(schema="pod-series-v1", series=body,
                         binding=pod.Rental._binding(initial), deadline=initial["deadline"], quote=initial["quote"])))
        for field, value in asdict(self.series.preview).items():
            changed = replace(self.series.preview, **{field: value+1 if type(value) is int else digest(value)})
            self.assertNotEqual(self.series.approval(initial), replace(self.series, preview=changed).approval(initial))

    def test_preview_budget_before_launch(self):
        quote = pod.QuotePlan(**self.case.initial["quote"]["plan"])
        _, _, down = pod.preflight(self.series, self.case, quote, set())
        self.series = replace(self.series, setup_download=self.series.setup_download + quote.download_bytes - down)
        with self.assertRaisesRegex(pod.Blocked, "traffic"):
            self.execute()
        self.assertEqual(self.case.events, [])
        self.assertEqual(self.case.fake.calls, ["create", "stop"])

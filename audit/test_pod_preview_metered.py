"""Metered V2 import and preview against the synthetic CUDA search fixture."""
import asyncio
from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
import json
from time import time
from unittest.mock import patch

from audit import pod_session as pod, pod_session_preview as preview
from audit.pod_session_limits import OVERHEAD, exchange, paid_inputs
from audit.pod_session_manager import ManagerOperator, Materials
from audit.test_pod_preview_archive import MAX_ARCHIVE, OWNER, RUN, SPLIT, SearchFixture
from manager import pod_api, pod_report_preview
from manager.pod_archive_wire import ledger
from wdv3_server.archive_stream import V2
from wdv3_server.contract import digest, is_hex


class MeteredPreview(SearchFixture):
    def window(self):
        client, plan = self.client, self.spec.plan
        part = pod.Portion(client.session, plan, self.ref, OWNER, RUN, archive_bytes=MAX_ARCHIVE)
        approved = pod_report_preview.Approval(
            self.binding.selection, (self.frame_id,),
            frozenset(e.image_sha256 for e in self.spec.entries), SPLIT)
        handoff = preview.RemoteHandoff(approved, self.binding.key, self.binding.preview_token)
        limits = preview.RemotePreview(
            selection_sha256=sha256(approved.header()).hexdigest(),
            key_sha256=sha256(handoff.key).hexdigest(),
            token_sha256=sha256(handoff.token.encode("ascii")).hexdigest(),
            maximum=self.binding.maximum, timeout_s=self.binding.timeout_s,
            close_reserve_s=self.binding.close_reserve_s)
        series = pod.Series(digest("campaign"), (part,), digest("image"), digest("resources"),
                            install_bytes=1, setup_download=1, setup_s=120, idle_s=60,
                            disk_bytes=1 << 30, ram_bytes=4 << 30, split=SPLIT, preview=limits)
        limits.validate(series)
        preview.authorize(series, handoff, self.spec.entries)
        quote = pod.QuotePlan("offer", "template", "key", 1 << 30, 64 << 20, 64 << 20,
                              120, 120, 60, 120, 60, 100)
        initial = dict(quote=dict(plan=asdict(quote)), since=time(), deadline=client.session.deadline,
                       account="fixture", id="pod", session=client.session.session_id,
                       generation=client.session.generation)
        report = dict(upload=0, download=0, preview=dict(status="incomplete"), confirmed=[])
        window = pod.Window(None, initial, series, report, handoff)
        # Simulate the rental heartbeat only. Window.checkpoint still publishes
        # and verifies its lease; MeteredSSH checks it again before each write.
        self.enterContext(patch.object(window, "supervise", return_value=None))
        window.part = part
        window.lease = client.lease = pod.GuardLease(self.root / "pod-lease.json").exclusive()
        window.checkpoint(issue=True)
        self.addCleanup(client.lease.revoke, client.session)
        window.reserve(*limits.traffic())
        return window

    def connect(self, window, fault):
        client, http = self.client, self.client.transport
        hosts = self.root / "known_hosts"
        hosts.write_text(self.env.host_pin, encoding="ascii")
        self.calls, self.probes, self.downloads = [], [], []

        def body(path, request, reply):
            if path == "/v1/environment":
                challenge, answer = json.loads(request), reply.json()
                self.probes.append((challenge, answer))
                if fault == "nonce" and client.transport.preview is not None:
                    nonce = answer["nonce"]
                    other = ("0" if nonce[0] != "0" else "1") + nonce[1:]
                    return reply.content.replace(nonce.encode(), other.encode(), 1)
            if path.endswith("/report-preview"):
                self.downloads.append((reply.status_code, reply.content))
                if fault == "truncated":
                    # Preserve the actual server Content-Length and consume its claim.
                    return reply.content[:-1]
            return reply.content

        @contextmanager
        def pipe(transport, method, path, headers, blocks, size, seconds):
            transport._before_write()
            self.calls.append((method, path, size))
            with http.response(method, path, headers, blocks, size, seconds) as reply:
                yield reply

        http.body = body
        self.enterContext(patch.object(pod, "search_access", pod_api.search_access))
        self.enterContext(patch.object(pod.SSHTransport, "response", pipe))
        client.transport = pod.MeteredSSH(
            "example", self.env.ssh_user, 22, self.env.api_port, self.root / "key", hosts,
            http.token, window, client.lease, client, window.part)
        self.assertEqual(client.transport.node, client.session.node)

    def run_export(self, fault=None):
        window = self.window()
        part, initial = window.part, window.initial
        binding = dict(instance_id=initial["id"], session=initial["session"],
                       generation=initial["generation"], deadline=initial["deadline"])
        claim = dict(index=0, previous=None, approval=window.series.approval(initial),
                     binding=binding, plan=part.plan.sha256, ref=part.ref,
                     paid=paid_inputs(part, self.spec),
                     pristine=sha256((self.root / "operator.sqlite").read_bytes()).hexdigest())
        pod.write(self.root / "claim-0", claim)
        self.submit_search()
        asyncio.run(self.export(window, claim, fault))

    async def export(self, window, series_claim, fault):
        self.connect(window, fault)
        client, part, report = self.client, window.part, window.report
        material = Materials(self.root, self.spec, {}, vocabulary=self.labels,
                             archive_root=self.root / "import", schema=V2,
                             versions_sha256=part.plan.versions_sha256)
        operator = ManagerOperator(None, {part.plan.sha256: material})
        imported = await operator.archive(client, part, window.limit)
        marker = material.archive_root / part.plan.sha256 / "receipt.json"
        receipt = json.loads(marker.read_bytes())
        self.assertEqual(imported, digest(receipt))
        job = self.check_archive(receipt)
        archive_calls = list(self.calls)
        self.assertEqual(sum(path.endswith("/archive") for _, path, _ in archive_calls), 1)
        self.assertEqual(len(self.probes), 1)

        # The probe and GET are prepaid as one ceiling; archive exchanges
        # are individually charged, including the importer's own challenge.
        up, down = exchange(1024)
        up += OVERHEAD
        down += OVERHEAD + window.series.preview.maximum
        for _, path, size in archive_calls:
            send, receive = exchange(size, MAX_ARCHIVE if path.endswith("/archive") else 0)
            up += send
            down += receive
        self.assertEqual((report["upload"], report["download"]), (up, down))

        async def stage():
            transfer = preview.Transfer(client, material, imported)
            client.transport = replace(client.transport, preview=transfer)
            staged = await preview.stage(window, self.root, transfer)
            self.assertIsNotNone(transfer.permit)
            self.assertEqual(transfer.permit.job, job)
            return staged

        window.staged = await stage()
        self.assertEqual(len(self.probes), 2)
        for challenge, answer in self.probes:
            self.assertTrue(is_hex(challenge["nonce"]))
            self.assertEqual(challenge, dict(client.session.identity(), nonce=challenge["nonce"]))
            self.assertEqual(answer, dict(challenge, environment=asdict(self.env)))
        self.assertNotEqual(self.probes[0][0]["nonce"], self.probes[1][0]["nonce"])
        expected = [("POST", "/v1/environment")]
        if fault != "nonce":
            expected.append(("GET", f"/v1/jobs/{job}/report-preview"))
            self.assertEqual(self.downloads, [(200, self.expected_packet())])
            # A fresh Transfer cannot bypass the durable claim even while
            # the lease is still valid, including after a truncated response.
            self.assertTrue(client.lease.active(client.session))
            self.assertIsNone(await stage())
        else:
            self.assertFalse(self.downloads)
        self.assertEqual([(m, p) for m, p, _ in self.calls[len(archive_calls):]], expected)
        self.assertEqual((report["upload"], report["download"]), (up, down))
        with ledger(client, self.ref, OWNER, RUN) as (db, row):
            if fault == "nonce":
                self.assertIsNone(db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='preview_claims'").fetchone())
            else:
                claim, = db.execute("SELECT ref,job,token_sha256 FROM preview_claims").fetchall()
                self.assertEqual(tuple(claim), (self.ref, job, window.series.preview.token_sha256))

        client.transport.cancelled.set()
        client.lease.revoke(client.session)
        client.transport = None
        series_receipt = dict(claim=digest(series_claim), imported=imported)
        pod.write(self.root / "receipt-0", series_receipt)
        report["confirmed"].append(digest(series_receipt))
        preview.confirm(window)
        self.assertEqual(self.check_archive(receipt), job)
        saved = json.loads((self.root / "receipt-0").read_bytes())
        self.assertEqual(saved, dict(claim=digest(json.loads((self.root / "claim-0").read_bytes())),
                                     imported=digest(receipt)))
        self.assertEqual(report["confirmed"], [digest(saved)])
        if fault:
            self.assertIsNone(window.staged)
            self.assertEqual(report["preview"], {"status": "incomplete"})
            self.assertFalse(list(self.root.glob(".preview-*")))
        else:
            self.assertEqual(report["preview"]["status"], "complete")
            self.assertEqual(report["preview"]["receipt"], digest(saved))
            path, pin = window.staged
            self.assertEqual(path.read_bytes(), self.downloads[0][1])
            self.assertEqual(report["preview"]["package_sha256"], pin)
            self.assertEqual(report["preview"]["spool"], path.name)

    def test_prepaid_probe_and_single_preview_after_import(self):
        self.run_export()

    def test_wrong_challenge_echo_stops_before_claim(self):
        self.run_export("nonce")

    def test_truncated_preview_consumes_claim_but_preserves_archive(self):
        self.run_export("truncated")

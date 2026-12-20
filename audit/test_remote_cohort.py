"""Local synthetic search only. Exercise the delivered planner and the real replay."""
import asyncio
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, Mock, patch

from audit import remote_cuda as cuda, remote_cuda_control as control, remote_ssh as ssh
from audit import test_remote_cuda as simulated
from audit import remote_cohort, remote_cohort_session as supervised
from audit import cohort_registry
from audit.remote_import import ImportSession
from audit.remote_package import (COHORT_OPERATION, LIMITS, batch_range, build_package, campaign,
                                  canonical, operation, verify_before_delivery)
from audit.test_remote_package import fixture, sha
from Scripts.artifact_store import ArtifactStore
from Scripts.remote_snapshot import ReplayStore, snapshot


class Batch(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.job, self.search = fixture(self.base, 5, case=self)
        self.enterContext(patch.dict(sys.modules, torch=None))
        self.enterContext(patch("Scripts.optimizer_executor._preflight_wd", simulated.metadata))
        self.enterContext(patch.object(cuda, "worker_slot", return_value=nullcontext()))

    def prepare(self, index=1, **limits):
        self.batch = dict(self.job, batch=dict(total=5, width=4, index=index, attempt=1),
                          limits=dict(LIMITS, **limits))
        self.path = self.base / f"batch-{index}"
        pin = build_package(self.path, cohort=self.batch)["plan_sha256"]
        self.enterContext(patch.object(cuda, "ROOT", self.path / "code"))
        self.plan = cuda.bundle(self.path, pin)
        self.assertTrue(verify_before_delivery(self.path, pin, self.batch))
        self.assertEqual(ssh.manifest(self.path, pin)[0]["kind"], "cohort")
        packages = dict(row.split("==") for row in
                        (self.path/"code/audit/remote_package_linux.lock").read_text().splitlines()
                        if row and not row.startswith("#"))
        env = dict(python="3.11.17", cuda="12.6", gpu="fixture", packages=packages,
                   ram_mib=16000, vram_mib=12000, transformers=cuda.transformers_version())
        self.enterContext(patch.object(cuda, "installation", return_value=env))
        self.enterContext(patch("Scripts.inference_plan.package_version",
                                side_effect=lambda n: env["transformers"] if n == "transformers"
                                else packages[n.lower()]))
        self.binding = dict(node="n", generation=3, session="test", package_sha256=pin,
                            campaign_sha256=campaign(self.plan), expires=int(time.time()) + 600,
                            transfer_sha256="2"*64, runtime_sha256=sha(canonical(cuda.runtime_identity(env))))
        self.args = self.path, self.binding
        self.store = ArtifactStore(self.base, self.base/"store")
        return self.plan

    def test_partition_and_separate_pins(self):
        for n in (1, 5, 16, 100, 250):
            ranges = [batch_range(j["batch"]) for j in remote_cohort.jobs(
                self.job, total=n, width=16, limits=LIMITS)]
            self.assertEqual([i for r in ranges for i in r], list(range(n)))
        first = self.prepare(0)
        last = self.prepare(1)
        self.assertEqual([len(x["frames"]) for x in (first,last)], [4,1])
        self.assertEqual(campaign(first), campaign(last))
        self.assertEqual([f["image_sha256"] for f in first["frames"] + last["frames"]],
                         [f["image_sha256"] for f in self.search["frames"]])
        self.assertNotIn(b"private-", canonical(last))
        with self.assertRaises(ValueError):
            build_package(self.base/"pilot", pilot=self.job)
        with self.assertRaises(ValueError):
            operation(dict(first, kind="pilot", schema="wdv3-remote-v1"))
        with self.assertRaises(ValueError):
            verify_before_delivery(self.path, self.binding["package_sha256"], self.job)
        for field, value in (("total",4),("index",-1),("index",2),("width",True),("width",17),
                             ("attempt",0),("width",0)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                batch_range(dict(last["batch"], **{field:value}))
        for altered in (dict(last, frames=[]),dict(last, limits=dict(LIMITS,max_model_calls=201)),
                        dict(last, limits=dict(LIMITS,max_model_calls=7))):
            with self.assertRaises(ValueError):
                operation(altered)
        with self.assertRaisesRegex(cuda.Blocked, "campaign"):
            cuda.run(self.path, dict(self.binding, campaign_sha256="0"*64))
        with self.assertRaises(ValueError):
            ssh.reuse_terms("a"*64, self.binding["package_sha256"], last)

    def test_tail_repeat_import_resume_and_restore(self):
        self.prepare()
        local = self.base/"delivery"
        pin = build_package(local, cohort=self.batch)["plan_sha256"]
        self.assertEqual(pin, self.binding["package_sha256"])
        preview = cuda.run(*self.args)
        permit, approval = preview["permit"], preview["confirm_sha256"]
        self.assertEqual(permit["operation"], COHORT_OPERATION)
        self.assertEqual(len(permit["initial_keys"]), 3)
        simulated.CudaTest.simulate(self)
        self.assertEqual(self.calls.count("wd"), 2)
        log = self.log.read_bytes()
        self.assertEqual(json.loads(log.splitlines()[-1])["repeat"]["count"], 6)

        def reopen():
            return ImportSession(self.store, self.path, permit, approval)

        self.log.write_bytes(b"".join(log.splitlines(True)[:3]))
        session = reopen()
        partial = session.ingest(self.path)
        self.assertIsNone(snapshot(self.store, partial, verify=True)["repeat"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            ReplayStore(self.store, snapshot(self.store, partial))
        with self.assertRaises(ValueError):
            session.verify_repeat(partial)
        self.log.write_bytes(log.replace(b'"consumed"', b'"rewritten"'))
        with self.assertRaisesRegex(ValueError, "rewritten"):
            reopen().ingest(self.path)
        self.log.write_bytes(log)
        resumed = reopen()
        ref = resumed.ingest(self.path)
        self.assertEqual(reopen().ingest(self.path), ref)
        saved = reopen()
        saved.restore(ref)
        self.assertEqual(saved.verify_repeat(ref)["count"], 6)
        report = remote_cohort.replay(local, self.store.root, self.batch, pin, approval, ref)
        self.assertEqual(report["count"], 6)
        with self.assertRaises(ValueError):
            remote_cohort.replay(local, self.store.root, self.batch, "0"*64, approval, ref)
        self.assertEqual(self.calls.count("wd"), 2)
        self.assertNotEqual(ref, partial)
        self.log.write_bytes(log[:-1])
        with self.assertRaises(ValueError):
            reopen().ingest(self.path)

    def test_batch_failure_guard_stops_once(self):
        now = int(time.time())
        initial = dict(account="fixture", session="s", generation=3, id="n", status="running",
                       deadline=now+120, initial_cost=1, cost_kop=2, quote=dict(plan=dict(stop_s=60)))
        rental = Mock()
        rental.locked.side_effect = lambda: nullcontext(initial.copy())
        rental.guard = supervised.Rental.guard.__get__(rental)
        rental._binding = supervised.Rental._binding
        rental._claim.return_value = initial
        rental.reconcile.side_effect = [OSError(), dict(initial, status="stopped", observed="stopped",
            desired="stopped", pending=None, compatible=True, currency="RUB", disk_kop_h=3, disk_kop_day=72)]
        with patch.object(supervised, "execute", AsyncMock(side_effect=TimeoutError("expired"))), \
                patch.object(supervised.time, "sleep"), self.assertRaisesRegex(TimeoutError, "expired"):
            supervised.run_batch(rental, initial)
        rental.finish.assert_called_once_with("failure", "s")
        self.assertEqual(rental.reconcile.call_count, 2)

    def test_expansion_stops_before_wd_and_no_automatic_resume(self):
        self.prepare(max_model_calls=8)
        with self.assertRaisesRegex(cuda.Blocked, "call_limit"):
            simulated.CudaTest.simulate(self)
        self.assertNotIn("wd", self.calls)
        self.assertEqual(json.loads(self.log.read_bytes().splitlines()[-1])["event"], "stopped")
        with self.assertRaisesRegex(cuda.Blocked, "unclean"):
            cuda.run(*self.args, self.confirm)

    def test_controller_rejects_wrong_lineage_and_stop_reserve(self):
        plan = self.prepare(0)
        target = dict(instance_id="n", generation=3, session="test", deadline=self.binding["expires"]+300)
        runtime = dict(cuda.runtime_identity(cuda.installation.return_value), platform="linux", arch="x86_64",
                       devices=1, device="cuda", synthetic=sum(i*(i ^ 3) for i in range(16)))
        pin = self.binding["package_sha256"]
        cohort_registry.init(self.batch, self.path, pin, self.store.root)
        registry = cohort_registry.delivery(self.batch, plan, pin, target, reserve=True)
        receipt = dict(**target, plan_sha256=pin, root="wdv3-"+pin, runtime=runtime, phase="cohort",
                       registry_sha256=registry, free_bytes=10**10,
                       **ssh.cohort_terms(plan), host="fixture", port=22, user="worker",
                       installation=dict(reused=True, recipe_sha256="1"*64, python=".wdv3-env/"+"1"*64+"/bin/python"))
        approval = control.digest(receipt)
        receipt.update(sent=[], approval_sha256=approval)
        budget = dict(stop_s=120, export_s=60, work_s=700, budget_kop=100,
                      upload_bytes=10**9, download_bytes=10**9, disk_bytes=10**10)
        state = dict(**target, id="n", quote=dict(within_budget=True,total_kop=99,plan=budget))
        rental = Mock()
        rental.destination.return_value = target
        rental.locked.side_effect = lambda: nullcontext(state)
        args = rental, self.path, self.batch, receipt, approval
        expires = self.binding["expires"]
        binding = control.binding_for(*args,None,None,expires)
        self.assertEqual(binding["campaign_sha256"], campaign(plan))
        with self.assertRaisesRegex(ValueError, "lineage"):
            control.binding_for(*args,self.path/"old","a"*64,expires)
        with self.assertRaisesRegex(ValueError, "reserve"):
            control.binding_for(*args,None,None,expires+120)
        for field in ("upload_bytes", "download_bytes", "disk_bytes"):
            with patch.dict(budget, {field: 1}), self.assertRaisesRegex(ValueError, "budget"):
                control.binding_for(*args,None,None,expires)
        budget["budget_kop"] = 98
        with self.assertRaisesRegex(ValueError, "budget"):
            control.binding_for(*args,None,None,expires)

    def test_manifest_preserves_pin_and_rejects_tampering(self):
        self.prepare(0)
        pin = self.binding["package_sha256"]
        path = self.path / "plan.json"
        raw = path.read_bytes()
        plan, _ = ssh.manifest(self.path, pin)
        self.assertEqual(canonical(plan), raw)
        self.assertEqual(sha(canonical(plan)), pin)
        plan["batch"]["attempt"] += 1
        path.write_bytes(canonical(plan))
        with self.assertRaisesRegex(ValueError, "unapproved manifest"):
            ssh.manifest(self.path, pin)

    def test_delivery_preview_and_claim(self):
        plan = self.prepare(0)
        pin = self.binding["package_sha256"]
        cohort_registry.init(self.batch, self.path, pin, self.store.root)
        remote = self.base/"remote"
        build_package(remote, cohort=self.batch)
        self.enterContext(patch.object(cuda, "ROOT", remote/"code"))
        target = dict(instance_id="n", generation=3, session="test", deadline=self.binding["expires"]+300)
        runtime = dict(cuda.runtime_identity(cuda.installation.return_value), platform="linux", arch="x86_64",
                       devices=1, device="cuda", synthetic=sum(i*(i ^ 3) for i in range(16)))
        rental = Mock(path=self.base/"rental")
        rental.destination.return_value = target
        rental.approved_gpu.return_value = "fixture"
        budget = dict(stop_s=120, export_s=60, work_s=700, budget_kop=100,
                      upload_bytes=10**9, download_bytes=10**9, disk_bytes=10**10)
        state = dict(**target, id="n", quote=dict(within_budget=True,total_kop=99,plan=budget))
        rental.locked.side_effect = lambda: nullcontext(state)
        python = ".wdv3-env/"+"1"*64+"/bin/python"
        conn = Mock()
        conn.get_server_host_key.return_value.get_fingerprint.return_value = "fp"
        conn.start_sftp_client.return_value = nullcontext(Mock())
        phases = []

        async def query(_, cmd, payload):
            if cmd == ssh.command(ssh.FREE_SCRIPT):
                return 10**10
            if cmd == ssh.command(ssh.COHORT_SANDBOX + ssh.PROBE_SCRIPT, python):
                return runtime
            if cmd == ssh.command(ssh.SYNTHETIC_SCRIPT, python):
                pixels = bytes.fromhex(payload)
                return sha(pixels[15:21] + pixels[27:33])
            self.assertEqual(cmd, ssh.command(ssh.COHORT_SANDBOX+control.worker_script("wdv3-"+pin), python))
            return cuda.run(remote, payload["binding"])

        self.enterContext(patch.object(ssh, "pinned_connection", return_value=nullcontext(conn)))
        self.enterContext(patch.object(ssh, "install", AsyncMock(return_value=dict(
            recipe_sha256="1"*64, python=python, reused=True))))
        self.enterContext(patch.object(ssh, "sync", AsyncMock(return_value=[])))
        self.enterContext(patch.object(ssh, "query", query))
        self.enterContext(patch.object(control, "query", query))
        receipt = asyncio.run(ssh.deliver(self.path, pin, rental=rental, job=self.batch, host="host",
            port=22, user="worker", key=None, fingerprint="fp", require_reused=True,
            approve_install=AsyncMock(), approve=lambda r: phases.append(r["phase"]) or True))
        self.assertEqual(phases, ["code", "cohort"])
        files = ssh.install.await_args.args[3]
        self.assertEqual(files["plan.json"], dict(sha256=pin, bytes=len(canonical(plan))))
        self.assertEqual(sum(f["bytes"] for f in files.values()), receipt["capacity"]["payload"])
        self.assertEqual(ssh.sync.await_args.args[4:6], (files, {"plan.json"}))
        self.assertEqual(receipt["campaign_sha256"], campaign(plan))
        file = self.base/"receipt"
        file.write_bytes(canonical(receipt))
        kwargs = dict(rental=rental, directory=self.path, job=self.batch, receipt_file=file,
                      approval=receipt["approval_sha256"], previous_journal=None, previous_plan=None,
                      expires=self.binding["expires"])
        preview = asyncio.run(control.control(conn, **kwargs))
        confirm = preview["confirm_sha256"]
        progress = supervised.Progress(self.store, self.path, confirm)
        kwargs.update(confirmation=confirm, on_progress=progress)
        with patch.object(control, "_with_progress", AsyncMock(side_effect=ConnectionError)) as start:
            with self.assertRaises(ConnectionError):
                asyncio.run(control.control(conn, **kwargs))
            self.assertEqual(len(progress.session.expected), 12)
            with self.assertRaises(FileExistsError):
                asyncio.run(control.control(conn, **kwargs))
            start.assert_awaited_once()

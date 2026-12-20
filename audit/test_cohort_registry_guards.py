"""No provider, database, network, model or real catalog in these fixtures."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from . import cohort_registry as registry
from . import remote_cohort_session as supervised
from . import remote_import as importer
from . import remote_import_cli as cli
from . import remote_ssh as ssh


class Guards(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = SimpleNamespace(root=self.root / "store")
        self.enterContext(patch.object(registry, "load", return_value=(
            self.root, dict(campaign="test", store=str(self.store.root)), self.store)))
        self.enterContext(patch.object(registry.pkg, "verify_before_delivery", return_value=True))

    def request(self, attempt, generation):
        plan = dict(batch=dict(index=0, attempt=attempt))
        target = dict(instance_id="fixture", session=f"s{generation}", generation=generation, deadline=123)
        return {}, plan, registry.digest(plan), target

    def test_racing_attempts_one_index_across_generations(self):
        barrier = threading.Barrier(2)

        def reserve(n):
            request = self.request(n, n)
            barrier.wait(timeout=2)
            try:
                registry.delivery(*request, reserve=True)
            except (TimeoutError, FileExistsError, ValueError):
                return False
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(reserve, (1, 2)))
        self.assertEqual(sum(results), 1)
        registry.delivery(*self.request(results.index(True)+1, results.index(True)+1))
        with self.assertRaisesRegex(ValueError, "reserved"):
            registry.delivery(*self.request(3, 3), reserve=True)

    def test_retry_requires_explicit_pinned_pre_cuda_failure(self):
        job, plan, pin, binding = self.request(1, 1)
        registry.append(self.root / "plan.json", plan)
        ref = registry.delivery(job, plan, pin, binding, reserve=True)
        report = dict(registry_sha256=ref, rental_binding=binding, plan_sha256=pin,
                      stopped=True, billing_verified=True, success=False, cuda_requested=False)
        path = self.root / "summary"
        for change in (dict(stopped=False), dict(billing_verified=False), dict(cuda_requested=True),
                       dict(success=True), dict(rental_binding={}), dict(registry_sha256="wrong")):
            wrong = dict(report, **change)
            path.write_bytes(registry.pkg.canonical(wrong))
            with self.assertRaises(ValueError):
                registry.resolve(job, self.root, pin, path, registry.digest(wrong))
        path.write_bytes(registry.pkg.canonical(report))
        with self.assertRaises(ValueError):
            registry.resolve(job, self.root, pin, path, "0"*64)
        registry.resolve(job, self.root, pin, path, registry.digest(report))
        with self.assertRaises(ValueError):
            registry.delivery(job, plan, pin, binding)
        for request in (self.request(1, 2), self.request(2, 1)):
            with self.assertRaises(ValueError):
                registry.delivery(*request, reserve=True)
        registry.delivery(*self.request(2, 2), reserve=True)
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed failure"):
            registry.delivery(*self.request(2, 2))

    def test_guarded_decline_produces_resolvable_receipt_without_cuda(self):
        _, plan, pin, binding = self.request(1, 1)
        binding["deadline"] = time.time() + 1800
        job = dict(batch=plan["batch"])
        state = dict(id=binding["instance_id"], generation=binding["generation"],
                     session=binding["session"], account="test", deadline=binding["deadline"],
                     quote=dict(plan=dict(stop_s=100, export_s=30)))
        rental = Mock()
        rental.guard.return_value = nullcontext()
        rental.locked.return_value = nullcontext(state)
        work = self.root / "work"
        registry.append(self.root / "plan.json", plan)

        async def decline(*args, on_reserved, **kwargs):
            on_reserved(registry.delivery(job, plan, pin, binding, reserve=True))
            raise PermissionError("fixture")

        with patch.object(supervised, "verify_before_delivery", return_value=True), \
                patch.object(ssh, "deliver", decline), \
                patch.object(supervised.controller, "control", AsyncMock()) as cuda, \
                patch.object(supervised, "stopped", return_value=dict(stopped=True, billing_verified=True)):
            with self.assertRaises(PermissionError):
                supervised.run_batch(rental, state, directory=self.root, job=job, pin=pin,
                                     endpoint={}, approve=lambda _: False, work=work,
                                     store_path=self.store.root)
            rental.guard.assert_called_once()
            cuda.assert_not_awaited()
        path = work / "summary.json"
        report = registry.read(path)
        registry.resolve(job, self.root, pin, path, registry.digest(report))
        registry.delivery(*self.request(2, 2), reserve=True)

    def test_ssh_cli_rejects_before_rental_even_without_job(self):
        argv = ["ssh", str(self.root), "0"*64, "--host", "fixture", "--user", "u",
                "--key", "x", "--port", "22", "--fingerprint", "fp", "--receipt", "unused"]
        with patch.object(sys, "argv", argv), patch.object(ssh, "manifest", return_value=(
                dict(kind="cohort"), set())), patch.object(ssh, "GPU") as gpu, \
                patch.object(ssh, "deliver", AsyncMock()) as deliver:
            with self.assertRaisesRegex(PermissionError, "run_batch"):
                ssh.main()
            gpu.assert_not_called()
            deliver.assert_not_awaited()

    def test_import_cli_no_cohort_start_or_pull_even_with_disguised_job(self):
        registry.append(self.root / "plan.json", dict(kind="cohort"))
        with patch.object(cli, "connect", AsyncMock()) as connect, \
                patch.object(cli, "recover", AsyncMock()) as recover, patch.object(cli, "ArtifactStore") as store:
            for job in ({}, dict(batch={})):
                for pull_only in (True, False):
                    with self.assertRaisesRegex(PermissionError, "run_batch"):
                        asyncio.run(cli.run(self.root, directory=self.root, job=job, pull_only=pull_only))
            store.assert_not_called()
            recover.assert_not_awaited()
            connect.assert_not_awaited()

    def test_pilot_still_uses_original_controller(self):
        registry.append(self.root / "plan.json", dict(kind="pilot"))
        with patch.object(cli, "ArtifactStore"), patch.object(cli, "connect", AsyncMock(
                return_value=dict(complete=True))) as connect:
            result = asyncio.run(cli.run(self.root, directory=self.root, confirmation=None,
                                         job=dict(settings=dict(dataset_root="fixture"))))
        connect.assert_awaited_once()
        self.assertTrue(result["complete"])

    def session(self):
        session = object.__new__(importer.ImportSession)
        session.quarantine = self.root
        session.cohort = True
        session._prefix = b""
        session.repeat = None
        return session

    def test_late_shorter_or_divergent_writer_cannot_replace_journal(self):
        first, late = self.session(), self.session()
        short = b'{"event":"consumed"}\n'
        long = short + b'{"event":"reserved"}\n'
        first._finish_poll(long)
        for log in (short, short + b'{"event":"stopped"}\n'):
            with self.assertRaisesRegex(ValueError, "rewritten"):
                late._finish_poll(log)
            self.assertEqual((self.root / "cuda.jsonl").read_bytes(), long)
        late._finish_poll(long)
        self.assertEqual(late._prefix, long)

    def test_pull_and_offline_writer_contend_before_remote_read(self):
        a, b = self.session(), self.session()
        with a._writer():
            with self.assertRaises(TimeoutError):
                asyncio.run(b.pull(None))
            with self.assertRaises(TimeoutError):
                b.ingest(self.root)
        with b._writer():
            pass

    def test_recovery_requires_common_store_and_exclusive_pull_slot(self):
        binding = dict(node="n", session="s", generation=3)
        claim = cli.sha(cli.canonical(["n", "s", 3]))
        confirmation = registry.digest(binding)
        claims = self.root / "cuda-claims"
        claims.mkdir()
        registry.append(claims / (claim+".json"), dict(permit=binding, confirm_sha256=confirmation))
        registry.append(self.root / "plan.json", dict(kind="cohort"))
        kwargs = dict(directory=self.root, job=dict(batch={}), key=None,
                      receipt_file=self.root / "plan.json", approval=None,
                      previous_journal=None, previous_plan=None, expires=0, confirmation=confirmation,
                      rental=SimpleNamespace(path=self.root / "rental"))
        progress = SimpleNamespace(store=SimpleNamespace(root=self.root))
        with patch.object(cli, "binding_for", return_value=binding), patch.object(cli, "pinned_connection") as net:
            with self.assertRaises(PermissionError):
                asyncio.run(cli.recover(progress, **kwargs))
            progress.store = self.store
            with cli.locked(claims / (claim+".pull.lock")), self.assertRaises(TimeoutError):
                asyncio.run(cli.recover(progress, **kwargs))
            net.assert_not_called()
            self.assertFalse(list(claims.glob("*.pull-*")))

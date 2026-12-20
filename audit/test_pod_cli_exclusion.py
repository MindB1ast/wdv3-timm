"""3.1: competing launchers during a real run_series claim, on a disposable journal."""
import asyncio
import json
import sys
import unittest
from unittest.mock import patch

from . import pod_session as pod, remote_cohort_session as cohort
from . import remote_cuda_control as cuda, remote_import_cli as importer
from . import remote_rental as rental, remote_ssh as ssh, test_pod_session


class CliExclusion(unittest.TestCase):
    def setUp(self):
        # Reuse the three-portion operator, fake GPU and nonce lock, not its tests.
        owner = self.owner = test_pod_session.SessionTest()
        self.addCleanup(owner.doCleanups)
        owner.setUp()
        self.root = owner.root.resolve()

        class JournalRental(rental.Rental):
            def __init__(self, gpu):
                super().__init__(gpu, owner.r.path)

        self.other = JournalRental(owner.r.gpu)
        for module in (ssh, cuda, importer, rental):
            self.enterContext(patch.object(module, "GPU", return_value=owner.r.gpu))
            self.enterContext(patch.object(module, "Rental", JournalRental))
        self.enterContext(patch("builtins.input", side_effect=AssertionError("unexpected approval")))
        self.delivery = self.enterContext(patch.object(ssh, "deliver", side_effect=AssertionError("redelivery")))
        self.connections = [
            self.enterContext(patch.object(module, "pinned_connection", side_effect=AssertionError("SSH")))
            for module in (ssh, cuda, importer)
        ]

    def assert_owner(self):
        owner = self.owner
        self.assertEqual(owner.fake.calls, ["create"])
        self.assertEqual(owner.events, ["deliver", "warm"])
        self.delivery.assert_not_called()
        for connect in self.connections:
            connect.assert_not_called()
        with self.other.locked() as state:
            self.assertEqual(self.other._binding(state), self.other._binding(owner.initial))
            self.assertEqual(state["claimed"], owner.initial["session"])
            self.assertEqual(state["status"], "running")
            self.assertIsNone(state.get("reason"))
            self.assertIsNone(state.get("pending"))
            self.assertEqual(state["stop_tries"], 0)
            self.assertEqual(state["installation"]["bytes"], owner.series.install_bytes)

    def during_warmup(self, compete):
        owner = self.owner
        warm = owner.warm

        async def hold(runtime, deadline):
            result = await warm(runtime, deadline)
            self.assert_owner()
            # Synchronous CLI entry points own their own asyncio.run().
            await asyncio.to_thread(compete)
            self.assert_owner()
            return result

        with patch.object(owner, "warm", hold):
            report = owner.execute()
        self.assertTrue(report["success"])
        self.assertEqual(len(report["confirmed"]), 3)
        self.assertEqual(owner.events.count("deliver"), 1)
        self.assertEqual(owner.events.count("warm"), 1)
        self.assertEqual(owner.fake.calls, ["create", "stop"])

    def test_delivery_cli_and_rental_launches(self):
        def compete():
            receipt = self.root / "receipt"
            argv = ["remote_ssh", str(self.root), "a" * 64, "--host", "host", "--user", "root",
                    "--port", "22", "--key", str(self.root / "absent-key"), "--fingerprint", "fp",
                    "--receipt", str(receipt)]
            with patch.object(ssh, "manifest", return_value=({"kind": "pilot"}, set())), \
                    patch.object(ssh, "regular", side_effect=AssertionError("key access")):
                for flags in ([], ["--install"]):
                    with patch.object(sys, "argv", argv + flags), self.assertRaises(rental.StaleObservation):
                        ssh.main()
                    self.assertFalse(receipt.exists())
                    self.assert_owner()

            plan = self.root / "quote.json"
            plan.write_text(json.dumps(self.owner.initial["quote"]["plan"]), encoding="utf8")
            for action, reason in (("create", "Existing or uncertain rental"),
                                   ("start", "requires confirmed stopped state")):
                with self.assertRaisesRegex(rental.Blocked, reason):
                    rental.main([action, str(plan)])
                self.assert_owner()

        self.during_warmup(compete)

    def test_series_and_cohort_entry_points(self):
        def compete():
            owner = self.owner
            with self.assertRaises(rental.StaleObservation):
                pod.run_series(self.other, owner.initial, owner.series, catalog=owner.root,
                               endpoint=owner.ssh, operator=owner, approval=owner.series.approval(owner.initial))
            self.assert_owner()
            with patch.object(cohort, "stopped") as stopped, patch.object(cohort, "execute") as execute:
                with self.assertRaises(rental.StaleObservation):
                    cohort.run_batch(self.other, owner.initial)
                execute.assert_not_called()
                stopped.assert_not_called()

        self.during_warmup(compete)

    def controller_args(self, *, stale=False):
        initial = self.owner.initial
        plan = self.root / "plan.json"
        plan.write_bytes(ssh.canonical({"kind": "pilot"}))
        pin = cuda.sha(plan.read_bytes())
        job = self.root / "job.json"
        job.write_text(json.dumps({"settings": {"dataset_root": str(self.root)}}))
        journal = self.root / "previous.jsonl"
        journal.write_text("\n".join(json.dumps(dict(plan_digest=pin, event=event))
                                     for event in ("warmup_started", "warmup_interrupted")))
        runtime = dict(python="fixture", cuda="fixture", versions={}, gpu="fixture", ram_mib=1, vram_mib=1)
        terms = dict(host="host", port=22, user="root", instance_id=initial["id"],
                     session=initial["session"], generation=initial["generation"] - int(stale),
                     deadline=initial["deadline"], phase="pilot", root="wdv3-" + pin,
                     plan_sha256=pin, runtime=runtime)
        approval = rental.digest(terms)
        receipt = self.root / "pilot.json"
        receipt.write_bytes(ssh.canonical(dict(terms, approval_sha256=approval, sent=[])))
        expires = int(initial["deadline"]) - 1
        permit = dict(node=terms["instance_id"], session=terms["session"], generation=terms["generation"],
                      package_sha256=pin, transfer_sha256=approval, expires=expires,
                      previous_journal_sha256=cuda.sha(journal.read_bytes()),
                      runtime_sha256=cuda.sha(ssh.canonical(runtime)))
        confirmation = cuda.sha(ssh.canonical(permit))
        claim = cuda.sha(ssh.canonical([permit[k] for k in ("node", "session", "generation")]))
        claims = self.root / "cuda-claims"
        claims.mkdir()
        (claims / (claim + ".json")).write_bytes(ssh.canonical(dict(permit=permit, confirm_sha256=confirmation)))
        # A regular placeholder only; the transport boundary always raises.
        placeholder = self.root / "empty"
        placeholder.touch()
        return ["--directory", str(self.root), "--job", str(job), "--key", str(placeholder),
                "--receipt-file", str(receipt), "--approval", approval, "--previous-plan", pin,
                "--previous-journal", str(journal), "--expires", str(expires), "--confirmation", confirmation]

    def controllers(self, args, exception, message):
        with patch.object(cuda, "verify_before_delivery"), patch.object(cuda, "check_runtime"), \
                patch.object(importer, "ArtifactStore"):
            store = ["--store-path", str(self.root / "store")]
            for module, extra in ((cuda, []), (importer, store), (importer, store + ["--pull-only"])):
                with patch.object(sys, "argv", [module.__name__, *args, *extra]), \
                        self.assertRaisesRegex(exception, message):
                    module.main()

    def test_current_pilot_receipt_excluded_during_series(self):
        args = self.controller_args()
        stopped = pod.stopped

        def verify(*args, **kwargs):
            with self.assertRaises(TimeoutError), rental.execution_lock(self.other):
                self.fail("series released execution lock before reconciliation")
            return stopped(*args, **kwargs)

        with patch.object(pod, "stopped", verify):
            self.during_warmup(lambda: self.controllers(args, TimeoutError, r"Busy: .*\.execution\.lock"))
        with rental.execution_lock(self.other):
            pass  # released after Stop and reconciliation

    def test_busy_barrier_without_claim_preserves_guard_stop(self):
        # A file lock alone does not establish a competing rental owner.
        with rental.execution_lock(self.other), patch.object(pod, "stopped", wraps=pod.stopped) as verify:
            with self.assertRaisesRegex(TimeoutError, r"Busy: .*\.execution\.lock"):
                self.owner.execute()
            verify.assert_called_once()
        self.assertEqual(self.owner.events, [])
        self.assertEqual(self.owner.fake.calls, ["create", "stop"])

    def test_controller_clis_reject_previous_generation_before_ssh(self):
        with self.owner.r.guard(expected=self.other._binding(self.owner.initial)):
            self.controllers(self.controller_args(stale=True), ValueError, "rental or deadline changed")
            for connect in self.connections:
                connect.assert_not_called()
        self.assertEqual(self.owner.fake.calls, ["create", "stop"])

    def test_separate_pilot_controllers_hold_barrier_inside_delivery_guard(self):
        owner = self.owner

        def at_transport(*args, **kwargs):
            with self.assertRaises(TimeoutError), rental.execution_lock(self.other):
                self.fail("controller released execution lock before SSH")
            # The live pilot claim takes precedence over a busy file alone.
            with patch.object(pod, "stopped") as stopped:
                with self.assertRaises(rental.StaleObservation):
                    pod.run_series(self.other, owner.initial, owner.series, catalog=owner.root,
                                   endpoint=owner.ssh, operator=owner, approval=owner.series.approval(owner.initial))
                stopped.assert_not_called()
            self.assertEqual(owner.events, [])
            self.assertEqual(owner.fake.calls, ["create"])
            raise ConnectionError("offline boundary")

        for connect in self.connections:
            connect.side_effect = at_transport
        with owner.r.guard(expected=self.other._binding(owner.initial)):
            self.controllers(self.controller_args(), ConnectionError, "offline boundary")
            self.assertEqual(owner.fake.calls, ["create"])
        self.assertEqual(owner.fake.calls, ["create", "stop"])

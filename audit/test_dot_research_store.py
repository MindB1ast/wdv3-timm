import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from audit.test_dot_research_policy import NOW, Fixture
from manager.catalog import Catalog
from manager.dot_research_policy import PolicyError
from manager.dot_research_store import DotResearchStore, StoreError
from manager.optimizer_store import OptimizerStore

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.work = TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.fx = Fixture(Path(self.work.name))
        self.journal = DotResearchStore(self.fx.catalog)

    def create(self, cycle_id="cycle-1", owner="coord-1", store=None, **kw):
        return (store or self.journal).create_cycle(
            self.fx.policy(**kw), owner=owner, cycle_id=cycle_id,
            access=self.fx.access, now=NOW,
        )

    def test_create_reopen_and_permissions_persist(self):
        created = self.create()
        self.assertEqual(created["state"], "prepared")
        self.assertEqual(created["generation"], 1)
        reopened = DotResearchStore(Catalog(self.fx.root / "manager"))
        loaded = reopened.get_cycle("cycle-1")
        self.assertEqual(loaded["policy_digest"], created["policy_digest"])
        self.assertEqual([p["run_id"] for p in loaded["permissions"]], self.fx.runs)
        self.assertEqual([c["id"] for c in reopened.list_cycles()], ["cycle-1"])
        events = reopened.events("cycle-1")
        self.assertEqual(events[0]["kind"], "created")

    def test_competing_owners_generation_fencing(self):
        self.create()
        taken = self.journal.acquire("cycle-1", "coord-2", now=NOW + 1)
        self.assertEqual(taken["generation"], 2)
        with self.assertRaises(StoreError) as ctx:
            self.journal.record_intent(
                "cycle-1", "coord-1", 1, "submit_question", DIGEST_A, now=NOW + 2
            )
        self.assertEqual(ctx.exception.reason, "stale_generation")
        intent = self.journal.record_intent(
            "cycle-1", "coord-2", 2, "submit_question", DIGEST_A, now=NOW + 3
        )
        self.assertFalse(intent["deduplicated"])
        again = self.journal.record_intent(
            "cycle-1", "coord-2", 2, "submit_question", DIGEST_A, now=NOW + 4
        )
        self.assertTrue(again["deduplicated"])
        self.assertEqual(again["seq"], intent["seq"])

    def test_reserve_atomic_budget_accounting(self):
        self.create()
        reserved = self.journal.reserve(
            "cycle-1", "coord-1", 1, turns=4, series=1, variants=3,
            compute_seconds=60.0, payload_bytes=1000, now=NOW + 1,
        )
        self.assertEqual(reserved["remaining"]["turns"], 2)
        with self.assertRaises(StoreError) as ctx:
            self.journal.reserve(
                "cycle-1", "coord-1", 1, turns=3, now=NOW + 2
            )
        self.assertEqual(ctx.exception.reason, "budget_exhausted")
        loaded = self.journal.get_cycle("cycle-1")
        self.assertEqual(loaded["usage"]["turns"], 4)  # unchanged after refusal
        reopened = DotResearchStore(self.fx.catalog)
        self.assertEqual(reopened.get_cycle("cycle-1")["usage"]["turns"], 4)

    def test_transitions_and_stop_reasons(self):
        self.create()
        with self.assertRaises(StoreError) as ctx:
            self.journal.transition("cycle-1", "coord-1", 1, "series", now=NOW + 1)
        self.assertEqual(ctx.exception.reason, "invalid_state")
        moved = self.journal.transition(
            "cycle-1", "coord-1", 1, "awaiting_dot", now=NOW + 2
        )
        self.assertEqual(moved["state"], "awaiting_dot")
        stopped = self.journal.stop(
            "cycle-1", "coord-1", 1, reason="operator_stop", now=NOW + 3
        )
        self.assertEqual(stopped["state"], "stopped")
        self.assertEqual(stopped["stop_reason"], "operator_stop")
        with self.assertRaises(StoreError):
            self.journal.acquire("cycle-1", "coord-2", now=NOW + 4)
        with self.assertRaises(StoreError):
            self.journal.stop("cycle-1", "coord-1", 1, reason="arbitrary text", now=NOW + 5)

    def test_expired_resume_preserves_cache_pause_usage_and_intents(self):
        deadline = NOW + 100
        self.create(deadline_at=deadline)
        owner = ("cycle-1", "coord-1", 1)
        self.journal.transition(*owner, "awaiting_dot", now=NOW + 1)
        self.journal.reserve(*owner, turns=1, payload_bytes=123, now=NOW + 2)
        self.journal.transition(*owner, "checking", now=NOW + 3)
        self.journal.transition(*owner, "paused", reason="cache_timeout", now=deadline-1)
        paused = self.journal.get_cycle("cycle-1")
        self.assertEqual((paused["state"], paused["stop_reason"], paused["usage"]["turns"]),
                         ("paused", "cache_timeout", 1))
        before = self.journal.intents("cycle-1")
        for issued, applied in ((deadline-1, deadline), (deadline+1, deadline+1)):
            command = self.journal.enqueue_operator_command("cycle-1", "resume", now=issued)
            restarted = DotResearchStore(self.fx.catalog)
            result = restarted.apply_operator_command(command["id"], now=applied)
            self.assertEqual((result["status"], result["reason"]), ("rejected", "deadline"))
            self.assertEqual(restarted.get_cycle("cycle-1"), paused)
            self.assertEqual(restarted.intents("cycle-1"), before)
            event = restarted.events("cycle-1")[0]
            self.assertEqual((event["kind"], event["reason"]), ("command_rejected", "deadline"))

    def test_concurrent_create_same_run_only_one_wins(self):
        outcomes = []

        def attempt(cycle_id):
            store = DotResearchStore(Catalog(self.fx.root / "manager"))
            try:
                store.create_cycle(
                    self.fx.policy(), owner="coord", cycle_id=cycle_id,
                    access=self.fx.access, now=NOW,
                )
                outcomes.append("ok")
            except (PolicyError, StoreError) as exc:
                outcomes.append(exc.reason)

        threads = [threading.Thread(target=attempt, args=(f"cycle-{i}",)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual(sorted(outcomes), ["ok", "run_busy"])
        self.assertEqual(len(self.journal.list_cycles()), 1)

    def test_reserve_strict_types_foreign_permission_and_idempotency(self):
        self.create()
        for bad in ({"turns": 1.5}, {"turns": "1"}, {"turns": True},
                    {"compute_seconds": float("nan")}, {"compute_seconds": float("inf")},
                    {"payload_bytes": 2.5}, {"variants": -1}):
            with self.assertRaises(StoreError) as ctx:
                self.journal.reserve("cycle-1", "coord-1", 1, now=NOW + 1, **bad)
            self.assertEqual(ctx.exception.reason, "invalid_reservation", bad)
        with self.assertRaises(StoreError) as ctx:
            self.journal.reserve(
                "cycle-1", "coord-1", 1, permission_id="foreign-perm", now=NOW + 1
            )
        self.assertEqual(ctx.exception.reason, "invalid_permission")
        first = self.journal.reserve(
            "cycle-1", "coord-1", 1, permission_id="perm-0", turns=1,
            idempotency_key="intent-1", now=NOW + 2,
        )
        self.assertFalse(first["deduplicated"])
        again = self.journal.reserve(
            "cycle-1", "coord-1", 1, permission_id="perm-0", turns=1,
            idempotency_key="intent-1", now=NOW + 3,
        )
        self.assertTrue(again["deduplicated"])
        self.assertEqual(self.journal.get_cycle("cycle-1")["usage"]["turns"], 1)
        with self.assertRaises(StoreError) as ctx:
            self.journal.reserve(
                "cycle-1", "coord-1", 1, permission_id="perm-0", turns=2,
                idempotency_key="intent-1", now=NOW + 4,
            )
        self.assertEqual(ctx.exception.reason, "idempotency_conflict")

    def test_no_new_expenses_from_paused(self):
        self.create()
        self.journal.transition("cycle-1", "coord-1", 1, "paused", now=NOW + 1)
        with self.assertRaises(StoreError) as ctx:
            self.journal.reserve("cycle-1", "coord-1", 1, turns=1, now=NOW + 2)
        self.assertEqual(ctx.exception.reason, "invalid_state")
        with self.assertRaises(StoreError):
            self.journal.record_intent(
                "cycle-1", "coord-1", 1, "submit_question", DIGEST_A, now=NOW + 3
            )
        self.assertEqual(self.journal.get_cycle("cycle-1")["usage"]["turns"], 0)

    def test_previous_optimizer_registry_preserved(self):
        store = OptimizerStore(self.fx.catalog)
        before = store.runs(limit=10)
        self.create()
        self.journal.acquire("cycle-1", "coord-2", now=NOW + 1)
        after = OptimizerStore(self.fx.catalog).runs(limit=10)
        self.assertEqual([r["id"] for r in after], [r["id"] for r in before])
        with self.fx.catalog.open() as db:
            tables = {r[0] for r in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertTrue({"dot_research_cycles", "dot_research_permissions",
                         "dot_research_intents", "dot_research_reservations",
                         "dot_research_events", "optimizer_runs"} <= tables)


if __name__ == "__main__":
    unittest.main(verbosity=2)

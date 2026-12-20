import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from unittest.mock import patch

from . import test_remote_rental as fixtures
from .remote_rental import Blocked, CREATE_VISIBILITY_S


PLAN = replace(fixtures.P, prepare_s=120)


class Gen32(unittest.TestCase):
    setUp = fixtures.Session.setUp
    approve = fixtures.Session.approve

    def test_apply_publishes_id_while_watch_waits_for_visibility(self):
        committed, release = Event(), Event()
        create = self.provider.create
        instance = self.provider.instance
        watch = self.restart()
        watch.monotonic = self.r.monotonic = lambda: self.now
        watch.gpu = fixtures.GPU(self.fake, prefix_matches=lambda value: value == "fixture")
        start = self.now
        history_at = []

        def empty_history():
            history_at.append(self.now - start)
            return []

        def delayed_create(*args):
            result = create(*args)
            self.fake.nodes[0]["status"] = "creating"
            committed.set()
            self.assertTrue(release.wait(3))
            return result

        def first_snapshot(node):
            with self.r.locked() as state:
                self.assertEqual(state["id"], "n")
                self.assertAlmostEqual(self.now - state["since"], 6.513)
                self.assertNotIn("compatible", state)
                self.assertNotIn("claimed", state)
            self.now = start + 7.389
            return instance(node)

        def advance(seconds):
            target = self.now + seconds
            if not release.is_set() and target >= start + 6.513:
                self.now = start + 6.513
                release.set()
                state = applying.result(3)
                self.assertTrue(state["compatible"])
                self.assertEqual(state["observed"], "creating")
                self.assertAlmostEqual(self.now - state["since"], 7.389)
            self.now = max(target, self.now)

        with ThreadPoolExecutor(1) as pool, patch.object(self.provider, "create", delayed_create), \
                patch.object(self.provider, "instance", first_snapshot):
            applying = pool.submit(self.approve, plan=PLAN)
            try:
                self.assertTrue(committed.wait(3))
                with self.r.locked() as state:
                    self.assertEqual((state["since"], state["pending"]), (start, "create"))
                    self.assertIsNone(state.get("id"))
                self.now = start + 4.716
                with patch.object(watch.gpu, "instances", empty_history), \
                        patch("audit.remote_rental.time.sleep", advance), \
                        patch("audit.remote_rental.os.getpid", return_value=999999):
                    state = watch._watch_cycle("nonce")
                    self.assertEqual((state["id"], state["observed"]), ("n", "creating"))
                    self.assertAlmostEqual(history_at[0], 4.716)
                self.assertTrue(release.is_set())
            finally:
                release.set()

        with self.assertRaises(Blocked), self.r.guard():
            self.fail("claimed while creating")
        with self.r.locked() as state:
            self.assertNotIn("claimed", state)
            self.assertIsNone(state["reason"])
        self.fake.nodes[0]["status"] = "running"
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            self.assertEqual(watch._watch_cycle("nonce")["status"], "running")
        with self.r.guard() as node:
            self.assertEqual(node, "n")
            with self.r.locked() as state:
                self.assertEqual(state["claimed"], state["session"])
                self.assertEqual(state["deadline"], start + PLAN.duration)
                self.assertNotIn("monitor_failure", state)
        self.assertEqual(self.fake.calls, ["create", "stop"])
        self.assertEqual(self.fake.nodes[0]["status"], "stopped")


class Creating(unittest.TestCase):
    # Reuse the in-memory journal, fake provider and independent watch fixture.
    approve = fixtures.Session.approve

    def setUp(self):
        fixtures.Session.setUp(self)
        self.r.monotonic = lambda: self.now
        self.fake.lose = "create"
        with self.assertRaisesRegex(Blocked, "Unknown outcome"):
            self.approve(plan=PLAN)
        self.node = self.fake.nodes.pop()
        self.watch = self.restart()
        self.watch.monotonic = lambda: self.now
        self.sleep = self.enterContext(patch("audit.remote_rental.time.sleep", side_effect=self.advance))

    def advance(self, seconds):
        self.now += seconds

    def test_visible_on_next_read(self):
        with self.r.locked() as s:
            beat = s["watch"]

        def publish(seconds):
            self.advance(seconds)
            with self.r.locked() as current:
                self.assertEqual(current["watch"], beat)
                self.assertNotIn("monitor_failure", current)
            self.fake.nodes.append(self.node)

        self.sleep.side_effect = publish
        with self.assertRaises(Blocked):
            self.r.reconcile()
        self.sleep.assert_not_called()
        self.assertEqual(self.watch._watch_cycle("nonce")["status"], "running")
        with self.r.locked() as current:
            self.assertEqual(current["watch"]["at"], self.now)
            self.assertIsNone(current["reason"])
        self.assertEqual(self.fake.calls, ["create"])

    def assert_failure(self):
        with self.assertRaises(Blocked):
            self.watch._watch_cycle("nonce")
        with self.r.locked() as s:
            self.assertEqual(s["monitor_failure"]["phase"], "reconcile")
            self.assertNotIn("watch", s)
        self.assertEqual(self.fake.calls, ["create"])

    def test_timeout_from_commit_then_late_stop(self):
        self.assertEqual(CREATE_VISIBILITY_S, 60)
        self.now += CREATE_VISIBILITY_S - 0.5
        self.assert_failure()
        self.sleep.assert_called_once_with(0.5)
        self.assertEqual(self.now, 160)
        self.fake.nodes.append(self.node)
        self.assertEqual(self.watch._watch_cycle("nonce")["status"], "stopped")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_repeated_empty_history_never_restarts_visibility_window(self):
        self.advance(4.716)
        self.assert_failure()
        self.assertAlmostEqual(self.now, 160)
        with self.r.locked() as state:
            self.assertIsNone(state.get("id"))
            self.assertNotIn("claimed", state)
            self.assertEqual(state["since"], 100)
            self.assertEqual(state["deadline"], 100 + PLAN.duration)

    def test_visibility_window_expires_even_if_wall_clock_stalls(self):
        mono = 159.5
        self.watch.monotonic = lambda: mono

        def wait(seconds):
            nonlocal mono
            mono += seconds
            self.assertLessEqual(mono, 160)

        self.sleep.side_effect = wait
        self.assert_failure()
        self.assertEqual(mono, 160)
        self.assertEqual(self.now, 100)

    def test_guard_cannot_claim_invisible_create(self):
        with self.assertRaises(Blocked), self.r.guard():
            self.fail("claimed without a verified node")
        self.sleep.assert_not_called()
        with self.r.locked() as state:
            self.assertNotIn("claimed", state)
            self.assertEqual(state["pending"], "create")
        self.assertEqual(self.fake.calls, ["create"])

    def test_running_snapshot_alone_does_not_authorize_claim_during_permissions(self):
        self.node["status"] = "creating"
        self.fake.nodes.append(self.node)
        self.r.reconcile()
        self.node["status"] = "running"
        check = self.provider.check

        def before_permissions():
            with self.r.locked() as state:
                self.assertEqual(state["status"], "running")
                binding = self.r._binding(state)
            with self.assertRaises(Blocked):
                self.r._claim(binding)
            with self.r.locked() as state:
                self.assertNotIn("claimed", state)
            return check()

        with patch.object(self.provider, "check", side_effect=before_permissions) as permissions:
            self.watch._watch_cycle("nonce")
        permissions.assert_called_once()
        self.assertEqual(self.fake.calls, ["create"])

    def test_invisible_past_heartbeat_ttl_then_verified_running(self):
        def publish(seconds):
            self.advance(seconds)
            with self.r.locked() as state:
                self.assertEqual(state["pending"], "create")
                self.assertNotIn("claimed", state)
                self.assertNotIn("monitor_failure", state)
                self.assertLess(self.now - state["since"], 60)
                if state.get("watch"):
                    self.assertEqual(state["watch"]["at"], 100)
            if self.now >= 130:
                self.fake.nodes.append(self.node)

        self.sleep.side_effect = publish
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            self.assertEqual(self.watch._watch_cycle("nonce")["status"], "running")
        with self.r.locked() as state:
            self.assertGreater(state["watch"]["at"] - state["since"], 25)
            self.assertTrue(state["compatible"])
            self.assertEqual(state["deadline"], 100 + PLAN.duration)
        with self.r.guard() as node:
            self.assertEqual(node, "n")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_transient_reads_while_creating_do_not_reissue_create(self):
        self.node["status"] = "creating"
        self.fake.nodes.append(self.node)
        self.watch._watch_cycle("nonce")
        with self.r.locked() as state:
            self.assertEqual((state["observed"], state["pending"]), ("creating", "create"))
            self.assertTrue(state["compatible"])
        self.advance(8)
        self.node["status"] = "running"
        with patch.object(self.provider, "instance",
                          side_effect=[TimeoutError(), ConnectionResetError(), self.node]) as reads:
            self.assertEqual(self.watch._watch_cycle("nonce")["status"], "running")
        self.assertEqual(reads.call_count, 3)
        with self.r.locked() as state:
            self.assertIsNone(state["pending"])
            self.assertNotIn("monitor_failure", state)
            self.assertNotIn("claimed", state)
        self.assertEqual(self.fake.calls, ["create"])

    def test_verified_creating_can_finish_boot_after_visibility_window(self):
        self.node["status"] = "creating"
        self.fake.nodes.append(self.node)
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            for _ in range(9):
                state = self.watch._watch_cycle("nonce")
                self.assertEqual(state["observed"], "creating")
                self.assertNotIn("claimed", state)
                self.advance(8)
            self.node["status"] = "running"
            self.assertEqual(self.watch._watch_cycle("nonce")["status"], "running")
        with self.r.guard() as node:
            self.assertEqual(node, "n")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_account_changed_during_visibility_wait(self):
        def change(seconds):
            self.advance(seconds)
            self.fake.account = "other"

        self.sleep.side_effect = change
        self.assert_failure()
        self.sleep.assert_called_once()

    def test_ambiguous_after_empty_history_never_selects_one_match(self):
        def duplicate(seconds):
            self.advance(seconds)
            self.fake.nodes.extend([self.node, dict(self.node, id="other")])

        self.sleep.side_effect = duplicate
        with patch.object(self.provider, "instance", side_effect=AssertionError):
            self.assert_failure()
        self.sleep.assert_called_once()
        with self.r.locked() as state:
            self.assertIsNone(state.get("id"))

    def test_visible_creating_node_at_budget_limit_stops_without_claim(self):
        self.node.update(status="creating", cost_so_far_kop=80)
        self.fake.nodes.append(self.node)
        self.watch._watch_cycle("nonce")
        with self.r.locked() as state:
            self.assertEqual((state["reason"], state["status"]), ("budget", "stopped"))
            self.assertNotIn("claimed", state)
        self.assertEqual(self.fake.calls, ["create", "stop"])
        self.sleep.assert_not_called()

    def test_cancel_during_visibility_wait_prevents_claim_and_stops_late_node(self):
        def cancel(seconds):
            self.advance(seconds)
            with self.r.locked() as state:
                state["reason"] = "cancel"

        self.sleep.side_effect = cancel
        self.assert_failure()
        self.sleep.assert_called_once()
        self.fake.nodes.append(self.node)
        self.watch._watch_cycle("nonce")
        with self.r.locked() as state:
            self.assertEqual((state["reason"], state["status"]), ("cancel", "stopped"))
            self.assertNotIn("claimed", state)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_duplicate(self):
        self.fake.nodes.extend([self.node, dict(self.node, id="other")])
        self.assert_failure()
        self.sleep.assert_not_called()

    def test_wrong_account(self):
        self.fake.account = "other"
        self.assert_failure()
        self.sleep.assert_not_called()

    def test_incomplete_history(self):
        with patch.object(self.provider, "instances", side_effect=Blocked("Incomplete account history")):
            self.assert_failure()
        self.sleep.assert_not_called()

    def test_stop_reserve(self):
        with self.r.locked() as s:
            s["deadline"] = self.now + fixtures.P.stop_s + 11
        self.assert_failure()
        self.sleep.assert_not_called()

    def test_budget_boundary(self):
        with self.r.locked() as s:
            s["quote"]["plan"]["budget_kop"] = 1
        self.assert_failure()
        self.sleep.assert_not_called()

    def test_cancel(self):
        with self.r.locked() as s:
            s["reason"] = "cancel"
        self.assert_failure()
        self.sleep.assert_not_called()

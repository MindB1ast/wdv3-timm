import unittest
from unittest.mock import patch

from . import test_remote_rental as fixtures
from .remote_rental import _watch_interval


class UploadInterval(unittest.TestCase):
    def test_only_current_claimed_large_installation(self):
        installation = dict(session="s", bytes=1_000_000_000)
        state = dict(status="running", session="s", claimed="s", installation=installation)
        self.assertEqual(_watch_interval(state), 5)
        for change in (dict(status="unknown"), dict(claimed="old"), dict(claimed=None),
                       dict(installation=None), dict(installation=dict(installation, session="old")),
                       dict(installation=dict(installation, bytes=999_999_999)),
                       dict(pending="stop"), dict(reason="cancel"), dict(monitor_failure={"at": 1})):
            with self.subTest(change=change):
                self.assertEqual(_watch_interval(dict(state, **change)), 8)

    def scenario(self, size, expected_pause, durations):
        f = fixtures.Session()
        self.addCleanup(f.doCleanups)
        f.setUp()
        sleep = f.active_watch(fixtures.LONG_WATCH, age=0)
        if size is not None:
            with f.r.locked() as state:
                state["claimed"] = state["session"]
                state["installation"] = dict(session=state["session"], bytes=size)

        retry_wait = sleep.side_effect
        self.failures = []

        def wait(seconds):
            if sleep.call_count == 1:
                self.assertEqual(seconds, expected_pause)
                f.now += seconds
                f.mono += seconds
                f.timed_reads(durations)
            else:
                with f.r.locked() as state:
                    if state.get("watch_recovery", {}).get("outcome") != "retry":
                        raise KeyboardInterrupt
                    recovery = state["watch_recovery"]
                    self.failures.append((recovery["phase"], recovery["code"]))
                retry_wait(seconds)

        sleep.side_effect = wait
        with patch("builtins.print"), self.assertRaises(KeyboardInterrupt):
            f.r._watch_loop("nonce")
        with f.r.locked() as state:
            return state.copy(), f.fake.calls

    # Slow permissions, then a GET timeout, then a healthy observation.
    transient = [2, 2, 8, 1, 1, 1, 8] + [.5]*6

    def test_eight_second_pause_now_leaves_room_for_next_backoff(self):
        state, calls = self.scenario(999_999_999, 8, self.transient)
        self.assertEqual(state["watch_recovery"]["outcome"], "recovered")
        self.assertEqual(state["watch_recovery"]["failures"], 2)
        self.assertEqual(calls, ["create"])

    def test_five_second_pause_recovers_after_two_timeouts(self):
        state, calls = self.scenario(1_000_000_000, 5, self.transient)
        self.assertEqual(state["watch_recovery"]["outcome"], "recovered")
        self.assertEqual(state["watch_recovery"]["failures"], 2)
        self.assertEqual(calls, ["create"])

    def test_gen30_three_timeouts_then_success_after_heartbeat_ttl(self):
        state, calls = self.scenario(None, 8, [8]*3 + [.5]*6)
        self.assertNotIn("claimed", state)
        self.assertNotIn("installation", state)
        self.assertEqual(self.failures, [("reconcile", "timeout")]*3)
        self.assert_recovered_after_ttl(state, calls)

    def test_claimed_upload_recovers_after_three_permissions_timeouts(self):
        state, calls = self.scenario(1_000_000_000, 5, [2, 2, 8, 1, 1, 1]*3 + [.5]*6)
        self.assertEqual(self.failures, [("permissions", "timeout")]*3)
        self.assert_recovered_after_ttl(state, calls)

    def assert_recovered_after_ttl(self, state, calls):
        recovery = state["watch_recovery"]
        self.assertEqual((recovery["failures"], recovery["code"], recovery["outcome"]),
                         (3, "timeout", "recovered"))
        self.assertEqual(recovery["last_ok"], 100)
        self.assertGreater(state["watch"]["at"], 125)
        self.assertLess(state["watch"]["at"], 190)
        self.assertEqual(state["deadline"], 100 + fixtures.LONG_WATCH.duration)
        self.assertIsNone(state["reason"])
        self.assertNotIn("monitor_failure", state)
        self.assertEqual(calls, ["create"])

    def test_prolonged_outage_still_stops(self):
        state, calls = self.scenario(1_000_000_000, 5, [8]*90)
        self.assertNotIn("watch", state)
        self.assertEqual(state["reason"], "monitor_failure")
        self.assertEqual(state["monitor_failure"]["code"], "timeout")
        self.assertEqual(state["watch_recovery"]["outcome"], "window")
        self.assertLessEqual(state["monitor_failure"]["at"] - state["watch_recovery"]["last_ok"], 90)
        self.assertEqual(state["status"], "stopped")
        self.assertEqual(calls, ["create", "stop"])

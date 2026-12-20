"""Conditional examples, never measured tenant timings."""
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import pod_tenant_smoke_plan as smoke
from .pod_tenant_timing import Slot, analyze, main
from .test_pod_tenant_smoke_plan import inventory


class TimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        profile, size = smoke._profile(inventory())
        cls.report = smoke._rehearse(tuple(smoke._pair(profile, "d"*64)), 12000, size)

    first = Slot(3, 5, 40, 12, 95)
    second = Slot(4, 6, 35, 10, 160)

    def scenario(self, **changes):
        args = dict(setup_s=2699, first=self.first, second=self.second, close_s=10)
        return analyze(self.report, **{**args, **changes})

    def test_existing_and_full_reserve(self):
        saved = deepcopy(self.report)
        result = self.scenario()
        self.assertEqual(self.report, saved)
        self.assertFalse(result["authorized"])
        self.assertFalse(result["runtime_verified"])
        self.assertEqual(result["work_end_s"], 3119)
        original = result["original"]
        self.assertEqual(original["violations"], [])
        self.assertEqual(original["first_export_strict_upper_s"], 99)
        self.assertEqual(original["previous_until_margin_with_reserve_s"], -81)
        self.assertEqual(original["slots"][1]["activation_end_s"], 2966)
        self.assertEqual(original["slots"][1]["result_s"], 3007)
        self.assertEqual(original["close_end_s"], 3177)
        reserved = result["full_first_export_reserve"]
        self.assertEqual(reserved["violations"], [])
        self.assertEqual(result["proposed_first_until_s"], 3052)
        self.assertEqual(reserved["slots"][0]["export_cutoff_s"], 3047)
        self.assertEqual(reserved["slots"][1]["result_s"], 3092)
        self.assertEqual(reserved["close_end_s"], 3262)

    def test_previous_until_applies_only_to_activation(self):
        for export, fails in ((98, False), (99, True)):
            result = self.scenario(first=replace(self.first, export_s=export))
            errors = result["original"]["violations"]
            self.assertEqual(errors, ["activate2: 2970 >= previous_until 2970"] if fails else [])
            self.assertEqual(result["proposed_first_until_s"], 3052)

    def test_claim_before_idle_avoids_false_refusal_but_costs_work_time(self):
        # Both would take 16 s if the claims were charged to idle.
        first = replace(self.first, claim_s=8, export_s=80)
        second = replace(self.second, claim_s=6)
        result = self.scenario(first=first, second=second)
        original = result["original"]
        self.assertEqual(original["violations"], [])
        self.assertEqual(original["first_export_strict_upper_s"], 85)
        self.assertEqual(original["slots"][1]["activation_end_s"], 2965)
        self.assertEqual(result["proposed_first_until_s"], 3066)
        self.assertEqual(result["full_first_export_reserve"]["slots"][1]["result_s"], 3106)
        late = self.scenario(first=first, second=replace(second, claim_s=19))
        self.assertIn("queue2: 3119 >= work_end 3119",
                      late["full_first_export_reserve"]["violations"])
        self.assertIsNone(late["proposed_first_until_s"])

    def test_setup_limit_and_early_work_end(self):
        result = self.scenario(setup_s=2700)
        self.assertIn("setup: 2820 >= setup_limit 2820", result["original"]["violations"])
        self.assertIsNone(result["proposed_first_until_s"])
        early = self.scenario(setup_s=2400, first=replace(self.first, export_s=179))
        self.assertEqual(early["work_end_s"], 2820)
        self.assertEqual(early["original"]["first_until_s"], 2970)
        self.assertEqual(early["original"]["violations"], [])

    def test_shared_idle_and_independent_poll_count(self):
        for change, error in (
            (dict(inputs_s=11), "inputs2: 2977 >= idle 2977"),
            (dict(polls=13), "queue2: 13 > max_polls 12"),
            (dict(queue_s=9), "queue2: 9 < poll sleeps 10"),
        ):
            with self.subTest(change=change):
                result = self.scenario(second=replace(self.second, **change))
                self.assertIn(error, result["original"]["violations"])
                self.assertIsNone(result["proposed_first_until_s"])

    def test_no_room_for_second_queue_or_first_boundary(self):
        result = self.scenario(second=replace(self.second, queue_s=62))
        self.assertEqual(result["original"]["violations"], [])
        self.assertIn("queue2: 3119 >= work_end 3119",
                      result["full_first_export_reserve"]["violations"])
        self.assertIsNone(result["proposed_first_until_s"])
        result = self.scenario(first=replace(self.first, queue_s=107))
        self.assertIn("proposed_until: 3119 >= work_end 3119",
                      result["full_first_export_reserve"]["violations"])
        self.assertIsNone(result["proposed_first_until_s"])

    def test_export_and_close_strict_limits(self):
        result = self.scenario(first=replace(self.first, export_s=180))
        self.assertIn("export1: 3047 >= export_cap 3047",
                      result["full_first_export_reserve"]["violations"])
        self.assertIsNone(result["proposed_first_until_s"])
        result = self.scenario(close_s=20)
        self.assertEqual(result["original"]["violations"], ["close: 3187 >= last_export 3187"])
        self.assertIsNone(result["proposed_first_until_s"])
        result = self.scenario(close_s=30, second=replace(self.second, export_s=120))
        self.assertEqual(result["original"]["violations"], ["close: 3157 >= ssh_close 3157"])
        result = self.scenario(close_s=29, second=replace(self.second, export_s=150))
        self.assertEqual(result["original"]["violations"], [])
        self.assertEqual(result["full_first_export_reserve"]["violations"], [])

    def test_equal_slot_and_export_cutoffs(self):
        for changes, error in (
            (dict(first=replace(self.first, export_s=103)), "export1: 2970 >= slot_until 2970"),
            (dict(first=replace(self.first, queue_s=143)), "queue1: 2970 >= slot_until 2970"),
            (dict(second=replace(self.second, export_s=180)), "export2: 3187 >= export_cap 3187"),
        ):
            with self.subTest(error=error):
                self.assertIn(error, self.scenario(**changes)["original"]["violations"])

    def test_cli_only_emits_demo_and_unchecked_limits(self):
        line = json.dumps(dict(self.report, ok=True))
        sample = "minimum sampled MiB 1369"
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "private.log"

            def invoke(text, status):
                path.write_bytes(text.encode())
                with redirect_stdout(StringIO()) as output:
                    self.assertEqual(main([str(path)]), status)
                self.assertNotIn("private", output.getvalue())
                return json.loads(output.getvalue())

            demo = invoke(line, 0)
            self.assertEqual(demo, invoke(line + "\r\n" + sample + "\r\n", 0))
            self.assertFalse(demo["authorized"])
            self.assertNotIn("upload_bytes", demo)
            self.assertEqual(demo["demo_assumptions"]["slots"][0]["claim_s"], 0)
            self.assertEqual(demo["proposed_first_until_s"], 3052)
            limits = demo["unchecked_limits"]
            self.assertEqual((limits["ssh_launch_s"], limits["ssh_warm_s"],
                              limits["ssh_health_s"]), (300, 300, 10))
            self.assertIn("rounding", limits["manager_lease"])
            for bad in ("", "[]", "private\n" + line, line + " private", line + "\n\n",
                        line + "\n" + sample + "\n" + sample, line + "\n" + sample + " private",
                        line + "\nminimum sampled MiB -1", json.dumps(self.report),
                        '{"ok": true,' + line[1:], '{"private": 1,' + line[1:]):
                with self.subTest(length=len(bad)):
                    self.assertEqual(invoke(bad, 1)["reason"], "invalid_smoke_log")

    def test_reject_drift_and_invalid_assumptions(self):
        for override in (dict(ok=False), dict(first_until_s=2971), dict(authorized=True)):
            with self.assertRaises(ValueError):
                analyze({**self.report, **override}, setup_s=2699, first=self.first,
                        second=self.second, close_s=10)
        for value in (True, -1, 1.5):
            with self.assertRaises(ValueError):
                self.scenario(first=replace(self.first, polls=value))
            with self.assertRaises(ValueError):
                self.scenario(second=replace(self.second, claim_s=value))

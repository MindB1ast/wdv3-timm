"""Prepare-only orchestration, with real campaign manifests and receipt files."""
import io
import json
import os
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from audit import pod_campaign_measure as bench
from wdv3_server.contract import digest


class PrepareMeasurementTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.server = Mock(root=self.root, env={"TOKEN": "private-value"}, pid=987)
        self.server.verify.side_effect = self.verify
        self.envelopes = {}
        self.prepare = patch.object(bench.fixture, "prepare_inputs", side_effect=self.prepare_inputs)
        self.prepare.start()
        self.addCleanup(self.prepare.stop)
        self.change_claim = lambda claim: None
        self.change_raw = lambda raw: None
        self.run_id = lambda count: f"{count:032x}"

    def prepare_inputs(self, entries, run_id):
        envelope = {"job_id": "a" * 32, "result": {
            "frames": [{"ref": entry.ref} for entry in entries]}}
        self.envelopes[len(entries), run_id] = envelope
        return envelope

    def verify(self, count, run_id):
        self.server.stop.assert_called_once_with()
        return self.envelopes[count, run_id]

    def measured(self, argv, *, inputs, inputs_path, receipt_path, server_pid, env, **kwargs):
        self.assertEqual(argv, bench.CLIENT)
        self.assertEqual(server_pid, self.server.pid)
        self.assertEqual(env, self.server.env)
        self.assertNotIn("private-value", str(argv))
        self.server.stop.assert_not_called()
        run_id = self.run_id(len(inputs))
        bench._client(inputs_path, receipt_path, run_id)
        claim = json.loads(receipt_path.read_text(encoding="utf-8"))
        self.change_claim(claim)
        receipt_path.write_text(json.dumps(claim), encoding="utf-8")
        raw = dict(
            run_id=run_id, measurement_accepted=True, end_to_end_verified=False,
            inputs=bench.memory.summarize_inputs(inputs), samples=4, peak_private_bytes=None,
            peak_rss_bytes=1234567, min_available_bytes=987654321, elapsed_seconds=0.234567,
            returncode=0, server_checks=5, server_outside_seen=5, server_excluded_verified=True,
            limits={"reserve_mib": 768}, rejection_reasons=[],
            low_ram=dict(limits={"tree_metric": "rss"}, status="completed", diagnosis="private-value"),
            guard=dict(violations=[], observed_tree_accounted=True, token_verified=True,
                       pillow_guard_verified=True,
                       final={"guard_token": "private-value"}))
        self.change_raw(raw)
        return raw

    def report(self, *, small=False, small_fixture=None, server_memory=False):
        self.server.entries = tuple(bench.fixture._inputs(
            self.root, small=small if small_fixture is None else small_fixture))
        with patch.object(bench.fixture, "campaign_fixture") as factory, \
                patch.object(bench.memory, "measure_client", side_effect=self.measured), \
                redirect_stdout(io.StringIO()) as output:
            factory.return_value.__enter__.return_value = self.server
            argv = ["--small"] if small else []
            if server_memory:
                argv.append("--server-memory")
            code = bench.main(argv)
            factory.assert_called_once_with(small=small)
        text = output.getvalue()
        self.assertNotIn("private-value", text)
        self.assertNotIn(self.root.name, text)
        report = json.loads(text)
        self.assertEqual(code, 0 if report["prepare_measurement_accepted"] else 1)
        self.assertFalse(report["end_to_end_verified"])
        return report

    def test_default_both_verified_after_stop(self):
        report = self.report()
        self.assertTrue(report["prepare_measurement_accepted"], report)
        self.assertTrue(report["require_50mp"])
        self.assertEqual(set(report["scenarios"]), {"1", "100"})
        for name, row in report["scenarios"].items():
            self.assertTrue(row["scenario_accepted"])
            self.assertNotIn("server_memory", row)
            self.assertEqual(row["inputs"]["max_jpeg_pixels"], 50_000_000)
            self.assertEqual(row["inputs"]["count"], int(name))
            self.assertEqual(row["peak_rss_bytes"], 1234567)
            self.assertIsNone(row["peak_private_bytes"])
            self.assertEqual(row["elapsed_seconds"], 0.234567)
            self.assertEqual(row["result_sha256"], digest(self.envelopes[int(name), row["run_id"]]))

    def server_probe(self):
        self.server.env[bench.fixture._ENV] = json.dumps(
            dict(pid=self.server.pid, created=123.5, token="private-value"))
        probe = Mock()
        probe.NoSuchProcess = ProcessLookupError
        probe.AccessDenied = PermissionError
        process = probe.Process.return_value
        process.create_time.return_value = 123.5
        process.is_running.return_value = True
        process.memory_info.return_value = Mock(rss=500, private=300)
        modules = patch.dict("sys.modules", psutil=probe)
        modules.start()
        self.addCleanup(modules.stop)
        return probe

    def test_separate_server_windows(self):
        probe = self.server_probe()
        observed = threading.Event()
        workers = {}

        def info():
            peak = workers.setdefault(threading.current_thread(), 700 if workers else 900)
            observed.set()
            return Mock(rss=peak, private=400)

        def await_sample(raw):
            observed.clear()
            self.assertTrue(observed.wait(3))

        probe.Process.return_value.memory_info.side_effect = info
        self.change_raw = await_sample
        with patch.object(bench, "SERVER_MAX_GAP", 5):
            report = self.report(server_memory=True)
        self.assertTrue(report["prepare_measurement_accepted"], report)
        self.assertEqual(len(workers), 2)
        self.assertTrue(all(not worker.is_alive() for worker in workers))
        for call in probe.Process.call_args_list:
            self.assertEqual(call.args, (self.server.pid,))
        for name, peak in (("1", 900), ("100", 700)):
            row = report["scenarios"][name]
            self.assertEqual(row["peak_rss_bytes"], 1234567)
            self.assertIsNone(row["peak_private_bytes"])
            stats = row["server_memory"]
            self.assertEqual(stats["window"],
                             "whole_run_campaign_including_input_checks_and_report_write")
            self.assertTrue(stats["complete"])
            self.assertEqual(stats["create_time"], 123.5)
            self.assertEqual(stats["peak_rss_bytes"], peak)
            self.assertEqual(stats["peak_private_bytes"], 400)
            self.assertGreaterEqual(stats["samples"], 3)
            self.assertEqual(stats["samples"], stats["periodic_samples"] + 2)
            self.assertGreater(stats["interval_seconds"], 0)
            self.assertGreater(stats["max_gap_seconds"], 0)
            self.assertGreaterEqual(stats["elapsed_seconds"], stats["max_gap_seconds"])

    def test_server_pid_reused_before_first_sample(self):
        process = self.server_probe().Process.return_value
        process.create_time.return_value = 124.5
        report = self.report(server_memory=True)
        self.assertFalse(report["prepare_measurement_accepted"])
        self.assertFalse(self.envelopes)
        process.memory_info.assert_not_called()
        self.assertIn("identity_mismatch", report["scenarios"]["1"]["server_memory"]["errors"])

    def test_server_read_error_after_client_is_not_accepted(self):
        process = self.server_probe().Process.return_value
        workers = []

        def fail():
            workers.append(threading.current_thread())
            raise PermissionError("private-value")

        def denied(raw):
            process.memory_info.side_effect = fail

        self.change_raw = denied
        report = self.report(server_memory=True)
        self.assertFalse(report["prepare_measurement_accepted"])
        first = report["scenarios"]["1"]
        self.assertIn("access_denied", first["server_memory"]["errors"])
        self.assertIn("server_memory_incomplete", first["rejection_reasons"])
        self.assertFalse(first["scenario_accepted"])
        self.assertTrue(report["scenarios"]["100"]["partial"])
        self.assertTrue(workers)
        self.assertTrue(all(not worker.is_alive() for worker in workers))

    def test_sampling_gap_rejects_even_with_periodic_samples(self):
        process = self.server_probe().Process.return_value
        observed = threading.Event()

        def info():
            observed.set()
            return Mock(rss=500, private=300)

        def wait_periodic(raw):
            observed.clear()
            self.assertTrue(observed.wait(3))

        process.memory_info.side_effect = info
        self.change_raw = wait_periodic
        with patch.object(bench, "SERVER_MAX_GAP", 0.001):
            report = self.report(server_memory=True)
        self.assertFalse(report["prepare_measurement_accepted"])
        for row in report["scenarios"].values():
            stats = row["server_memory"]
            self.assertGreater(stats["periodic_samples"], 0)
            self.assertEqual(stats["errors"], ["sampling_gap"])
            self.assertFalse(stats["complete"])
            self.assertFalse(row["scenario_accepted"])

    def test_campaign_exception_stops_sampler_and_keeps_partial(self):
        probe = self.server_probe()
        workers = []

        def info():
            workers.append(threading.current_thread())
            return Mock(rss=500, private=300)

        probe.Process.return_value.memory_info.side_effect = info
        with patch.object(bench.memory, "run_campaign", side_effect=TimeoutError("private-value")):
            report = self.report(server_memory=True)
        self.assertIn("measurement_timeout", report["rejection_reasons"])
        self.assertFalse(report["prepare_measurement_accepted"])
        first = report["scenarios"]["1"]
        self.assertTrue(first["partial"])
        self.assertFalse(first["server_memory"]["complete"])
        self.assertGreaterEqual(first["server_memory"]["samples"], 2)
        self.assertTrue(all(not worker.is_alive() for worker in workers))
        self.server.verify.assert_not_called()

    def check_stuck_query(self, *, preflight):
        process = self.server_probe().Process.return_value
        release = threading.Event()
        workers = []

        def blocked():
            workers.append(threading.current_thread())
            release.wait(5)
            return Mock(rss=999, private=600)

        if preflight:
            process.memory_info.side_effect = blocked
        else:
            def block_final(raw):
                process.memory_info.side_effect = blocked

            self.change_raw = block_final
        try:
            with patch.object(bench, "SERVER_WAIT", 0.25), patch.object(bench, "SERVER_INTERVAL", 60):
                report = self.report(server_memory=True)
            self.assertFalse(report["prepare_measurement_accepted"])
            self.assertEqual(set(report["scenarios"]), {"1"})
            stats = report["scenarios"]["1"]["server_memory"]
            self.assertIn("sampler_join_timeout", stats["errors"])
            self.assertIn("preflight_timeout" if preflight else "missing_final_sample", stats["errors"])
            self.assertFalse(stats["complete"])
            self.assertTrue(workers[0].daemon)
            self.assertTrue(workers[0].is_alive())
            if preflight:
                self.assertFalse(self.envelopes)
        finally:
            release.set()
            for worker in workers:
                worker.join(timeout=2)
                self.assertFalse(worker.is_alive())

    def test_stuck_preflight_is_bounded(self):
        self.check_stuck_query(preflight=True)

    def test_stuck_final_sample_is_bounded(self):
        self.check_stuck_query(preflight=False)

    def test_boundary_samples_alone_do_not_count(self):
        self.server_probe()
        with patch.object(bench, "SERVER_INTERVAL", 60):
            report = self.report(server_memory=True)
        self.assertFalse(report["prepare_measurement_accepted"])
        for row in report["scenarios"].values():
            self.assertTrue(row["prepare_verified"])
            self.assertFalse(row["scenario_accepted"])
            self.assertEqual(row["server_memory"]["samples"], 2)
            self.assertIn("no_periodic_samples", row["server_memory"]["errors"])

    def test_control_explicit(self):
        report = self.report(small=True)
        self.assertTrue(report["prepare_measurement_accepted"], report)
        self.assertFalse(report["require_50mp"])
        self.assertEqual(report["scenarios"]["1"]["inputs"]["max_jpeg_pixels"], 1_000_000)

    def test_control_rejected_by_default(self):
        report = self.report(small_fixture=True)
        self.assertIn("manifest_failed", report["rejection_reasons"])
        self.assertFalse(self.envelopes)

    def test_receipt_rechecked_after_measurement(self):
        def tamper(claim):
            claim.update(run_id="f" * 32, result_sha256="b" * 64)
            claim["processed_refs"].reverse()

        self.change_claim = tamper
        report = self.report()
        self.assertFalse(report["prepare_measurement_accepted"])
        reasons = report["scenarios"]["100"]["rejection_reasons"]
        for field in ("run_id", "processed_refs", "result_sha256"):
            self.assertIn(f"receipt_{field}_mismatch", reasons)

    def test_verified_receipts_cannot_override_refusal(self):
        def refuse(raw):
            raw.update(measurement_accepted=False, rejection_reasons=[
                "monitor_status:stopped:reserve_below_minimum", "receipt_missing:private-value"])
            raw["low_ram"].update(status="stopped", stop_reason="reserve_below_minimum")
            raw["guard"]["violations"].append(dict(category="local_decode", detail="private-value"))

        self.change_raw = refuse
        report = self.report()
        self.assertFalse(report["prepare_measurement_accepted"])
        row = report["scenarios"]["1"]
        self.assertEqual(row["stop_reason"], "reserve_below_minimum")
        self.assertEqual(row["guard_violations"], ["local_decode"])
        self.assertIn("receipt_missing", row["rejection_reasons"])

    def test_failed_stop_keeps_samples_without_verification(self):
        self.server.stop.side_effect = TimeoutError("private-value")
        report = self.report()
        self.assertIn("server_stop_timeout", report["rejection_reasons"])
        self.assertEqual(report["scenarios"]["100"]["samples"], 4)
        self.assertFalse(report["scenarios"]["100"]["scenario_accepted"])
        self.server.verify.assert_not_called()

    def test_second_exception_recovers_only_unverified_first_metrics(self):
        def fail_second(raw):
            if raw["inputs"]["count"] == 100:
                raise TimeoutError("private-value")

        self.change_raw = fail_second
        report = self.report()
        self.assertFalse(report["prepare_measurement_accepted"])
        self.assertIn("measurement_timeout", report["rejection_reasons"])
        self.assertEqual(set(report["scenarios"]), {"1"})
        first = report["scenarios"]["1"]
        self.assertTrue(first["partial"])
        self.assertEqual(first["samples"], 4)
        self.assertEqual(first["peak_rss_bytes"], 1234567)
        self.assertFalse(first["measurement_accepted"])
        self.assertFalse(first["scenario_accepted"])
        self.assertFalse(first["prepare_verified"])
        self.assertNotIn("result_sha256", first)
        self.server.verify.assert_not_called()

    def test_stale_first_report_is_not_recovered(self):
        root = self.root / "measurement"
        root.mkdir()
        (root / "count_1.report.json").write_text("private-value", encoding="utf-8")
        report = self.report()
        self.assertIn("measurement_failed", report["rejection_reasons"])
        self.assertEqual(report["scenarios"], {})
        self.assertFalse(self.envelopes)

    def test_single_server_observation_is_insufficient(self):
        self.change_raw = lambda raw: raw.update(server_checks=1, server_outside_seen=1)
        report = self.report()
        self.assertFalse(report["prepare_measurement_accepted"])
        for row in report["scenarios"].values():
            self.assertFalse(row["scenario_accepted"])
            self.assertIn("server_exclusion_not_repeated", row["rejection_reasons"])

    def test_duplicate_run_id_invalidates_both_even_with_matching_receipts(self):
        self.run_id = lambda count: "b" * 32
        report = self.report()
        self.assertFalse(report["prepare_measurement_accepted"])
        self.assertIn("duplicate_run_id", report["rejection_reasons"])
        for row in report["scenarios"].values():
            self.assertTrue(row["prepare_verified"])
            self.assertFalse(row["scenario_accepted"])
            self.assertIn("duplicate_run_id", row["rejection_reasons"])

    def test_one_rejected_measurement_invalidates_campaign_only(self):
        def reject_second(raw):
            if raw["inputs"]["count"] == 100:
                raw.update(measurement_accepted=False, rejection_reasons=["no_memory_samples"],
                           samples=0)

        self.change_raw = reject_second
        report = self.report()
        self.assertFalse(report["prepare_measurement_accepted"])
        self.assertTrue(report["scenarios"]["1"]["scenario_accepted"])
        second = report["scenarios"]["100"]
        self.assertFalse(second["scenario_accepted"])
        self.assertTrue(second["prepare_verified"])
        self.assertIn("no_memory_samples", second["rejection_reasons"])

    def test_pillow_guard_requires_explicit_confirmation(self):
        def unconfirmed(raw):
            if raw["inputs"]["count"] == 1:
                raw["guard"].pop("pillow_guard_verified")
            else:
                raw["guard"]["pillow_guard_verified"] = False

        self.change_raw = unconfirmed
        report = self.report()
        self.assertFalse(report["prepare_measurement_accepted"])
        for row in report["scenarios"].values():
            self.assertFalse(row["scenario_accepted"])
            self.assertFalse(row["pillow_guard_verified"])
            self.assertIn("pillow_guard_unverified", row["rejection_reasons"])

    def test_client_claim_alone_is_insufficient(self):
        self.server.verify.side_effect = ValueError("private-value")
        report = self.report()
        self.assertFalse(report["prepare_measurement_accepted"])
        self.assertIn("server_prepare_verification_failed",
                      report["scenarios"]["1"]["rejection_reasons"])


class LivePrepareControlTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("WDV3_RUN_PREPARE_SERVER_MEMORY") == "1",
                         "requires local server dependencies and RAM reserve")
    def test_real_guarded_server_memory(self):
        report = bench.measure(small=True, server_memory=True)
        self.assertTrue(report["prepare_measurement_accepted"], report)
        self.assertEqual(set(report["scenarios"]), {"1", "100"})
        for row in report["scenarios"].values():
            self.assertTrue(row["server_excluded_verified"])
            self.assertTrue(row["prepare_verified"])
            stats = row["server_memory"]
            self.assertTrue(stats["complete"])
            self.assertGreater(stats["periodic_samples"], 0)
            self.assertGreater(stats["peak_rss_bytes"], 0)
            self.assertLessEqual(stats["max_gap_seconds"], stats["gap_limit_seconds"])

    @unittest.skipUnless(os.environ.get("WDV3_RUN_PREPARE_CONTROL") == "1",
                         "requires local server dependencies and RAM reserve")
    def test_real_guarded_control(self):
        report = bench.measure(small=True)
        self.assertTrue(report["prepare_measurement_accepted"], report)
        for row in report["scenarios"].values():
            self.assertGreater(row["samples"], 0)
            self.assertTrue(row["guard_observed_tree_accounted"])
            self.assertTrue(row["prepare_verified"])

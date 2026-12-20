"""Real monotonic measurements; no timing thresholds tied to host speed."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from audit import cohort_replay_matrix as matrix
from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal


class ReplayMatrix(unittest.TestCase):
    def test_replay_clock_aliases(self):
        from audit import cohort_replay_benchmark, cohort_replay_prefix

        for module in (cohort_replay_benchmark, cohort_replay_prefix):
            with self.subTest(module=module.__name__):
                self.assertIs(module.monotonic_ns, time.perf_counter_ns)

    def test_exact_rejects_numeric_verification(self):
        rows = [dict(profile=p, size=n, first_s=.1, wall_s=.5, frames_per_s=n * 2,
                     verification_s=0 if n < 100 else None, model_calls=0)
                for p, n in matrix.ORDER]
        matrix._validated_cells(rows)
        exact = next(row for row in rows if row["size"] == 100)
        for value in (0, .05):
            with self.subTest(value=value), self.assertRaises(ValueError):
                exact["verification_s"] = value
                matrix._validated_cells(rows)

    def test_explicit_synthetic_only(self):
        for args in ([], ["--synthetic"], ["--synthetic-only", "private-path"]):
            output = StringIO()
            with redirect_stderr(output):
                self.assertEqual(matrix.main(args), 2)
            self.assertNotIn("private-path", output.getvalue())

    def test_reserve_in_addition_to_charge(self):
        reserve = 768 * 1024**2
        matrix._admit(123, reserve + 123)
        for available in (reserve + 122, None, float("inf"), True):
            with self.assertRaises(MemoryError):
                matrix._admit(123, available)
        for charge in (-1, False, 0.5):
            with self.assertRaises(ValueError):
                matrix._admit(charge, reserve)

    def test_telemetry_allowlist_and_missing_values(self):
        ram = matrix._ram(dict(samples=0, diagnosis="private-path", pid=42))
        self.assertEqual(ram, dict(samples=0, peak_private_bytes=None,
                                   peak_rss_bytes=None, min_available_bytes=None))
        with self.assertRaises(ValueError):
            matrix._ram(dict(peak_private_bytes="private-path"))

    def test_reject_incomplete_or_unsafe_report(self):
        with self.assertRaises(ValueError):
            matrix._validated_clock(dict(name="perf_counter_ns", monotonic=False,
                                         resolution_s=1e-7))
        rows = [dict(profile=p, size=n, first_s=.1, wall_s=.5, frames_per_s=n * 2,
                     verification_s=0 if n < 100 else None,
                     model_calls=0) for p, n in matrix.ORDER]
        matrix._validated_cells(rows)
        for invalid in (rows[:-1], rows + rows[:1], rows[::-1], rows[:-1] + rows[:1]):
            with self.assertRaises(ValueError):
                matrix._validated_cells(invalid)
        for change in (dict(model_calls=1), dict(model_calls=False), dict(size=True),
                       dict(ref="private"), dict(first_s=1), dict(wall_s=float("nan")),
                       dict(frames_per_s=0.1), dict(verification_s=-1),
                       dict(verification_s=.11), dict(verification_s=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                matrix._validated_cells([dict(rows[0], **change), *rows[1:]])

    def _preflight(self):
        try:
            LowRamMonitor(matrix.LIMITS).preflight()
        except LowRamRefusal as error:
            self.skipTest(error.reason)

    def test_child_failure_stops_publication(self):
        self._preflight()
        output = StringIO()
        failure = dict(status="completed", returncode=1, diagnosis="private-path")
        with patch.object(LowRamMonitor, "run", return_value=failure) as run, \
                redirect_stdout(output):
            self.assertEqual(matrix.main(["--synthetic-only"]), 1)
        run.assert_called_once()
        self.assertEqual(json.loads(output.getvalue()), dict(
            synthetic=True, real_admission_confirmed=False, error="producer_failed"))

    def test_executor_rejects_changed_archive_and_pins(self):
        self._preflight()
        from manager.optimizer_contract import digest

        python = matrix.fixture._phase_python("replay")
        with matrix._without_models(), tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = matrix._prepare(root)
            matrix._phase(python, "producer", root)
            inputs["receipt_sha256"] = digest(matrix._read(root / "receipt.json"))
            pin = digest(inputs)
            path = root / "inputs.json"
            archive = root / "archive.v2"
            original = archive.read_bytes()
            for damage in ("archive", "pins"):
                with self.subTest(damage=damage):
                    if damage == "archive":
                        # Same size, beyond the first target prefix.
                        archive.write_bytes(original[:-2] + b"!\n")
                    else:
                        archive.write_bytes(original)
                        ref, _, image = inputs["bindings"][-1]
                        inputs["bindings"][-1] = (ref, "changed", image)
                        self.assertNotEqual(digest(inputs), pin)
                    path.write_text(json.dumps(inputs), encoding="utf-8")
                    with self.assertRaises(matrix.PhaseFailure):
                        matrix._phase(python, "executor", root, pin)
                    self.assertFalse((root / "matrix.json").exists())

    def test_synthetic_matrix(self):
        self._preflight()
        output = StringIO()
        with redirect_stdout(output):
            status = matrix.main(["--synthetic-only"])
        self.assertEqual(status, 0, output.getvalue())
        report = json.loads(output.getvalue())
        clock = report.pop("executor_clock")
        self.assertEqual(clock["name"], "perf_counter_ns")
        self.assertIs(clock["monotonic"], True)
        self.assertGreater(clock["resolution_s"], 0)
        cells = report.pop("cells")
        archive_bytes = report.pop("archive_bytes")
        ram = report.pop("ram_by_phase")
        self.assertEqual(set(ram), {"producer", "executor"})
        for phase in ram.values():
            self.assertEqual(set(phase), {"samples", "peak_private_bytes",
                                          "peak_rss_bytes", "min_available_bytes"})
            if phase["samples"]:
                self.assertGreater(phase["peak_rss_bytes"], 0)
                self.assertGreaterEqual(phase["min_available_bytes"], 768 * 1024**2)
        self.assertIs(type(archive_bytes), int)
        self.assertGreater(archive_bytes, 0)
        self.assertEqual(report, dict(synthetic=True, real_admission_confirmed=False,
                                      archive_frames=100, source_profile="E",
                                      synthetic_pins=True, order="A_then_C_ascending_sizes",
                                      interpreter_and_file_cache_may_be_warm=True,
                                      mode="reuse_only", reserve_mib=768))
        self.assertEqual([(c["profile"], c["size"]) for c in cells],
                         [(p, n) for p in ("A", "C") for n in (1, 5, 10, 50, 100)])
        for cell in cells:
            self.assertEqual(set(cell), {"profile", "size", "first_s", "wall_s",
                                         "frames_per_s", "model_calls", "verification_s"})
            if cell["size"] == 100:
                self.assertIsNone(cell["verification_s"])
            else:
                self.assertTrue(0 <= cell["verification_s"] <= cell["first_s"])
            self.assertGreater(cell["first_s"], 0)
            self.assertLessEqual(cell["first_s"], cell["wall_s"])
            self.assertAlmostEqual(cell["frames_per_s"] * cell["wall_s"], cell["size"])
            self.assertEqual(cell["model_calls"], 0)


if __name__ == "__main__":
    unittest.main()

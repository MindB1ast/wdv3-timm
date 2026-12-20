"""Small stand tests only: tiny synthetic bundle, measured validation child.

The 1/10/50-crop, 9000+-tag loads run on the Linux stand (see
docs/pod-archive-memory.md); nothing here generates or validates them on a
laptop. Only the lightweight CLI comparison generates in a subprocess.
Measurement always runs in a separate monitored child, excluding producer RAM.
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal
from audit.pod_archive_memory import (
    _make_own_scratch, generate_fixture, main, measure_exit_code,
    measure_fixture)


def _skip_if_reserve_stopped(test, report):
    if report["monitor"]["stop_reason"] == "reserve_below_minimum":
        raise unittest.SkipTest(
            "768 MiB reserve became unavailable during the small measurement")


class PodArchiveMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            LowRamMonitor().preflight()  # the real 768 MiB reserve, once
        except LowRamRefusal as error:
            raise unittest.SkipTest(
                f"768 MiB reserve unavailable on this machine: {error.reason}"
            ) from None
        cls._stubs = patch.dict(sys.modules, {
            "_wdv3_backend.Scripts.region_tagging":
                SimpleNamespace(RegionTagger=None),
            "_wdv3_backend.Scripts.model":
                SimpleNamespace(load_yolo_model=None),
            "torch": None,
        })
        cls._stubs.start()
        cls.addClassCleanup(cls._stubs.stop)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def _bundle(self, name, crops=2):
        bundle = self.root / name
        manifest = generate_fixture(bundle, crops, general=5, character=2,
                                    ratings=1)
        return bundle, manifest

    def test_generate_small_fixture_is_deterministic(self):
        first, manifest = self._bundle("first", crops=1)
        second, again = self._bundle("second", crops=1)
        self.assertEqual(manifest["archive"]["sha256"],
                         again["archive"]["sha256"])
        self.assertEqual(manifest["regions_generated"], 1)
        self.assertEqual(manifest["labels"]["total"], 8)
        self.assertGreater(manifest["decisions_rejected_exact"]["local"], 0)
        self.assertGreater(manifest["decisions_rejected_exact"]["global"], 0)
        self.assertTrue((first / "archive.v2").is_file())
        self.assertTrue((first / "vocabulary.csv").is_file())

    def test_lightweight_cli_matches_existing_fixture(self):
        self._compare_cli(crops=1, general=5, character=2)

    def test_repeated_cycles_match_full_filter_fixture(self):
        self._compare_cli(crops=50, general=17, character=13)

    def _compare_cli(self, crops, general, character):
        def original_filter(ops, raw, options):
            # Check shared raw maps against the pre-reuse formula before
            # using them as input to the original whole-frame path.
            frame, = raw["frames"]
            for offset, record in enumerate([frame["full_image"],
                                             *frame["detectors"]["person"]]):
                for category, prefix, count, high in (
                        ("general", "g", general, 0.9),
                        ("character", "c", character, 0.8)):
                    self.assertEqual(record[category], {
                        f"tag_{prefix}{i:05d}": high if (i + offset) % 10 == 0 else 0.01
                        for i in range(count)})
                self.assertEqual(record["ratings"], {"tag_r00000": 0.5})
            return ops.apply_filters(
                ops.Bundle.pack("evidence", deepcopy(raw)),
                options).data()["frames"][0]

        reference = self.root / "reference"
        with patch("audit.pod_archive_memory._filter_fixture", original_filter):
            generate_fixture(reference, crops, general, character, ratings=1)
        actual = self.root / "lightweight"
        subprocess.run(
            [sys.executable, "-B", "-m", "audit.pod_archive_fixture",
             "--out", str(actual), "--crops", str(crops), "--general", str(general),
             "--character", str(character), "--ratings", "1"],
            cwd=Path(__file__).resolve().parents[1], check=True, timeout=60,
            stdout=subprocess.DEVNULL)
        for name in ("archive.v2", "vocabulary.csv", "spec.json", "manifest.json"):
            with self.subTest(file=name):
                self.assertEqual((reference / name).read_bytes(),
                                 (actual / name).read_bytes())

    def test_measure_counts_regions_from_checked_data(self):
        bundle, manifest = self._bundle("crops-999-fixture", crops=2)
        # Directory name claims 999 crops; the data holds 2 regions. A
        # foreign scratch/sentinel must survive the measurement untouched.
        foreign = bundle / "scratch"
        foreign.mkdir(parents=True)
        sentinel = foreign / "sentinel.txt"
        sentinel.write_text("keep-me\n", encoding="utf-8")
        # Relative fixture path from a different cwd: measure resolves it
        # to an absolute path before launching the child.
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(["measure", "--fixture", bundle.name,
                       "--expect-crops", "999", "--poll-seconds", "0.05",
                       "--timeout", "120"])
        report = json.loads(out.getvalue())
        _skip_if_reserve_stopped(self, report)
        self.assertEqual(rc, 1)  # --expect-crops mismatch fails the CLI
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep-me\n")
        self.assertEqual(report["monitor"]["tree_limit_bytes"],
                         4608 * 1024 * 1024)
        self.assertEqual(report["monitor"]["reserve_bytes"], 768 * 1024 * 1024)
        self.assertEqual(report["monitor"]["returncode"], 0,
                         report["child_log_tail"])
        child = report["validated_exact"]
        self.assertIsNotNone(child, report["child_log_tail"])
        self.assertEqual(child["regions_exact"], 2)
        self.assertEqual(child["rows_checked"], 1)
        self.assertEqual(child["labels_total_exact"], 8)
        self.assertEqual([item["end"] for item in child["ranges"]], [1])
        self.assertFalse(report["regions_match_expect"])
        # Exact facts recomputed from the bundle bytes.
        self.assertEqual(report["fixture"]["archive_exact"]["sha256"],
                         manifest["archive"]["sha256"])
        self.assertEqual(report["fixture"]["labels_exact"],
                         {"general": 5, "character": 2, "ratings": 1,
                          "total": 8})
        # Sampled readings: present and typed, never claimed exact.
        sampled = report["sampled"]
        self.assertIsInstance(sampled["peak_rss_bytes"], int)
        self.assertGreater(sampled["peak_rss_bytes"], 0)
        self.assertIsInstance(sampled["min_available_bytes"], int)
        self.assertGreaterEqual(sampled["disk_samples"], 0)
        self.assertGreaterEqual(sampled["peak_tmp_disk_bytes"], 0)
        self.assertEqual(sampled["kind"],
                         "sampled maxima/minima over poll intervals, not exact instants")

class PodArchiveMemoryErrors(unittest.TestCase):
    """Error paths only: no generation, no validation child, no load."""

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_generate_rejects_impossible_geometry(self):
        with self.assertRaises(ValueError):
            generate_fixture(self.root / "too-many", 111)
        with self.assertRaises(ValueError):
            generate_fixture(self.root / "zero", 0)

    def test_own_scratch_preserves_foreign_sentinel(self):
        bundle = self.root / "bundle"
        foreign = bundle / "scratch"
        foreign.mkdir(parents=True)
        sentinel = foreign / "sentinel.txt"
        sentinel.write_text("keep-me\n", encoding="utf-8")
        first = _make_own_scratch(bundle)
        second = _make_own_scratch(bundle)
        self.addCleanup(shutil.rmtree, first, ignore_errors=True)
        self.addCleanup(shutil.rmtree, second, ignore_errors=True)
        self.assertNotEqual(first, foreign)
        self.assertNotEqual(first, second)
        self.assertEqual(first.parent, bundle.resolve())
        self.assertTrue(first.name.startswith(".validate-scratch-"))
        self.assertTrue(first.is_dir() and second.is_dir())
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep-me\n")

    def test_measure_refuses_incomplete_bundle(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(ValueError):
            measure_fixture(empty)

    def test_measure_exit_code(self):
        def report(returncode, match):
            return {"monitor": {"returncode": returncode},
                    "regions_match_expect": match}

        self.assertEqual(measure_exit_code(report(0, True)), 0)
        self.assertEqual(measure_exit_code(report(0, None)), 0)
        self.assertEqual(measure_exit_code(report(0, False)), 1)
        self.assertEqual(measure_exit_code(report(3, True)), 1)
        # Refused before launch: returncode is None, never a false success.
        self.assertEqual(measure_exit_code(report(None, None)), 1)


    def test_sampler_start_failure_stops_and_reaps_child(self):
        bundle = self.root / "bundle"
        bundle.mkdir()
        (bundle / "archive.v2").write_bytes(b"fake")
        (bundle / "vocabulary.csv").write_text(
            "name,category\ntag_g00000,0\n", encoding="utf-8")
        (bundle / "spec.json").write_text("{}", encoding="utf-8")
        foreign_log = bundle / "measure.log"
        foreign_log.write_text("keep\n", encoding="utf-8")

        class FakeHandle:
            def __init__(self):
                self.stopped = None
                self.wait_calls = []

            def stop(self, reason="cancelled", diagnosis=""):
                self.stopped = (reason, diagnosis)

            def wait(self, timeout=None):
                self.wait_calls.append(timeout)
                return -9

        class FakeMonitor:
            def __init__(self):
                self.handle = FakeHandle()

            def start(self, argv, **kwargs):
                return self.handle

            def report(self):
                stopped = self.handle.stopped
                return {
                    "status": "stopped" if stopped else "running",
                    "stop_reason": stopped[0] if stopped else None,
                    "diagnosis": stopped[1] if stopped else "",
                    "limits": {"tree_limit_bytes": 4608 * 1024 * 1024,
                               "reserve_bytes": 768 * 1024 * 1024},
                    "overall": {"peak_rss_bytes": None,
                                "peak_private_bytes": None,
                                "min_available_bytes": None,
                                "samples": 0, "elapsed_seconds": 0.0},
                }

        fake_monitor = FakeMonitor()
        real_start = threading.Thread.start

        def selective_start(self, *args, **kwargs):
            if self.name == "disk-sampler":
                raise RuntimeError("no sampler thread")
            return real_start(self, *args, **kwargs)

        spec = SimpleNamespace(
            plan=SimpleNamespace(vocabulary_sha256="0" * 64))
        with patch("audit.pod_archive_memory.LowRamMonitor",
                   return_value=fake_monitor), patch(
                "audit.pod_archive_memory._load_spec",
                return_value=spec), patch(
                "audit.pod_archive_memory.dictionary",
                return_value={"general": {"tag_g00000"}, "character": set(),
                              "ratings": set()}), patch.object(
                threading.Thread, "start", selective_start):
            report = measure_fixture(bundle, poll_seconds=0.05, timeout=10)

        self.assertEqual(report["monitor"]["returncode"], -9)
        self.assertEqual(report["monitor"]["stop_reason"], "sampler_failed")
        self.assertIsNone(report["validated_exact"])
        self.assertEqual(measure_exit_code(report), 1)
        self.assertIsNotNone(fake_monitor.handle.stopped)
        self.assertTrue(fake_monitor.handle.wait_calls)  # child was reaped
        self.assertEqual(foreign_log.read_text(encoding="utf-8"), "keep\n")
        self.assertEqual(list(bundle.glob(".measure-*.log")), [])
        self.assertEqual(list(bundle.glob(".validate-scratch-*")), [])


if __name__ == "__main__":
    unittest.main()

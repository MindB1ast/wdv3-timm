"""Synthetic-only tests for task 4.1. No model or remote service is needed."""
import importlib.util
import os
import secrets
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from audit import pod_campaign_fixture as fixture
from audit.pod_client_memory import campaign_scenarios, summarize_inputs, verify_input_files
from wdv3_server import manifest, runtime
from wdv3_server.prepare import _baseline_cost


class CampaignFixtureTests(unittest.TestCase):
    def test_explicit_stop_timeout_is_not_retried_or_masked_by_cleanup(self):
        parent, child = MagicMock(), MagicMock()
        parent.poll.side_effect = [True, False]  # ready, then snapshot timeout
        parent.recv.return_value = {"pid": 123, "endpoints": {}}
        with patch.object(fixture.multiprocessing, "get_context") as context:
            context.return_value.Pipe.return_value = parent, child
            process = context.return_value.Process.return_value
            process.pid = 123
            process.is_alive.return_value = True  # even after bounded join
            with self.assertRaisesRegex(TimeoutError, "^prepare snapshot$") as caught:
                with fixture.campaign_fixture(small=True) as server:
                    server.stop()
            parent.send.assert_called_once_with("stop")
            process.kill.assert_called_once_with()
            process.join.assert_called_once_with(timeout=5)
            process.close.assert_not_called()
            self.assertIn("prepare process cleanup", caught.exception.__notes__[0])
            with self.assertRaises(RuntimeError):
                server.verify(1, secrets.token_hex(16))

    def test_reproducible_manifest_and_ranges(self):
        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            entries = tuple(fixture._inputs(Path(first)))
            repeat = tuple(fixture._inputs(Path(second)))
            verify_input_files(entries)
            verify_input_files(repeat)
            originals = fixture._originals(entries)
            self.assertEqual(originals, fixture._originals(repeat))
            self.assertEqual(len({entry.image_sha256 for entry in originals}), 100)
            self.assertTrue(all(entry.cdn_md5 is None for entry in originals))
            self.assertEqual(manifest.schedule(originals), (16, 32, 48, 64, 80, 96, 100))
            scenarios = campaign_scenarios(entries)
            self.assertEqual(scenarios["1"], (entries[0],))
            self.assertEqual(scenarios["100"], entries)
            self.assertEqual(entries[0].pixels, 50_000_000)
            self.assertLess(entries[0].size, 256 * 1024)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow required")
    def test_real_jpeg_scan_with_reduced_decoder_memory(self):
        from PIL import Image

        with TemporaryDirectory() as temp:
            entry = next(fixture._inputs(Path(temp)))
            with Image.open(entry.path) as image:
                self.assertEqual((image.format, image.size), ("JPEG", (10000, 5000)))
                image.draft("L", (1250, 625))
                self.assertEqual(image.size, (1250, 625))
                image.load()
                self.assertEqual(image.getextrema(), (128, 128))

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                             ("fastapi", "uvicorn", "psutil", "PIL")), "prepare dependencies required")
    def test_small_control_both_counts_do_not_qualify_for_50mp(self):
        with fixture.campaign_fixture(small=True) as server:
            self.assertTrue(server.small)
            self.assertFalse(server.require_50mp)
            self.assertFalse(summarize_inputs(server.entries)["has_50mp_jpeg"])
            with self.assertRaises(ValueError):
                campaign_scenarios(server.entries)
            scenarios = campaign_scenarios(server.entries, require_50mp=server.require_50mp)
            self.assertEqual(set(scenarios), {"1", "100"})
            try:
                runtime.available().admit(_baseline_cost(fixture._originals(scenarios["1"])[0]))
            except MemoryError:
                self.skipTest("1 MP server admission plus 768 MiB reserve unavailable")
            runs = {name: secrets.token_hex(16) for name in scenarios}
            with patch.dict(os.environ, server.env):
                results = {name: fixture.prepare_inputs(entries, runs[name])
                           for name, entries in scenarios.items()}
            server.stop()
            for name, envelope in results.items():
                with self.subTest(count=name):
                    self.assertEqual(server.verify(name, runs[name]), envelope)
                    frames = envelope["result"]["frames"]
                    self.assertEqual(len(frames), int(name))
                    jpeg = frames[0]
                    self.assertEqual((jpeg["format"], jpeg["width"], jpeg["height"]),
                                     ("JPEG", 1000, 1000))
            with self.assertRaises(ValueError):
                server.verify("100", runs["1"])

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                             ("fastapi", "uvicorn", "psutil", "PIL")), "prepare dependencies required")
    def test_loopback_prepare_and_independent_journal(self):
        with fixture.campaign_fixture() as server:
            self.assertFalse(server.small)
            self.assertTrue(server.require_50mp)
            self.assertNotEqual(server.pid, os.getpid())
            root = server.root
            scenarios = campaign_scenarios(server.entries)
            try:
                runtime.available().admit(_baseline_cost(fixture._originals(scenarios["1"])[0]))
            except MemoryError:
                self.skipTest("50 MP server admission plus 768 MiB reserve unavailable")
            run = secrets.token_hex(16)
            with patch.dict(os.environ, server.env):
                envelope = fixture.prepare_inputs(scenarios["100"], run)
            self.assertEqual(len(envelope["result"]["frames"]), 100)
            with self.assertRaises(RuntimeError):
                server.verify(100, run)
            server.stop()
            self.assertEqual(server.verify(100, run), envelope)
            with self.assertRaises(ValueError):
                server.verify(1, run)  # no job for this scenario
            with self.assertRaises(ValueError):
                server.verify(100, secrets.token_hex(16))
            with closing(sqlite3.connect(server.journals["100"])) as db, db:
                db.execute("UPDATE jobs SET result=?", (b"{}",))
            with self.assertRaises(ValueError):
                server.verify(100, run)
        self.assertFalse(root.exists())

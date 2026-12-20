"""Tasks 3.1-3.5: digest memoisation within one series call (reuse_only).

Checks: file replacement (atomic replace and in-place overwrite, same size and
restored mtime) is re-verified; replacement after the preflight and between
frames of one series is refused with explicit diagnostics and no false reuse;
profile-only changes do not re-hash; missing files keep the previous
diagnostics; the cache closes on every series outcome and holds no decoded
frames; digests never survive a series call.

Replacement helpers capture the original stat and assert exact size and
mtime equality afterwards, so only the file identity or the change marker can
detect the swap; clock-resolution masking is excluded.
"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

import Scripts.inference_plan as inference_plan
import Scripts.optimizer_executor as optimizer_executor
from Scripts.inference_plan import file_digest
from Scripts.artifact_store import ArtifactStore
from Scripts.optimizer_executor import CandidateExecutor

WEIGHTS = b"fixture weights"       # 15 bytes
REPLACED = b"replaced weight"      # 15 bytes, atomic replace content
OVERWROTE = b"overwrote weigh"     # 15 bytes, in-place overwrite content
CHANGED = b"changed weight!"       # 15 bytes, mid-series replacement content


def swap_same_size(path, content, scratch):
    """Atomically replace the file with same-size content and the same mtime."""
    before = os.stat(path)
    assert len(content) == before.st_size
    temp = Path(scratch) / "replacement.tmp"
    temp.write_bytes(content)
    os.replace(temp, path)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = os.stat(path)
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns


def overwrite_same_size(path, content):
    """Overwrite in place with same-size content and the same mtime."""
    before = os.stat(path)
    assert len(content) == before.st_size
    path.write_bytes(content)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = os.stat(path)
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns


def restore_stat(path, before):
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = os.stat(path)
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns


class HashCounter:
    def __init__(self):
        self.calls = {}

    def __call__(self, path):
        key = str(Path(path))
        self.calls[key] = self.calls.get(key, 0) + 1
        return file_digest(path)

    def for_name(self, name):
        return sum(v for k, v in self.calls.items() if k.endswith(name))


class SeriesDigestCacheTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        dataset = root / "search"
        dataset.mkdir()
        self.path = dataset / "search.png"
        with Image.new("RGB", (10, 10), "white") as image:
            image.paste("black", (0, 0, 4, 4))
            image.save(self.path)
        self.frames = [{"id": self.path.name, "image_sha256": file_digest(self.path)}]
        self.store = ArtifactStore(dataset, root / "artifacts")
        self.wd = root / "wd"
        self.wd.mkdir()
        self.weights = self.wd / "model.safetensors"
        self.weights.write_bytes(WEIGHTS)
        (self.wd / "selected_tags.csv").write_text("name,category\nbow,0\nribbon,0\nsafe,9\n")
        (self.wd / "config.json").write_text(json.dumps({
            "num_classes": 3,
            "pretrained_cfg": {"input_size": [3, 32, 32], "mean": [0.5] * 3,
                               "std": [0.5] * 3, "interpolation": "bilinear"},
        }))
        self.scores = Mock(side_effect=lambda images: [
            {"general": {"bow": 0.5, "ribbon": 0.2 if im.width == 10 else 0.8},
             "character": {}, "ratings": {"safe": 0.9}} for im in images])
        self.executor = CandidateExecutor(
            self.store, wd_models={"vit": self.wd}, hooks={"wd": self.scores})
        self.counter = HashCounter()
        for module in (inference_plan, optimizer_executor):
            patcher = patch.object(module, "file_digest", self.counter)
            patcher.start()
            self.addCleanup(patcher.stop)

    def profile(self, threshold=0.4, weights_sha=None):
        return {
            "schema_version": 1, "name": "base", "tagger": {
                "model": "vit", "weights_sha256": weights_sha,
            },
            "full": {"gen_threshold": threshold, "char_threshold": 0.7},
            "detectors": [],
        }

    def variants(self):
        return {"t010": self.profile(0.1), "t040": self.profile(0.4)}

    def warm(self, frames=None):
        filled = self.executor.run(self.profile(0.4), frames or self.frames)
        self.assertTrue(filled["complete"], filled["issues"])
        self.counter.calls.clear()

    def test_atomic_replace_same_size_restored_mtime_rehashes(self):
        """Task 3.1 (cache level): identity change refuses the cached digest."""
        from Scripts.inference_plan import FileDigestCache
        cache = FileDigestCache()
        self.addCleanup(cache.close)
        first = cache.digest(self.weights)
        swap_same_size(self.weights, REPLACED, self.wd)
        self.assertEqual(cache.digest(self.weights), file_digest(self.weights))
        self.assertNotEqual(cache.digest(self.weights), first)

    def test_overwrite_same_size_restored_mtime_rehashes(self):
        """Task 3.1 (cache level): the change marker refuses the cached digest."""
        from Scripts.inference_plan import FileDigestCache
        cache = FileDigestCache()
        self.addCleanup(cache.close)
        first = cache.digest(self.weights)
        overwrite_same_size(self.weights, OVERWROTE)
        self.assertEqual(cache.digest(self.weights), file_digest(self.weights))
        self.assertNotEqual(cache.digest(self.weights), first)

    def test_replacement_after_preflight_reports_expected_sha(self):
        """Task 3.1 (series): a swap between the preflight and the anchor is
        refused with the explicit expected/current raw SHA, never with
        silently accepted other weights; the cold path reports the same."""
        self.warm()
        variants = self.variants()
        sha = file_digest(self.weights)
        for profile in variants.values():
            profile["tagger"]["weights_sha256"] = sha

        class ReplaceAfterPreflight(optimizer_executor.FileDigestCache):
            def __init__(self, target, produce):
                super().__init__()
                self._target, self._produce, self._seen = target, produce, 0

            def digest(self, path):
                if Path(path) == self._target:
                    self._seen += 1
                    if self._seen == 2:  # after t010 preflight, before its anchor
                        self._produce()
                return super().digest(path)

        def replace():
            swap_same_size(self.weights, CHANGED, self.wd)

        with patch.object(optimizer_executor, "FileDigestCache",
                          lambda: ReplaceAfterPreflight(self.weights, replace)):
            with self.assertRaises(ValueError) as ctx:
                self.executor.run_series(variants, self.frames, mode="reuse_only")
        message = str(ctx.exception)
        self.assertIn("WD weights_sha256 changed within the series call", message)
        self.assertIn(sha, message)
        self.assertIn(file_digest(self.weights), message)

        # Cold reference: the same replacement before the call is caught by
        # the preflight with the same raw-SHA expectation.
        self.warm()
        swap_same_size(self.weights, REPLACED, self.wd)
        single = self.executor.run(variants["t040"], self.frames, mode="reuse_only")
        self.assertFalse(single["complete"])
        self.assertTrue(any("weights_sha256 does not match the profile" in (row.get("detail") or "")
                            for row in single["issues"] if row.get("stage") == "wd_full"))
        self.counter.calls.clear()

    def test_valid_pins_full_reuse_only(self):
        """Positive: a real-shaped profile with valid raw pins is not rejected;
        the series completes full reuse_only with zero inference and each
        resource file hashed once."""
        self.warm()
        variants = {"a": self.profile(0.1), "b": self.profile(0.4)}
        for profile in variants.values():
            profile["tagger"]["weights_sha256"] = file_digest(self.weights)
            profile["tagger"]["labels_sha256"] = file_digest(self.wd / "selected_tags.csv")
        result = self.executor.run_series(variants, self.frames, mode="reuse_only")
        self.assertTrue(result["complete"], result["issues"])
        self.assertEqual(result["costs"]["model_calls"]["wd_inference"], 0)
        self.assertEqual(self.counter.for_name("model.safetensors"), 1)
        self.assertEqual(self.counter.for_name("selected_tags.csv"), 1)
        self.counter.calls.clear()

    def test_touch_between_frames_keeps_reuse(self):
        """Positive: an mtime-only change after verification (content
        unchanged) is re-hashed once and the series still completes reuse_only
        with the same identity, without false refusal or stale acceptance."""
        from Scripts.workflow_api import runtime_module
        runtime = runtime_module()
        second = self.path.with_name("second.png")
        with Image.new("RGB", (10, 10), "black") as image:
            image.save(second)
        frames = self.frames + [{"id": second.name, "image_sha256": file_digest(second)}]
        self.warm(frames)
        original_verify = runtime.PersistentCalculator.verify_identity
        calls = {"n": 0}

        def touching_verify(calculator):
            calls["n"] += 1
            result = original_verify(calculator)
            if calls["n"] == 4:
                os.utime(self.weights)
            return result

        with patch.object(runtime.PersistentCalculator, "verify_identity", touching_verify):
            result = self.executor.run_series(self.variants(), frames, mode="reuse_only")
        self.assertTrue(result["complete"], result["issues"])
        self.assertEqual(result["costs"]["model_calls"]["wd_inference"], 0)
        self.assertGreaterEqual(self.counter.for_name("model.safetensors"), 2)
        self.counter.calls.clear()

    def test_replacement_between_frames_is_refused(self):
        """Task 3.1 (series): a mid-series swap between two frames is caught on
        the next frame boundary; no frame is assembled with stale identity."""
        from Scripts.workflow_api import runtime_module
        runtime = runtime_module()
        second = self.path.with_name("second.png")
        with Image.new("RGB", (10, 10), "black") as image:
            image.save(second)
        frames = self.frames + [{"id": second.name, "image_sha256": file_digest(second)}]
        self.warm(frames)
        original_verify = runtime.PersistentCalculator.verify_identity
        calls = {"n": 0}

        def counting_verify(calculator):
            calls["n"] += 1
            result = original_verify(calculator)
            if calls["n"] == 4:  # scan calculators (2) + first frame (2 variants)
                swap_same_size(self.weights, CHANGED, self.wd)
            return result

        with patch.object(runtime.PersistentCalculator, "verify_identity", counting_verify):
            with self.assertRaises(ValueError) as ctx:
                self.executor.run_series(self.variants(), frames, mode="reuse_only")
        message = str(ctx.exception)
        self.assertIn("no longer match the identity verified", message)
        self.assertIn("changed files", message)
        # Frame 1 finished both variants legitimately (the file changed after
        # its boundary); frame 2 was refused before being planned against the
        # stale identity and before any reused evidence for it was assembled.
        self.assertEqual(calls["n"], 5)
        self.counter.calls.clear()

    def test_threshold_only_change_does_not_rehash_or_infer(self):
        """Task 3.2: profile/compute changes do not re-read unchanged files."""
        self.warm()
        before = self.counter.for_name("model.safetensors")
        self.assertEqual(before, 0)
        result = self.executor.run_series(self.variants(), self.frames, mode="reuse_only")
        self.assertTrue(result["complete"], result["issues"])
        self.assertEqual(self.counter.for_name("model.safetensors"), 1)
        self.assertEqual(result["costs"]["model_calls"]["wd_inference"], 0)
        self.assertEqual(result["costs"]["model_calls"]["wd_load"], 0)

    def test_missing_file_keeps_previous_diagnostics(self):
        """Task 3.3: deleted file before first access keeps the access issue."""
        self.warm()
        before = os.stat(self.weights)
        backup = self.weights.read_bytes()
        self.weights.unlink()
        try:
            series = self.executor.run_series(self.variants(), self.frames, mode="reuse_only")
        finally:
            self.weights.write_bytes(backup)
            restore_stat(self.weights, before)
        self.assertFalse(series["complete"])
        for name in ("t010", "t040"):
            self.assertTrue(series["results"][name]["issues"])
            self.assertFalse(series["results"][name]["complete"])
        from Scripts.inference_plan import FileDigestCache
        cache = FileDigestCache()
        self.addCleanup(cache.close)
        with self.assertRaises(OSError):
            cache.digest(self.wd / "ghost.safetensors")
        self.counter.calls.clear()

    def test_cache_closes_on_success_failure_and_interrupt(self):
        """Task 3.4: close() runs for every series outcome."""
        closed = []

        class TrackingCache(optimizer_executor.FileDigestCache):
            def close(self):
                closed.append(True)
                super().close()

        self.warm()
        with patch.object(optimizer_executor, "FileDigestCache", TrackingCache):
            filled = self.executor.run_series(self.variants(), self.frames, mode="reuse_only")
            self.assertTrue(filled["complete"], filled["issues"])
            self.assertEqual(len(closed), 1)
            before = os.stat(self.weights)
            backup = self.weights.read_bytes()
            self.weights.unlink()
            try:
                missing = self.executor.run_series(self.variants(), self.frames,
                                                   mode="reuse_only")
            finally:
                self.weights.write_bytes(backup)
                restore_stat(self.weights, before)
            self.assertFalse(missing["complete"])
            self.assertEqual(len(closed), 2)
            with patch.object(self.executor, "_image",
                              Mock(side_effect=KeyboardInterrupt)):
                with self.assertRaises(KeyboardInterrupt):
                    self.executor.run_series(self.variants(), self.frames,
                                             mode="reuse_only")
            self.assertEqual(len(closed), 3)
        self.counter.calls.clear()

    def test_cache_entries_hold_only_digests_and_file_metadata(self):
        """Task 3.4: no decoded frames or file bytes in the cache."""
        from Scripts.inference_plan import FileDigestCache
        cache = FileDigestCache()
        self.addCleanup(cache.close)
        cache.digest(self.weights)
        cache.digest(self.wd / "selected_tags.csv")
        for record in cache._entries.values():
            self.assertEqual(sorted(record), ["digest", "snapshot"])
            self.assertEqual(sorted(record["snapshot"]),
                             ["identity", "marker", "mtime", "size", "usable"])
            for value in record["snapshot"].values():
                if isinstance(value, tuple):
                    for inner in value:
                        self.assertIsInstance(inner, (int, str))
                elif isinstance(value, dict):
                    for inner in value.values():
                        self.assertIsInstance(inner, (int, str, type(None)))

    def test_digests_do_not_survive_the_series_call(self):
        """Task 3.5: a new series call hashes again; no cross-request cache."""
        self.warm()
        first = self.executor.run_series(self.variants(), self.frames, mode="reuse_only")
        self.assertTrue(first["complete"], first["issues"])
        self.assertEqual(self.counter.for_name("model.safetensors"), 1)
        self.counter.calls.clear()
        second = self.executor.run_series(self.variants(), self.frames, mode="reuse_only")
        self.assertTrue(second["complete"], second["issues"])
        self.assertEqual(self.counter.for_name("model.safetensors"), 1)
        self.counter.calls.clear()

    def yolo_fixture(self):
        folder = self.wd.parent / "yolo"
        folder.mkdir(exist_ok=True)
        path = folder / "body.pt"
        path.write_bytes(b"fixture detector")  # 16 bytes
        detect = Mock(return_value={"regions": [{"bbox": [0, 0, 4, 4], "class_id": 0}]})
        executor = CandidateExecutor(
            self.store, wd_models={"vit": self.wd},
            yolo_models={path.name: path},
            hooks={"wd": self.scores, "yolo": detect})
        return path, detect, executor

    def yolo_profile(self, threshold=0.4, *, enabled=True, pin=None, rules=None):
        detector = {"name": "body", "kind": "yolo", "model_path": "body.pt",
                    "confidence": 0.3, "classes": [0], "enabled": enabled}
        if pin is not None:
            detector["model_sha256"] = pin
        if rules is not None:
            detector["rules"] = rules
        profile = self.profile(threshold)
        profile["detectors"] = [detector]
        return profile

    def test_change_during_hashing_is_refused_and_not_cached(self):
        """Tasks 3.1 (read race): a file changed while file_digest reads it
        raises StoreError and leaves no dubious digest in the cache."""
        from Scripts.inference_plan import FileDigestCache
        from Scripts.artifact_store import StoreError
        original = file_digest  # real function bound in this test module
        changes = (
            ("atomic same-size", lambda: swap_same_size(self.weights, REPLACED, self.wd)),
            ("in-place same-size", lambda: overwrite_same_size(self.weights, OVERWROTE)),
        )
        for label, change in changes:
            with self.subTest(change=label):
                cache = FileDigestCache()
                self.addCleanup(cache.close)

                def swapping(path, _change=change):
                    _change()  # the file changes while it is being hashed
                    return original(path)

                with patch.object(inference_plan, "file_digest", swapping):
                    with self.assertRaises(StoreError) as ctx:
                        cache.digest(self.weights)
                self.assertIn("changed while hashing", str(ctx.exception))
                self.assertEqual(cache._entries, {})
                settled = cache.digest(self.weights)
                self.assertEqual(settled, original(self.weights))
                self.assertEqual(cache.digest(self.weights), settled)
                self.weights.write_bytes(WEIGHTS)

    def test_yolo_replacement_between_variants_matches_cold_diagnostics(self):
        """Task 3.1: a YOLO swap after the first variant's anchor, before the
        next preflight, fails the raw model_sha256 pin with exactly the cold
        (no-cache) single-run diagnostic; the first variant still completes."""
        path, detect, executor = self.yolo_fixture()
        pin = file_digest(path)
        enabled = self.yolo_profile(enabled=True, pin=pin)
        plain = self.yolo_profile(enabled=False, pin=pin)
        warmed = executor.run(enabled, self.frames)
        self.assertTrue(warmed["complete"], warmed["issues"])
        self.scores.reset_mock()
        detect.reset_mock()
        self.counter.calls.clear()
        runtime = optimizer_executor._runtime
        original_anchor = runtime.identity_anchor
        calls = {"n": 0}

        def swapping_anchor(inference, digest_cache=None):
            anchor = original_anchor(inference, digest_cache=digest_cache)
            calls["n"] += 1
            if calls["n"] == 1:  # first variant anchored; second preflight pending
                swap_same_size(path, b"replaced detecto", path.parent)  # same 16 bytes
            return anchor

        with patch.object(runtime, "identity_anchor", swapping_anchor):
            series = executor.run_series({"plain": plain, "yolo": enabled},
                                         self.frames, mode="reuse_only")
        self.assertFalse(series["complete"])
        self.assertTrue(series["results"]["plain"]["complete"],
                        series["results"]["plain"]["issues"])
        self.assertEqual(self.scores.call_count, 0)
        self.assertEqual(detect.call_count, 0)
        cold = executor.run(enabled, self.frames, mode="reuse_only")
        self.assertFalse(cold["complete"])
        self.assertEqual(series["results"]["yolo"]["issues"], cold["issues"])
        self.assertIn("YOLO weights do not match the profile", cold["issues"][0]["detail"])
        self.counter.calls.clear()

    def test_labels_replacement_between_variants_matches_cold_diagnostics(self):
        """Task 3.1: a labels swap after the first anchor, before the next
        preflight, fails the raw labels_sha256 pin with the cold diagnostic."""
        from Scripts.inference_plan import FileDigestCache
        self.warm()
        labels = self.wd / "selected_tags.csv"
        profiles = {}
        for name in ("first", "second"):
            profile = self.profile(0.4)
            profile["tagger"]["weights_sha256"] = file_digest(self.weights)
            profile["tagger"]["labels_sha256"] = file_digest(labels)
            profiles[name] = profile
        runtime = optimizer_executor._runtime
        original_anchor = runtime.identity_anchor
        calls = {"n": 0}

        def swapping_anchor(inference, digest_cache=None):
            anchor = original_anchor(inference, digest_cache=digest_cache)
            calls["n"] += 1
            if calls["n"] == 1:  # first variant anchored; second preflight pending
                replaced = labels.read_bytes().replace(b"bow", b"bot")  # same size
                swap_same_size(labels, replaced, self.wd)
            return anchor

        cache = FileDigestCache()
        self.addCleanup(cache.close)
        with patch.object(runtime, "identity_anchor", swapping_anchor):
            variants, metadata = self.executor._series_inputs(profiles, digest_cache=cache)
        self.assertEqual(calls["n"], 1)
        self.assertEqual([variant["name"] for variant in variants], ["first"])
        self.assertIsNotNone(metadata["first"]["anchor"])
        self.assertIsNone(metadata["second"]["anchor"])
        cold = self.executor.run(profiles["second"], self.frames, mode="reuse_only")
        self.assertFalse(cold["complete"])
        self.assertEqual(metadata["second"]["issues"], cold["issues"])
        self.assertIn("WD labels_sha256 does not match the profile",
                      cold["issues"][0]["detail"])
        self.counter.calls.clear()

    def test_compute_and_rules_variants_do_not_rehash_or_infer(self):
        """Task 3.2: threshold/rules/compute differences reuse the digests:
        each resource file is hashed once per series call and no inference runs."""
        path, detect, executor = self.yolo_fixture()
        pin = file_digest(path)
        base = self.yolo_profile(0.1, pin=pin)
        rules = self.yolo_profile(0.4, pin=pin, rules={"only_from_source": ["bow"]})
        warmed = executor.run(base, self.frames)
        self.assertTrue(warmed["complete"], warmed["issues"])
        self.scores.reset_mock()
        detect.reset_mock()
        self.counter.calls.clear()
        result = executor.run_series({"base": base, "rules": rules},
                                     self.frames, mode="reuse_only")
        self.assertTrue(result["complete"], result["issues"])
        self.assertEqual(self.scores.call_count, 0)
        self.assertEqual(detect.call_count, 0)
        self.assertEqual(result["costs"]["model_calls"].get("wd_inference", 0), 0)
        self.assertEqual(result["costs"]["model_calls"].get("yolo_inference", 0), 0)
        self.assertEqual(self.counter.for_name("model.safetensors"), 1)
        self.assertEqual(self.counter.for_name("selected_tags.csv"), 1)
        self.assertEqual(self.counter.for_name("body.pt"), 1)
        # Compute/adapter/profile are not part of the file hash: two specs that
        # differ only there share one hashing of the same unchanged file.
        from Scripts.inference_plan import FileDigestCache, model_identity
        cache = FileDigestCache()
        self.addCleanup(cache.close)
        cpu = {"files": {"weights": str(self.weights)}, "compute": {"device": "cpu"},
               "adapter": "wdv3-v1", "profile": {"input_size": [3, 32, 32]}}
        cuda = {"files": {"weights": str(self.weights)}, "compute": {"device": "cuda"},
                "adapter": "other-adapter", "profile": {"input_size": [3, 64, 64]}}
        before = self.counter.for_name("model.safetensors")
        cpu_id = model_identity(cpu, digest_cache=cache)
        cuda_id = model_identity(cuda, digest_cache=cache)
        self.assertEqual(cpu_id["files"], cuda_id["files"])
        self.assertEqual(cpu_id["weights_sha256"], cuda_id["weights_sha256"])
        self.assertNotEqual(cpu_id["compute"], cuda_id["compute"])
        self.assertEqual(self.counter.for_name("model.safetensors"), before + 1)
        self.counter.calls.clear()

    def test_single_paths_stay_without_cache(self):
        """Task 2.3: single compute paths keep the previous no-cache behaviour."""
        self.warm()
        before = self.counter.for_name("model.safetensors")
        self.assertEqual(before, 0)
        result = self.executor.run(self.profile(0.4), self.frames, mode="reuse_only")
        self.assertTrue(result["complete"], result["issues"])
        self.assertEqual(self.counter.for_name("model.safetensors"), 1)
        self.counter.calls.clear()


if __name__ == "__main__":
    unittest.main()

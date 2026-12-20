"""Tasks 2.1-2.2 (optimize-series-evidence-reuse): series reuse_only results
must match the single-candidate path variant by variant.

Checks, per variant separately: filtered fields (merged_tags, geometry,
parity, regions), complete, issues and variant/frame order. A shared
evidence_ref (package saved before filtering) is allowed and is not treated
as mixing; equivalence is judged on the filtered outcome of each variant.
These tests define the expected previous-path results before the
implementation in group 3 and must keep passing after it.
"""
import copy
import gc
import json
import weakref
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from manager.optimizer_contract import OPERATIONS, RANGE_FIELDS
from manager.optimizer_planner import candidate_profile, comparison_profiles
from Scripts.artifact_store import ArtifactStore
from Scripts.inference_plan import file_digest
import Scripts.optimizer_executor as optimizer_executor
from Scripts.optimizer_executor import CandidateExecutor
from Scripts.workflow_api import runtime_module


def variant_mismatches(series_row, single, frame_ids):
    """Return list of differing comparable fields (costs/plan excluded)."""
    bad = []
    if series_row.get("complete") != single.get("complete"):
        bad.append("complete")
    if series_row.get("issues") != single.get("issues"):
        bad.append("issues")
    for fid in frame_ids:
        s_frame = (series_row.get("frames") or {}).get(fid) or {}
        o_frame = (single.get("frames") or {}).get(fid) or {}
        for field in ("complete", "issues", "model", "merged_tags", "geometry",
                      "parity", "regions"):
            if s_frame.get(field) != o_frame.get(field):
                bad.append(f"{fid}.{field}")
        if bool(s_frame.get("evidence_ref")) != bool(o_frame.get("evidence_ref")):
            bad.append(f"{fid}.evidence_ref_presence")
    return bad


class SeriesEvidenceReuseEquivalenceTests(unittest.TestCase):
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
        self.path2 = dataset / "other.png"
        with Image.new("RGB", (12, 12), "white") as image:
            image.paste("black", (0, 0, 5, 5))
            image.save(self.path2)
        self.frames = [{"id": self.path.name, "image_sha256": file_digest(self.path)},
                       {"id": self.path2.name, "image_sha256": file_digest(self.path2)}]
        self.frame_ids = [f["id"] for f in self.frames]
        self.store = ArtifactStore(dataset, root / "artifacts")
        self.wd = root / "wd"
        self.wd.mkdir()
        (self.wd / "model.safetensors").write_bytes(b"fixture weights")
        (self.wd / "selected_tags.csv").write_text("name,category\nbow,0\nribbon,0\nsafe,9\n")
        (self.wd / "config.json").write_text(json.dumps({
            "num_classes": 3,
            "pretrained_cfg": {"input_size": [3, 32, 32], "mean": [0.5] * 3,
                               "std": [0.5] * 3, "interpolation": "bilinear"},
        }))
        self.yolo = root / "body.pt"
        self.yolo.write_bytes(b"fixture detector")
        self.profile = {
            "schema_version": 1, "name": "base", "tagger": {"model": "vit"},
            "full": {"gen_threshold": 0.6, "char_threshold": 0.7},
            "detectors": [{"name": "body", "kind": "yolo", "model_path": self.yolo.name,
                           "confidence": 0.3, "classes": [0]}],
        }
        self.scores = Mock(side_effect=lambda images: [
            {"general": {"bow": 0.5, "ribbon": 0.2 if im.width == 10 else 0.8},
             "character": {}, "ratings": {"safe": 0.9}} for im in images])
        self.detect = Mock(return_value={"regions": [{"bbox": [0, 0, 4, 4], "class_id": 0}]})
        self.worker_args = dict(
            wd_models={"vit": self.wd}, yolo_models={self.yolo.name: self.yolo},
            hooks={"wd": self.scores, "yolo": self.detect})
        self.executor = CandidateExecutor(self.store, **self.worker_args)

    def variant(self, **operation):
        bounds = dict(schema_version=1, operations=list(OPERATIONS), detectors=["body"],
                      fields=["only_from_source"], classes=[0, 1],
                      ranges={name: dict(min=low, max=high if high is not None else 100)
                              for name, (_, low, high) in RANGE_FIELDS.items()})
        return candidate_profile(self.profile, [operation], bounds)

    def full_only(self, threshold=0.4):
        profile = copy.deepcopy(self.profile)
        profile["detectors"] = []
        profile["full"]["gen_threshold"] = threshold
        return profile

    def assert_matches_single(self, series, name, executor=None):
        executor = executor or self.executor
        single = executor.run(series["_profiles"][name], self.frames, mode="reuse_only")
        mismatches = variant_mismatches(series["results"][name], single, self.frame_ids)
        self.assertEqual(mismatches, [], f"{name}: {mismatches}")
        return single

    def run_series(self, profiles, executor=None):
        executor = executor or self.executor
        result = executor.run_series(profiles, self.frames, mode="reuse_only")
        result["_profiles"] = profiles
        return result

    def test_threshold_variants_match_single_paths_and_tamper_detected(self):
        """Task 2.1: per-variant equivalence; tampered reference is caught."""
        warmed = self.executor.run(self.full_only(0.4), self.frames)
        self.assertTrue(warmed["complete"], warmed["issues"])
        self.scores.reset_mock()
        profiles = {"t010": self.full_only(0.1), "t040": self.full_only(0.4),
                    "t055": self.full_only(0.55)}
        series = self.run_series(profiles)
        self.assertTrue(series["complete"], series["issues"])
        self.assertEqual(list(series["results"]), list(profiles))
        for name in profiles:
            self.assertEqual(list(series["results"][name]["frames"]), self.frame_ids)
            self.assert_matches_single(series, name)
        self.assertEqual(self.scores.call_count, 0)
        # Sensitivity: a tampered expected field must be detected.
        tampered = self.executor.run(profiles["t040"], self.frames, mode="reuse_only")
        frame = tampered["frames"][self.frame_ids[0]]
        frame["merged_tags"] = copy.deepcopy(frame["merged_tags"])
        frame["merged_tags"]["general"] = dict(frame["merged_tags"]["general"])
        frame["merged_tags"]["general"]["tampered"] = 1
        self.assertTrue(variant_mismatches(series["results"]["t040"], tampered,
                                           self.frame_ids))

    def test_reverse_variant_order_matches_single_paths(self):
        """Task 2.2: reverse order gives the same per-variant outcomes."""
        warmed = self.executor.run(self.full_only(0.4), self.frames)
        self.assertTrue(warmed["complete"], warmed["issues"])
        forward = {"t010": self.full_only(0.1), "t040": self.full_only(0.4)}
        reversed_profiles = {"t040": self.full_only(0.4), "t010": self.full_only(0.1)}
        series_f = self.run_series(forward)
        series_r = self.run_series(reversed_profiles)
        self.assertEqual(list(series_r["results"]), ["t040", "t010"])
        for name in forward:
            for series in (series_f, series_r):
                self.assert_matches_single(series, name)
            self.assertEqual(
                variant_mismatches(series_r["results"][name],
                                   {"complete": series_f["results"][name]["complete"],
                                    "issues": series_f["results"][name]["issues"],
                                    "frames": series_f["results"][name]["frames"]},
                                   self.frame_ids), [])

    def test_only_from_source_variants_match_single_paths(self):
        """Task 2.2: only_from_source is a filter rule over shared inputs."""
        warmed = self.executor.run(self.profile, self.frames)
        self.assertTrue(warmed["complete"], warmed["issues"])
        rules = self.variant(op="set_rule_tags", detector="body",
                             field="only_from_source", value=["bow"])
        self.scores.reset_mock()
        self.detect.reset_mock()
        series = self.run_series({"base": self.profile, "rules": rules})
        self.assertTrue(series["complete"], series["issues"])
        self.assert_matches_single(series, "base")
        self.assert_matches_single(series, "rules")
        self.assertEqual(self.scores.call_count, 0)
        self.assertEqual(self.detect.call_count, 0)

    def test_full_only_vs_full_yolo_same_wd_match_single_paths(self):
        """Task 2.2: detector parts are not mixed between the two variants."""
        warmed = self.executor.run(self.profile, self.frames)
        self.assertTrue(warmed["complete"], warmed["issues"])
        series = self.run_series({"full": self.full_only(0.6), "yolo": self.profile})
        self.assertTrue(series["complete"], series["issues"])
        self.assert_matches_single(series, "full")
        self.assert_matches_single(series, "yolo")
        full_row = series["results"]["full"]["frames"][self.frame_ids[0]]
        yolo_row = series["results"]["yolo"]["frames"][self.frame_ids[0]]
        self.assertEqual(full_row["regions"], {})
        self.assertEqual(set(yolo_row["regions"]), {"body"})

    def test_wd_view_difference_matches_single_paths(self):
        """Task 2.2: wd_view is a compute input; the changed variant stays
        incomplete exactly as on the single path, the base stays complete."""
        warmed = self.executor.run(self.profile, self.frames)
        self.assertTrue(warmed["complete"], warmed["issues"])
        padding = self.variant(op="set_padding", detector="body", view="wd_view",
                               unit="px", value=1)
        series = self.run_series({"base": self.profile, "padding": padding})
        self.assertTrue(series["results"]["base"]["complete"],
                        series["results"]["base"]["issues"])
        self.assertFalse(series["results"]["padding"]["complete"])
        self.assert_matches_single(series, "base")
        self.assert_matches_single(series, "padding")

    def test_sam_settings_difference_matches_single_paths(self):
        """Task 2.2: SAM prompt/settings are compute inputs, not filters."""
        profile = copy.deepcopy(self.profile)
        profile["detectors"].append(dict(
            kind="sam", name="ornament", enabled=False, prompt="hair bow", confidence=0.4,
            mask_threshold=0.5, min_mask_area_px=1, max_regions=4,
            view=dict(mode="mask", padding_unit="fraction", padding_value=0.25),
            rules=dict(region_gen_threshold=0.3, allowed_tags=["bow"])))
        sam = self.wd.parent / "sam"
        sam.mkdir()
        for name in ("model.safetensors", "config.json", "processor_config.json",
                     "tokenizer_config.json", "tokenizer.json"):
            (sam / name).write_bytes(b"fixture")
        executor = CandidateExecutor(self.store, **self.worker_args,
                                     sam_models={"ornament": sam})
        processing = import_module(runtime_module().__package__ + ".comfy_processing")
        profiles = comparison_profiles(profile, yolo=["body"], sam=["ornament"])
        def segment(images, settings, sources, batch):
            image = images[0]
            mask = np.zeros((image.height, image.width), dtype=bool)
            mask[2:6, 2:6] = True
            return [{"regions": {"ornament": [
                {"bbox": [2, 2, 6, 6], "mask": mask, "segmentation_score": 0.9}]}}]
        with patch.object(processing, "segment_frames", side_effect=segment):
            warmed = executor.run(profiles["sam"], self.frames)
        self.assertTrue(warmed["complete"], warmed["issues"])
        changed = copy.deepcopy(profiles["sam"])
        for detector in changed["detectors"]:
            if detector.get("kind") == "sam":
                detector["prompt"] = "ribbon"
        series = self.run_series({"base": profiles["sam"], "reprompt": changed},
                                 executor=executor)
        self.assertTrue(series["results"]["base"]["complete"],
                        series["results"]["base"]["issues"])
        self.assertFalse(series["results"]["reprompt"]["complete"])
        self.assert_matches_single(series, "base", executor=executor)
        self.assert_matches_single(series, "reprompt", executor=executor)

    def test_missing_artifacts_match_single_paths(self):
        """Task 2.2: cold reuse_only keeps the previous incompleteness."""
        profiles = {"t010": self.full_only(0.1), "t040": self.full_only(0.4)}
        series = self.run_series(profiles)
        self.assertFalse(series["complete"])
        for name in profiles:
            self.assert_matches_single(series, name)
        self.scores.assert_not_called()

    def test_pending_geometry_matches_single_paths(self):
        """Task 2.2: deferred geometry stays deferred per variant."""
        series = self.run_series({"yolo": self.profile})
        self.assertFalse(series["complete"])
        self.assert_matches_single(series, "yolo")
        self.scores.assert_not_called()
        self.detect.assert_not_called()

    def test_broken_payload_matches_single_paths(self):
        """Task 2.2: a corrupted wd payload is refused the same way."""
        warmed = self.executor.run(self.full_only(0.4), self.frames)
        self.assertTrue(warmed["complete"], warmed["issues"])
        original_load = self.store.load
        def bad_load(aid, *args, **kwargs):
            record = original_load(aid, *args, **kwargs)
            payload = record.get("payload") if isinstance(record, dict) else None
            if isinstance(payload, dict) and "general" in payload:
                record = dict(record)
                payload = copy.deepcopy(payload)
                payload["general"]["bow"] = 2.0
                record["payload"] = payload
            return record
        profiles = {"t010": self.full_only(0.1), "t040": self.full_only(0.4)}
        with patch.object(self.store, "load", bad_load):
            series = self.run_series(profiles)
            self.assertFalse(series["complete"])
            for name in profiles:
                self.assert_matches_single(series, name)

    def counted_series(self, profiles, executor=None):
        """Run series counting plan_image/compute_image/_image entries."""
        executor = executor or self.executor
        runtime = optimizer_executor._runtime
        counts = {"plan": 0, "compute": 0, "image": 0, "stages": 0}
        orig_plan = runtime.PersistentCalculator.plan_image
        orig_compute = runtime.PersistentCalculator.compute_image
        orig_stages = runtime.PersistentCalculator._stages
        orig_image = executor._image

        def counting_plan(calc, image, **kwargs):
            counts["plan"] += 1
            return orig_plan(calc, image, **kwargs)

        def counting_compute(calc, image, **kwargs):
            counts["compute"] += 1
            return orig_compute(calc, image, **kwargs)

        def counting_stages(calc, image):
            counts["stages"] += 1
            return orig_stages(calc, image)

        from contextlib import contextmanager
        @contextmanager
        def counting_image(name, checksum):
            counts["image"] += 1
            with orig_image(name, checksum) as image:
                yield image

        with patch.object(runtime.PersistentCalculator, "plan_image", counting_plan), \
                patch.object(runtime.PersistentCalculator, "compute_image", counting_compute), \
                patch.object(runtime.PersistentCalculator, "_stages", counting_stages), \
                patch.object(executor, "_image", counting_image):
            result = self.run_series(profiles, executor=executor)
        return result, counts

    def test_threshold_variants_share_compute_once_per_frame(self):
        """Tasks 3.1-3.3: one plan/compute per frame for threshold variants;
        costs: shared calculation attributed to the leader variant only."""
        warmed = self.executor.run(self.full_only(0.4), self.frames)
        self.assertTrue(warmed["complete"], warmed["issues"])
        profiles = {"t010": self.full_only(0.1), "t040": self.full_only(0.4),
                    "t055": self.full_only(0.55)}
        series, counts = self.counted_series(profiles)
        self.assertTrue(series["complete"], series["issues"])
        n = len(self.frame_ids)
        self.assertEqual(counts["compute"], n)
        self.assertEqual(counts["plan"], n)
        # scan (n) + assembly (n); the previous path opened 3n in assembly.
        self.assertEqual(counts["image"], 2 * n)
        leader = series["results"]["t010"]["costs"]
        member = series["results"]["t040"]["costs"]
        self.assertGreater(leader["calculation_seconds"], 0)
        self.assertEqual(member["calculation_seconds"], 0)
        self.assertGreater(member["filter_seconds"], 0)
        self.assertEqual(series["costs"]["model_calls"]["wd_inference"], 0)
        for name in profiles:
            self.assert_matches_single(series, name)

    def test_wd_view_difference_is_not_shared(self):
        """Tasks 3.2-3.3: wd_view differs in inference, so no group sharing
        of the affected plan; the padding variant keeps its single outcome."""
        warmed = self.executor.run(self.profile, self.frames)
        self.assertTrue(warmed["complete"], warmed["issues"])
        padding = self.variant(op="set_padding", detector="body", view="wd_view",
                               unit="px", value=1)
        series, counts = self.counted_series({"base": self.profile, "padding": padding})
        self.assertTrue(series["results"]["base"]["complete"])
        self.assertFalse(series["results"]["padding"]["complete"])
        self.assertEqual(counts["plan"], 2 * len(self.frame_ids))
        self.assertEqual(counts["compute"], len(self.frame_ids))

    def test_only_from_source_shares_stages_but_not_evidence_package(self):
        """Tasks 3.2-3.3: only_from_source is a filter rule embedded in the
        evidence source_settings. The expensive stages/raw inputs are built
        once per frame (one _stages execution in assembly), while packaging
        and save_evidence stay per variant: two compute_image calls per
        frame with distinct evidence_refs and independent filtered results,
        in both variant orders."""
        warmed = self.executor.run(self.profile, self.frames)
        self.assertTrue(warmed["complete"], warmed["issues"])
        rules = self.variant(op="set_rule_tags", detector="body",
                             field="only_from_source", value=["bow"])
        n = len(self.frame_ids)
        for profiles in ({"base": self.profile, "rules": rules},
                         {"rules": rules, "base": self.profile}):
            series, counts = self.counted_series(profiles)
            self.assertTrue(series["complete"], series["issues"])
            self.assertEqual(counts["compute"], 2 * n)
            # scan _stages (2 variants x n) + assembly misses (1 x n).
            self.assertEqual(counts["stages"], 3 * n)
            self.assert_matches_single(series, "base")
            self.assert_matches_single(series, "rules")
            for fid in self.frame_ids:
                base_ref = series["results"]["base"]["frames"][fid]["evidence_ref"]
                rules_ref = series["results"]["rules"]["frames"][fid]["evidence_ref"]
                self.assertNotEqual(base_ref, rules_ref)

    def test_group_compute_error_is_memoised_per_frame(self):
        """Review point 2: a controlled _INPUT_ERRORS failure inside the
        shared compute_image is executed once per group per frame, the same
        diagnostic is attributed to each group member independently, and a
        neighbouring group still computes successfully."""
        warmed = self.executor.run(self.profile, self.frames)
        self.assertTrue(warmed["complete"], warmed["issues"])
        runtime = optimizer_executor._runtime
        orig_compute = runtime.PersistentCalculator.compute_image
        calls = {"full": 0, "regional": 0}

        def flaky(calc, image, **kwargs):
            if calc.inference["sources"]:
                calls["regional"] += 1
            else:
                calls["full"] += 1
                raise ValueError("boom compute")
            return orig_compute(calc, image, **kwargs)

        profiles = {"full_a": self.full_only(0.1), "full_b": self.full_only(0.4),
                    "yolo": self.profile}
        with patch.object(runtime.PersistentCalculator, "compute_image", flaky):
            series = self.run_series(profiles)
        n = len(self.frame_ids)
        self.assertEqual(calls["full"], n)
        self.assertEqual(calls["regional"], n)
        for name in ("full_a", "full_b"):
            row = series["results"][name]
            self.assertFalse(row["complete"])
            self.assertTrue(row["issues"])
            self.assertTrue(all("boom compute" in (issue.get("detail") or "")
                                for issue in row["issues"]), row["issues"])
        self.assertEqual(series["results"]["full_a"]["issues"],
                         series["results"]["full_b"]["issues"])
        self.assertTrue(series["results"]["yolo"]["complete"],
                        series["results"]["yolo"]["issues"])
        self.assert_matches_single(series, "yolo")

    def test_frame_store_proxy_never_mutates_caller_store(self):
        """Review point: per-frame load caching must use a frame-local proxy
        delegating to the caller's store. The caller's store.load must stay
        untouched during assembly (also under KeyboardInterrupt), mutations
        through the caller store or the proxy must not leak across, and no
        group evidence may be retained after the series."""
        warmed = self.executor.run(self.full_only(0.4), self.frames)
        self.assertTrue(warmed["complete"], warmed["issues"])
        orig_load = self.store.load
        runtime = optimizer_executor._runtime
        orig_compute = runtime.PersistentCalculator.compute_image
        records, evidence_refs = [], []

        def observing_compute(calc, image, **kwargs):
            result = orig_compute(calc, image, **kwargs)
            evidence, report = result
            try:
                evidence_refs.append(weakref.ref(evidence))
            except TypeError:
                pass
            record = {"own_load": "load" in self.store.__dict__,
                      "same_load": self.store.load == orig_load,
                      "calc_store_is_caller": calc.store is self.store}
            actions = [a for a in report.get("actions") or [] if a.get("artifact_id")]
            if actions:
                aid = actions[0]["artifact_id"]
                external = self.store.load(aid)
                payload = external.get("payload") or {}
                if isinstance(payload.get("general"), dict):
                    payload["general"]["bow"] = 999.0
                    via = calc.store.load(aid)
                    record["external_leaked"] = (
                        via["payload"]["general"].get("bow") == 999.0)
                    via["payload"]["general"]["bow"] = 888.0
                    record["proxy_leaked"] = (
                        self.store.load(aid)["payload"]["general"].get("bow") == 888.0)
            records.append(record)
            return result

        profiles = {"t010": self.full_only(0.1), "t040": self.full_only(0.4)}
        with patch.object(runtime.PersistentCalculator, "compute_image", observing_compute):
            series = self.run_series(profiles)
        self.assertTrue(series["complete"], series["issues"])
        self.assertTrue(records)
        for record in records:
            self.assertFalse(record["own_load"], record)
            self.assertTrue(record["same_load"], record)
            self.assertFalse(record["calc_store_is_caller"], record)
            self.assertFalse(record.get("external_leaked", True), record)
            self.assertFalse(record.get("proxy_leaked", True), record)
        self.assertNotIn("load", self.store.__dict__)
        self.assertEqual(self.store.load, orig_load)
        gc.collect()
        self.assertTrue(all(ref() is None for ref in evidence_refs),
                        "group evidence retained after the series")

        def interrupting_compute(calc, image, **kwargs):
            records.append({"own_load": "load" in self.store.__dict__})
            raise KeyboardInterrupt

        with patch.object(runtime.PersistentCalculator, "compute_image",
                          interrupting_compute):
            with self.assertRaises(KeyboardInterrupt):
                self.run_series(profiles)
        self.assertFalse(records[-1]["own_load"])
        self.assertNotIn("load", self.store.__dict__)
        self.assertEqual(self.store.load, orig_load)
        # The caller store keeps working normally afterwards.
        series_after = self.run_series(profiles)
        self.assertTrue(series_after["complete"], series_after["issues"])
        self.assert_matches_single(series_after, "t040")


if __name__ == "__main__":
    unittest.main()

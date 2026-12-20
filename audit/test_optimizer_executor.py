import base64
import copy
from io import BytesIO
import json
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from manager.optimizer_contract import ContractError, OPERATIONS, RANGE_FIELDS
from manager.optimizer_planner import candidate_profile, comparison_profiles
from Scripts.artifact_store import ArtifactStore
from Scripts.inference_plan import file_digest
from Scripts.optimizer_executor import CandidateExecutor
from Scripts.persistent_evidence import load_evidence
from Scripts.workflow_api import runtime_module


class OptimizerExecutorTests(unittest.TestCase):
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

    def frame(self, result):
        return result["frames"][self.path.name]

    def test_refilter_padding_and_detection_reuse(self):
        cold_plan = self.executor.plan(self.profile, self.frames)
        self.assertFalse(cold_plan["ready"])
        self.assertEqual(cold_plan["estimated_calls"]["yolo_geometry"], 1)
        self.assertEqual(cold_plan["deferred_regions"], 1)
        self.scores.assert_not_called()
        self.detect.assert_not_called()

        base = self.executor.run(self.profile, self.frames)
        self.assertTrue(base["complete"], base["issues"])
        self.assertEqual(base["costs"]["model_calls"]["wd_inference"], 2)
        self.assertEqual(base["costs"]["model_calls"]["yolo_inference"], 1)
        self.assertEqual(set(self.frame(base)["merged_tags"]["general"]), {"ribbon"})

        threshold = self.variant(op="set_full_threshold", category="general", value=0.4)
        refiltered = self.executor.run(threshold, self.frames, mode="reuse_only")
        self.assertTrue(refiltered["complete"], refiltered["issues"])
        self.assertEqual(refiltered["costs"]["model_calls"]["wd_inference"], 0)
        self.assertEqual(set(self.frame(refiltered)["merged_tags"]["general"]), {"bow", "ribbon"})
        self.assertEqual(self.frame(base)["evidence_ref"], self.frame(refiltered)["evidence_ref"])

        rules = self.variant(op="set_rule_tags", detector="body", field="only_from_source", value=["bow"])
        refiltered = self.executor.run(rules, self.frames, mode="reuse_only")
        self.assertTrue(refiltered["complete"], refiltered["issues"])
        self.assertEqual(refiltered["costs"]["model_calls"]["wd_inference"], 0)
        self.assertEqual(refiltered["costs"]["model_calls"]["yolo_inference"], 0)

        padding = self.variant(op="set_padding", detector="body", view="wd_view", unit="px", value=1)
        denied = self.executor.run(padding, self.frames, mode="reuse_only")
        self.assertFalse(denied["complete"])
        self.assertEqual([issue["stage"] for issue in denied["issues"]], ["wd_crop"])
        self.assertEqual(self.scores.call_count, 2)
        self.detect.assert_called_once()
        padded = self.executor.run(padding, self.frames)
        self.assertTrue(padded["complete"], padded["issues"])
        self.assertEqual(padded["costs"]["model_calls"]["wd_inference"], 1)
        self.assertEqual(padded["costs"]["model_calls"]["yolo_inference"], 0)
        self.assertEqual(self.frame(padded)["regions"]["body"][0]["view"]["crop_bbox"], [0, 0, 6, 6])

        confidence = self.variant(op="set_confidence", detector="body", value=0.8)
        rescanned = self.executor.run(confidence, self.frames)
        self.assertTrue(rescanned["complete"], rescanned["issues"])
        self.assertEqual(rescanned["costs"]["model_calls"]["wd_inference"], 0)
        self.assertEqual(rescanned["costs"]["model_calls"]["yolo_inference"], 1)

    def test_rejects_missing_or_incomplete_raw_evidence(self):
        refused = self.executor.run(self.profile, self.frames, mode="reuse_only")
        self.assertFalse(refused["complete"])
        self.scores.assert_not_called()
        self.detect.assert_not_called()
        self.scores.side_effect = None
        self.scores.return_value = [{"general": {"bow": 0.5}, "ratings": {"safe": 0.9},
                                     "character": {}}]
        invalid = self.executor.run(self.profile, self.frames)
        self.assertFalse(invalid["complete"])
        self.assertNotIn("evidence_ref", self.frame(invalid))
        self.assertIn("Incomplete WD raw scores", str(invalid["issues"]))
        self.assertFalse(self.executor.plan(self.profile, self.frames)["ready"])

    def test_only_exact_selected_images_with_matching_hashes(self):
        self.path.with_name("unselected.png").write_bytes(b"not an image")
        with self.assertRaises(ContractError):
            self.executor.run(self.profile, [])
        mismatch = copy.deepcopy(self.frames)
        mismatch[0]["image_sha256"] = "0" * 64
        failed = self.executor.run(self.profile, mismatch)
        self.assertFalse(failed["complete"])
        self.assertIn("snapshot", str(failed["issues"]))
        self.scores.assert_not_called()
        self.detect.assert_not_called()
        result = self.executor.run(self.profile, self.frames)
        self.assertTrue(result["complete"], result["issues"])
        self.assertEqual(list(result["frames"]), [self.path.name])

    def sam_branch(self):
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
        executor = CandidateExecutor(self.store, **self.worker_args, sam_models={"ornament": sam})
        processing = import_module(runtime_module().__package__ + ".comfy_processing")
        return comparison_profiles(profile, yolo=["body"], sam=["ornament"]), executor, processing

    def test_compare_full_regional_yolo_sam_and_combination(self):
        profiles, executor, processing = self.sam_branch()
        mask = np.zeros((10, 10), dtype=bool)
        mask[2:6, 2:6] = True
        mask[4, 4] = False

        def segment(images, settings, sources, batch):
            self.assertFalse(settings["allow_download"])
            self.assertEqual(len(images), 1)
            return [{"regions": {"ornament": [
                {"bbox": [2, 2, 6, 6], "mask": mask, "segmentation_score": 0.9}]}}]

        with patch.object(processing, "segment_frames", side_effect=segment) as sam_inference:
            results = {}
            for name in ("full", "regional_base", "yolo", "sam", "yolo_sam"):
                report = executor.run(profiles[name], self.frames)
                self.assertTrue(report["complete"], report["issues"])
                results[name] = self.frame(report)
            sam_inference.assert_called_once()
            self.detect.assert_called_once()
            self.assertEqual(report["costs"]["model_calls"]["wd_inference"], 0)
            self.assertEqual(report["costs"]["model_calls"]["sam_inference"], 0)
            self.assertEqual(report["costs"]["model_calls"]["yolo_inference"], 0)
            self.assertEqual(self.scores.call_count, 3)

            changed = copy.deepcopy(profiles["yolo_sam"])
            changed["detectors"][1]["view"]["padding_value"] = 0.0
            recrop = executor.run(changed, self.frames)
            self.assertTrue(recrop["complete"], recrop["issues"])
            self.assertEqual(recrop["costs"]["model_calls"]["wd_inference"], 1)
            self.assertEqual(recrop["costs"]["model_calls"]["sam_inference"], 0)
            self.assertEqual(recrop["costs"]["model_calls"]["yolo_inference"], 0)
            changed["detectors"][1]["prompt"] = "ribbon"
            reprompt = executor.run(changed, self.frames)
            self.assertTrue(reprompt["complete"], reprompt["issues"])
            self.assertEqual(sam_inference.call_args.args[2][0]["prompt"], "ribbon")
            self.assertEqual(reprompt["costs"]["model_calls"]["sam_inference"], 1)
            self.assertEqual(reprompt["costs"]["model_calls"]["yolo_inference"], 0)
            self.assertEqual(reprompt["costs"]["model_calls"]["wd_inference"], 0)

        self.assertEqual(results["full"]["regions"], {})
        self.assertEqual(results["regional_base"]["evidence_ref"], results["yolo"]["evidence_ref"])
        self.assertEqual(set(results["sam"]["regions"]), {"ornament"})
        combined = results["yolo_sam"]
        self.assertEqual(set(combined["regions"]), {"body", "ornament"})
        self.assertEqual(combined["merged_tags"]["provenance"]["bow"]["source"], "ornament:0")
        self.assertEqual(combined["merged_tags"]["provenance"]["ribbon"]["source"], "body:0")
        region = combined["regions"]["ornament"][0]
        self.assertEqual(region["view"]["crop_bbox"], [1, 1, 7, 7])
        self.assertEqual(region["segmentation_score"], 0.9)
        saved = load_evidence(self.store, combined["evidence_ref"]).data()["frames"][0]
        mask_png = saved["detectors"]["ornament"][0]["mask_png"]
        with Image.open(BytesIO(base64.b64decode(mask_png))) as restored:
            np.testing.assert_array_equal(np.asarray(restored) != 0, mask)
        record = self.store.load(combined["evidence_ref"])
        self.assertEqual({self.store.load(ref)["stage"] for ref in record["dependencies"]},
                         {"wd_full", "wd_crop", "sam_geometry", "yolo_geometry"})

    def test_empty_sam_is_complete_but_unavailable_and_failed_are_not(self):
        profiles, executor, processing = self.sam_branch()
        unavailable = self.executor.run(profiles["yolo_sam"], self.frames)
        self.assertFalse(unavailable["complete"])
        self.assertEqual(unavailable["issues"][0]["source"], "ornament")
        self.assertEqual(unavailable["issues"][0]["reason"], "source_unavailable")
        self.scores.assert_not_called()
        self.detect.assert_not_called()

        with patch.object(processing, "segment_frames", side_effect=RuntimeError("SAM worker failed")):
            failed = executor.run(profiles["sam"], self.frames)
        self.assertFalse(failed["complete"])
        self.assertEqual(failed["issues"][0]["stage"], "sam_geometry")
        self.assertEqual(failed["costs"]["geometry_attempts"], {"ornament": 1})
        self.assertNotIn("regions", self.frame(failed))

        with patch.object(processing, "segment_frames", return_value=[{"regions": {"ornament": []}}]):
            empty = executor.run(profiles["sam"], self.frames)
        self.assertTrue(empty["complete"], empty["issues"])
        frame = self.frame(empty)
        self.assertEqual(frame["regions"], {"ornament": []})
        self.assertNotIn("bow", frame["merged_tags"]["general"])
        self.assertEqual(frame["geometry"]["sam"][0]["prompt"], "hair bow")

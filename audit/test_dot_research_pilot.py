import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from manager.dot_research_pilot import LETTERS, PAIRS, PilotError, build_pilot_profiles, evaluate_pilot

HASH_A = "a" * 64
FRAMES = ["f1", "f2", "f3", "f4"]


def baseline_profile():
    def detector(name):
        return {
            "name": name,
            "kind": "yolo",
            "model_path": f"models/{name}.pt",
            "model_sha256": HASH_A,
            "confidence": 0.25,
            "classes": [0],
            "rules": {"region_gen_threshold": 0.5},
            "wd_view": {"padding_unit": "px", "padding_value": 8, "background_rgb": [255, 255, 255]},
        }

    return {
        "schema_version": 1,
        "name": "pilot-base",
        "description": "fixture",
        "tagger": {
            "model": "wd-eva02-large-tagger-v3",
            "weights_sha256": HASH_A,
            "labels_sha256": HASH_A,
            "preprocess": {"input_size": 448},
        },
        "full": {"gen_threshold": 0.35, "char_threshold": 0.75, "remove_tags": []},
        "detectors": [detector("person"), detector("face")],
    }


def bounds():
    return {
        "schema_version": 1,
        "operations": ["set_full_threshold", "set_enabled", "set_region_threshold", "set_rule_tags"],
        "detectors": ["person", "face"],
        "fields": ["allowed_tags"],
        "classes": [0],
        "ranges": {
            "threshold": {"min": 0.05, "max": 0.95},
            "confidence": {"min": 0.05, "max": 0.95},
            "mask_threshold": {"min": 0.1, "max": 0.9},
            "padding_px": {"min": 0, "max": 64},
            "padding_fraction": {"min": 0, "max": 0.25},
            "padding_percent": {"min": 0, "max": 50},
            "min_mask_area_px": {"min": 1, "max": 1000},
            "max_regions": {"min": 1, "max": 32},
        },
    }


def results_fixture():
    sets = {
        "A": {"x"},
        "B": {"x", "y"},
        "C": {"y"},
        "D": {"z"},
        "E": {"x", "y", "z"},
        "F": {"x", "z"},
    }
    return {
        letter: {
            frame: {
                "complete": True,
                "merged_tags": {"general": sorted(tags), "character": [], "provenance": {t: {"source": "full"} for t in tags}},
            }
            for frame in FRAMES
        }
        for letter, tags in sets.items()
    }


class PilotPlanTest(unittest.TestCase):
    def test_profiles_distinct_and_face_independent(self):
        profiles = build_pilot_profiles(baseline_profile(), bounds())
        self.assertEqual(tuple(profiles), LETTERS)
        digests = []
        from manager.optimizer_contract import profile_digest

        for letter in LETTERS:
            digests.append(profile_digest(profiles[letter]))
        self.assertEqual(len(set(digests)), 6)
        detectors_d = {d["name"]: d for d in profiles["D"]["detectors"]}
        self.assertFalse(detectors_d["person"]["enabled"])
        self.assertTrue(detectors_d["face"]["enabled"])
        self.assertEqual(detectors_d["face"]["rules"].get("allowed_tags"), ["yellow_eyes", "eyelashes", "smile"])
        person_b = next(d for d in profiles["B"]["detectors"] if d["name"] == "person")
        self.assertEqual(person_b["rules"]["region_gen_threshold"], 0.35)

    def test_invalid_bounds_rejected(self):
        bad = bounds()
        bad["operations"] = ["set_enabled"]
        with self.assertRaises(PilotError):
            build_pilot_profiles(baseline_profile(), bad)


class PilotEvaluateTest(unittest.TestCase):
    def test_full_24_cells_and_pairs(self):
        plans = build_pilot_profiles(baseline_profile(), bounds())
        from manager.optimizer_contract import profile_digest

        proof = {
            "profile_digest": profile_digest(plans["D"]),
            "frames_complete": 4,
            "model_calls": 0,
            "mode": "reuse_only",
            "complete": True,
        }
        report = evaluate_pilot(
            results_fixture(), FRAMES, plan_profiles=plans,
            metadata={"model_inference_calls": 0, "face_proof": proof},
        )
        self.assertFalse(report.blocked)
        self.assertEqual((report.cells_total, report.cells_present), (24, 24))
        self.assertTrue(report.face_independent)
        self.assertEqual(report.face_cells_present, 4)
        by_label = {p.label: p for p in report.pairs}
        self.assertEqual([p.label for p in report.pairs], [f"{c}-{b}" for c, b in PAIRS])
        self.assertEqual((by_label["B-A"].gained, by_label["B-A"].lost), (4, 0))
        self.assertEqual((by_label["C-B"].gained, by_label["C-B"].lost), (0, 4))
        self.assertEqual((by_label["D-A"].gained, by_label["D-A"].lost), (4, 4))
        self.assertEqual((by_label["E-C"].gained, by_label["E-C"].lost), (8, 0))
        self.assertEqual((by_label["F-C"].gained, by_label["F-C"].lost), (8, 4))
        self.assertEqual((by_label["F-E"].gained, by_label["F-E"].lost), (0, 4))
        for pair in report.pairs:
            self.assertEqual(pair.frames_compared, 4)

    def test_missing_cell_blocks(self):
        results = results_fixture()
        del results["C"]["f2"]
        report = evaluate_pilot(results, FRAMES)
        self.assertTrue(report.blocked)
        self.assertEqual(report.cells_present, 23)
        self.assertIn("missing_cells:1", report.block_reasons)

    def test_inference_calls_block(self):
        report = evaluate_pilot(results_fixture(), FRAMES, metadata={"model_inference_calls": 2})
        self.assertTrue(report.blocked)
        self.assertIn("inference_calls:2", report.block_reasons)

    def test_strict_prerequisites(self):
        results = results_fixture()
        with self.assertRaises(PilotError):
            evaluate_pilot(results, FRAMES[:1])
        with self.assertRaises(PilotError):
            evaluate_pilot(results, ["f1", "f1", "f2", "f3"])
        # complete=False cell does not count as present
        partial = results_fixture()
        partial["B"]["f1"] = {**partial["B"]["f1"], "complete": False}
        report = evaluate_pilot(partial, FRAMES, metadata={"model_inference_calls": 0})
        self.assertTrue(report.blocked)
        self.assertIn("missing_cells:1", report.block_reasons)
        # missing/string inference confirmation is unverified, plan required
        report = evaluate_pilot(results_fixture(), FRAMES, metadata={"model_inference_calls": "0"})
        self.assertTrue(report.blocked)
        self.assertIn("inference_unverified", report.block_reasons)
        self.assertIn("plan_missing", report.block_reasons)
        self.assertFalse(report.face_independent)
        # D not following the plan blocks
        plans = build_pilot_profiles(baseline_profile(), bounds())
        tampered = {k: (dict(v) if isinstance(v, dict) else v) for k, v in plans.items()}
        import copy as _copy

        tampered_d = _copy.deepcopy(plans["D"])
        for det in tampered_d["detectors"]:
            if det["name"] == "person":
                det["enabled"] = True
        tampered["D"] = tampered_d
        report = evaluate_pilot(
            results_fixture(), FRAMES, plan_profiles=tampered,
            metadata={"model_inference_calls": 0},
        )
        self.assertTrue(report.blocked)
        self.assertIn("plan_mismatch:D", report.block_reasons)
        self.assertFalse(report.face_independent)

    def test_identical_d_output_accepted_with_proof(self):
        # D tags identical to A are legitimate when plan+executor proof hold.
        from manager.optimizer_contract import profile_digest

        plans = build_pilot_profiles(baseline_profile(), bounds())
        results = results_fixture()
        for frame in FRAMES:
            results["D"][frame] = results["A"][frame]
        proof = {
            "profile_digest": profile_digest(plans["D"]),
            "frames_complete": 4,
            "model_calls": 0,
            "mode": "reuse_only",
            "complete": True,
        }
        report = evaluate_pilot(
            results, FRAMES, plan_profiles=plans,
            metadata={"model_inference_calls": 0, "face_proof": proof},
        )
        self.assertTrue(report.face_independent)
        self.assertFalse(report.blocked)
        # Bare flag form is no longer accepted as proof.
        bare = evaluate_pilot(
            results, FRAMES, plan_profiles=plans,
            metadata={"model_inference_calls": 0, "face_reuse_only_ready": True},
        )
        self.assertFalse(bare.face_independent)
        self.assertIn("face_reuse_unproven", bare.block_reasons)

    def test_full_threshold_and_other_sources_disabled(self):
        profile = baseline_profile()
        profile["detectors"].append(
            {
                "name": "extra",
                "kind": "yolo",
                "model_path": "models/extra.pt",
                "model_sha256": HASH_A,
                "confidence": 0.25,
                "classes": [0],
                "rules": {},
                "wd_view": {"padding_unit": "px", "padding_value": 8, "background_rgb": [255, 255, 255]},
            }
        )
        b = bounds()
        b["detectors"] = ["person", "face", "extra"]
        b["operations"] = ["set_full_threshold", "set_region_threshold", "set_rule_tags", "set_enabled"]
        profiles = build_pilot_profiles(profile, b)
        for letter, prof in profiles.items():
            self.assertEqual(prof["full"]["gen_threshold"], 0.15, letter)
            self.assertEqual(prof["full"]["char_threshold"], profile["full"]["char_threshold"], letter)
            by_name = {d["name"]: d for d in prof["detectors"]}
            self.assertFalse(by_name["extra"]["enabled"], letter)
        face_e = next(d for d in profiles["E"]["detectors"] if d["name"] == "face")
        self.assertEqual(face_e["rules"].get("allowed_tags") or [], [])
        person_e = next(d for d in profiles["E"]["detectors"] if d["name"] == "person")
        self.assertTrue(person_e["enabled"])


class FaceReuseOnlyProofTest(unittest.TestCase):
    """Real stock CandidateExecutor: D (face on, person off) plans ready
    under reuse_only from cache populated by a baseline run, with zero
    hook calls during planning."""

    def test_d_reuse_only_ready_without_person(self):
        import json as _json
        from hashlib import sha256
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock

        try:
            from PIL import Image

            from Scripts.artifact_store import ArtifactStore
            from Scripts.inference_plan import file_digest
            from Scripts.optimizer_executor import CandidateExecutor
        except ImportError:
            self.skipTest("executor dependencies (numpy/PIL) unavailable in this venv")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "search"
            dataset.mkdir()
            frames = []
            for index in range(4):
                path = dataset / f"f{index}.png"
                with Image.new("RGB", (10, 10), "white") as image:
                    image.paste("black", (0, 0, 4, 4))
                    image.save(path)
                frames.append({"id": path.name, "image_sha256": file_digest(path)})
            det_file = root / "det.pt"
            det_file.write_bytes(b"fixture detector")
            wd = root / "wd"
            wd.mkdir()
            (wd / "model.safetensors").write_bytes(b"fixture weights")
            (wd / "selected_tags.csv").write_text("name,category\nbow,0\nyellow_eyes,0\n")
            (wd / "config.json").write_text(_json.dumps({
                "num_classes": 2,
                "pretrained_cfg": {"input_size": [3, 32, 32], "mean": [0.5] * 3,
                                   "std": [0.5] * 3, "interpolation": "bilinear"},
            }))

            def detector(name):
                return {
                    "name": name, "kind": "yolo", "model_path": det_file.name,
                    "confidence": 0.25, "classes": [0], "rules": {},
                    "wd_view": {"padding_unit": "px", "padding_value": 8,
                                "background_rgb": [255, 255, 255]},
                }

            base = {
                "schema_version": 1, "name": "exec-base", "tagger": {"model": "vit"},
                "full": {"gen_threshold": 0.35, "char_threshold": 0.75},
                "detectors": [detector("person"), detector("face")],
            }
            scores = Mock(side_effect=lambda images: [
                {"general": {"yellow_eyes": 0.9, "bow": 0.8}, "character": {}, "ratings": {}}
                for _im in images
            ])
            detect = Mock(return_value={"regions": [{"bbox": [0, 0, 4, 4], "class_id": 0}]})
            store = ArtifactStore(dataset, root / "artifacts")
            executor = CandidateExecutor(
                store, wd_models={"vit": wd}, yolo_models={det_file.name: det_file},
                hooks={"wd": scores, "yolo": detect},
            )
            ran = executor.run(base, frames)
            self.assertTrue(ran["complete"], ran["issues"])
            plans = build_pilot_profiles(base, bounds())
            scores.reset_mock()
            detect.reset_mock()
            planned = executor.plan(plans["D"], frames, mode="reuse_only")
            self.assertTrue(planned["ready"], planned["issues"])
            self.assertEqual(sum(planned["estimated_calls"].values()), 0)
            scores.assert_not_called()
            detect.assert_not_called()

            # Real execution under reuse_only: A (both sources off) and D
            # (face on, person off) may legitimately produce identical tag
            # sets; D completeness comes from the face detector's cached
            # regions with zero model calls.
            scores.reset_mock()
            detect.reset_mock()
            run_a = executor.run(plans["A"], frames, mode="reuse_only")
            self.assertTrue(run_a["complete"], run_a["issues"])
            scores.assert_not_called()
            detect.assert_not_called()
            run_d = executor.run(plans["D"], frames, mode="reuse_only")
            self.assertTrue(run_d["complete"], run_d["issues"])
            self.assertEqual(sum(run_d["costs"]["model_calls"].values()), 0)
            scores.assert_not_called()
            detect.assert_not_called()
            for frame in frames:
                name = frame["id"]
                self.assertEqual(
                    set(run_d["frames"][name]["merged_tags"]["general"]),
                    set(run_a["frames"][name]["merged_tags"]["general"]),
                )
                self.assertEqual(set(run_d["frames"][name]["regions"]), {"face"})
                self.assertFalse(run_d["frames"][name]["regions"].get("person"))


if __name__ == "__main__":
    unittest.main()

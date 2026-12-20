import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from manager.dot_research_history import classify_historical, load_historical_file


def frame(complete=True, tags=("bow",), provenance=True, raw=False):
    merged = {
        "general": list(tags),
        "character": [],
        "provenance": {t: {"source": "full"} for t in tags} if provenance else {},
    }
    payload = {"complete": complete, "merged_tags": merged}
    if raw:
        payload["raw_scores"] = {"bow": 0.9}
    return payload


class ClassifyTest(unittest.TestCase):
    def test_complete(self):
        data = {"frames": {"f1": frame(), "f2": frame()}}
        hint = classify_historical(data)
        self.assertEqual(hint.classification, "complete")
        self.assertEqual((hint.frames_covered, hint.frames_expected), (2, 2))
        self.assertTrue(hint.provenance_complete)
        self.assertFalse(hint.has_raw_scores)
        self.assertFalse(hint.is_receipt)
        self.assertNotIn("bow", json.dumps(hint.to_summary()))

    def test_partial_and_absent(self):
        data = {"frames": {"f1": frame(), "f2": {"complete": False, "merged_tags": {"general": [], "character": []}}}}
        self.assertEqual(classify_historical(data).classification, "partial")
        data2 = {"frames": {"f1": {}, "f2": {}}}
        self.assertEqual(classify_historical(data2).classification, "absent")

    def test_vocabulary_mismatch_incomparable(self):
        data = {"vocabulary_sha256": "a" * 64, "frames": {"f1": frame()}}
        hint = classify_historical(data, expected_vocabulary_sha256="b" * 64)
        self.assertEqual(hint.classification, "incomparable")
        self.assertIn("vocabulary_mismatch", hint.gaps)

    def test_corrupt_shapes(self):
        self.assertEqual(classify_historical([1, 2]).classification, "corrupt")
        self.assertEqual(classify_historical({"zzz": 1}).classification, "corrupt")
        self.assertEqual(classify_historical(None).classification, "corrupt")

    def test_raw_scores_flag_but_never_receipt(self):
        data = {"frames": {"f1": frame(raw=True)}}
        hint = classify_historical(data)
        self.assertTrue(hint.has_raw_scores)
        self.assertFalse(hint.is_receipt)
        self.assertFalse(hint.to_summary()["is_receipt"])

    def test_provenance_gaps_explicit_unknown(self):
        data = {"frames": {"f1": frame(tags=("bow", "ribbon"), provenance=False)}}
        hint = classify_historical(data)
        self.assertFalse(hint.provenance_complete)
        self.assertEqual(hint.provenance_gap_count, 2)
        self.assertIn("provenance_incomplete", hint.gaps)

    def test_refilter_shape(self):
        data = {
            "schema_version": 1,
            "blind4": {
                "frame_names": ["01.png", "02.png"],
                "evaluator_provenance": {
                    "selected_tags": {"sha256": "e" * 64},
                    "frames": {"01.png": frame(), "02.png": frame()},
                },
            },
            "caformer_3177": {
                "thresholds": {"0.35": {"general": {}, "character": {}, "provenance": {}}},
                "added_vs_035": {"0.15": [{"tag": "x"}, {"tag": "y"}]},
                "lost_vs_035": {"0.15": [{"tag": "z"}]},
            },
        }
        hint = classify_historical(data, expected_vocabulary_sha256="e" * 64)
        self.assertEqual(hint.classification, "complete")
        self.assertEqual((hint.gained_count, hint.lost_count), (2, 1))
        bad = classify_historical(data, expected_vocabulary_sha256="f" * 64)
        self.assertEqual(bad.classification, "incomparable")

    def test_variants_are_separate_results(self):
        # Real blind4 shape: variants hold per-variant accepted tags;
        # evaluator_provenance.frames are evaluator counts for ALL variants.
        def variant_frame(tags):
            return {
                "accepted_general": {t: 0.9 for t in tags},
                "accepted_character": {},
                "provenance": {t: {"source": "full"} for t in tags},
            }

        data = {
            "blind4": {
                "frame_names": ["01.png", "02.png"],
                "evaluator_provenance": {
                    "frames": {"01.png": {"count": 3}, "02.png": {"count": 3}},
                },
                "variants": {
                    "full_t035": {
                        "profile_name": "A",
                        "frames": {"01.png": variant_frame(["a"]), "02.png": variant_frame(["a"])},
                    },
                    "full_person_t035_p035": {
                        "profile_name": "B",
                        "frames": {"01.png": variant_frame(["a", "b"])},
                    },
                },
            }
        }
        hint_a = classify_historical(data, variant="full_t035", expected_profile="A")
        self.assertEqual(hint_a.classification, "complete")
        hint_b = classify_historical(data, variant="full_person_t035_p035", expected_profile="B")
        self.assertEqual(hint_b.classification, "partial")  # 1 of 2 frames
        self.assertEqual(hint_b.frames_covered, 1)
        unspecified = classify_historical(data)
        self.assertEqual(unspecified.classification, "absent")
        self.assertIn("variant_unspecified", unspecified.gaps)
        missing = classify_historical(data, variant="face_t015_unfiltered")
        self.assertEqual(missing.classification, "absent")
        self.assertIn("variant_missing", missing.gaps)
        wrong_profile = classify_historical(data, variant="full_t035", expected_profile="B")
        self.assertEqual(wrong_profile.classification, "incomparable")

    def test_identity_extra_duplicate_substituted(self):
        sha_a, sha_b = "a" * 64, "b" * 64

        def located(sha):
            payload = frame()
            payload["image_sha256"] = sha
            return payload

        data = {
            "frames": {
                "f1": located(sha_a),
                "f2": located("c" * 64),  # substituted identity
                "f3": located(sha_b),  # extra, not expected
            }
        }
        hint = classify_historical(data, expected_frames={"f1": sha_a, "f2": sha_b})
        self.assertEqual(hint.frames_covered, 1)
        self.assertEqual(hint.frames_expected, 2)
        self.assertEqual(hint.classification, "partial")
        self.assertEqual(hint.extra_frame_count, 1)
        self.assertIn("extra_frames", hint.gaps)
        self.assertIn("substituted_frames", hint.gaps)

        dup_data = {
            "blind4": {
                "frame_names": ["f1", "f1", "f2"],
                "evaluator_provenance": {"frames": {"f1": frame(), "f2": frame()}},
            }
        }
        dup_hint = classify_historical(dup_data)
        self.assertEqual(dup_hint.duplicate_frame_count, 1)
        self.assertEqual(dup_hint.frames_expected, 2)
        self.assertEqual(dup_hint.classification, "complete")

    def test_missing_expected_vocabulary_not_comparable(self):
        data = {"frames": {"f1": frame()}}
        hint = classify_historical(data, expected_vocabulary_sha256="a" * 64)
        self.assertEqual(hint.classification, "incomparable")
        self.assertIn("vocabulary_unknown", hint.gaps)

    def test_load_file_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.json"
            p.write_text("{not json", encoding="utf-8")
            hint = load_historical_file(p, expected_frame_count=4)
            self.assertEqual(hint.classification, "corrupt")
            self.assertEqual(hint.frames_expected, 4)
            missing = load_historical_file(Path(tmp) / "nope.json")
            self.assertEqual(missing.classification, "corrupt")


if __name__ == "__main__":
    unittest.main()

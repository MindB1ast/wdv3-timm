import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from manager.dot_research_deltas import build_deltas


def profiles_fixture():
    return {
        "A": {"f1": {"general": {"a", "b"}, "character": set()}},
        "B": {"f1": {"general": {"b", "c"}, "character": set()}},
    }


class DeltasTest(unittest.TestCase):
    def test_gained_lost_with_evidence_intersections(self):
        evidence = {
            "B": {
                "f1": [
                    {"tag": "c", "category": "general", "source": "person", "status": "accepted", "reason": "merged"},
                    {"tag": "c", "category": "general", "source": "face", "status": "accepted", "reason": "lower_score"},
                    {"tag": "b", "category": "general", "source": "full", "status": "accepted", "reason": "merged"},
                ]
            },
            "A": {
                "f1": [
                    {"tag": "a", "category": "general", "source": "full", "status": "accepted", "reason": "merged"},
                ]
            },
        }
        summary = build_deltas("A", profiles_fixture(), evidence_by_profile=evidence)
        self.assertEqual((summary.gained_count, summary.lost_count), (1, 1))
        gained = next(d for d in summary.deltas if d.tag == "c")
        # Winner (merged) recorded, but ALL accepted sources kept.
        self.assertEqual(gained.sources["B"], ("person", "face"))
        self.assertEqual(gained.winners["B"], ("person",))
        self.assertEqual(summary.denominators["frames"], 1)
        self.assertEqual(summary.denominators["comparisons"], 1)

    def test_unknown_source_and_dispute_queue(self):
        summary = build_deltas("A", profiles_fixture())  # no provenance/evidence
        self.assertEqual(summary.unknown_source_count, 2)
        queue = summary.blind_queue()
        self.assertEqual(len(queue), 2)  # gained c + lost a, deduped by frame/tag
        for entry in queue:
            self.assertNotIn("A", entry.values())
            self.assertNotIn("B", entry.values())
            self.assertNotIn("sources", entry)

    def test_human_decision_last_wins_and_effects(self):
        decisions = [
            (("f1", "general", "c"), "no"),
            (("f1", "general", "c"), "yes"),  # later user decision wins
            (("f1", "general", "a"), "no"),  # losing a was good
        ]
        summary = build_deltas("A", profiles_fixture(), human_decisions=decisions)
        by_tag = {d.tag: d for d in summary.deltas}
        self.assertEqual(by_tag["c"].effect, "better")  # gained + yes
        self.assertEqual(by_tag["a"].effect, "better")  # lost + no
        # Effects decided, but provenance is still unknown -> both remain
        # in the dispute queue as unknown-source items.
        self.assertEqual(len(summary.blind_queue()), 2)
        self.assertTrue(by_tag["c"].dispute)
        self.assertTrue(by_tag["a"].dispute)

    def test_missing_frame_is_incomplete_not_empty(self):
        profiles = {
            "A": {
                "f1": {"general": {"a"}, "character": set()},
                "f2": {"general": {"a", "b"}, "character": set()},
            },
            "B": {"f1": {"general": {"a", "c"}, "character": set()}},  # f2 absent
        }
        summary = build_deltas("A", profiles)
        self.assertEqual(summary.incomplete_frames, ("f2",))
        self.assertEqual(summary.denominators["incomplete_frames"], 1)
        # f2 tags are NOT fabricated losses; only f1 gained c.
        self.assertEqual((summary.gained_count, summary.lost_count), (1, 0))

    def test_source_change_same_tag_not_lost(self):
        profiles = {
            "A": {"f1": {"general": {"a"}, "character": set()}},
            "B": {"f1": {"general": {"a"}, "character": set()}},
        }
        provenance = {"A": {"f1": {"a": "full"}}, "B": {"f1": {"a": "person"}}}
        summary = build_deltas("A", profiles, provenance_by_profile=provenance)
        self.assertEqual(summary.source_changed_count, 1)
        self.assertEqual((summary.gained_count, summary.lost_count), (0, 0))
        delta = summary.deltas[0]
        self.assertTrue(delta.changed_source)
        self.assertEqual(delta.sources["A"], ("full",))
        self.assertEqual(delta.sources["B"], ("person",))

    def test_blind_queue_limits(self):
        summary = build_deltas("A", profiles_fixture(), dispute_limit=1)
        self.assertEqual(len(summary.blind_queue()), 1)
        self.assertEqual(summary.blind_queue(0), ())
        self.assertEqual(len(summary.blind_queue(5)), 2)
        with self.assertRaises(ValueError):
            summary.blind_queue(-1)

    def test_real_apply_filters_decisions_linkage(self):
        try:
            from audit.test_tag_postprocessing import evidence_fixture, pipeline
        except ImportError:
            self.skipTest("torch-backed comfy fixtures unavailable in this venv")

        result = pipeline.apply_filters(evidence_fixture())
        frame = result.data()["frames"][0]
        merged_general = set(frame["merged_tags"]["general"])
        self.assertTrue(merged_general)
        profiles = {
            "EMPTY": {"first": {"general": set(), "character": set()}},
            "EV": {"first": {"general": set(merged_general), "character": set(frame["merged_tags"].get("character", {}))}},
        }
        evidence = {"EV": {"first": frame["decisions"]}}
        summary = build_deltas("EMPTY", profiles, evidence_by_profile=evidence)
        self.assertGreater(summary.gained_count, 0)
        for delta in summary.deltas:
            # every gained tag carries real accepted sources from decisions
            self.assertTrue(delta.sources["EV"], delta.tag)
            accepted = {d["source"] for d in frame["decisions"] if d["tag"] == delta.tag and d["status"] == "accepted"}
            self.assertTrue(set(delta.sources["EV"]) <= accepted, delta.tag)

    def test_provenance_single_source(self):
        provenance = {"B": {"f1": {"c": {"source": "person:x"}}}, "A": {"f1": {"a": "full"}}}
        summary = build_deltas("A", profiles_fixture(), provenance_by_profile=provenance)
        gained = next(d for d in summary.deltas if d.tag == "c")
        self.assertEqual(gained.sources["B"], ("person",))
        self.assertFalse(gained.source_unknown)


if __name__ == "__main__":
    unittest.main()

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audit.test_optimizer_memory import TrialTest
from manager.dot_research_review_queue import build_review_questions, decisions_by_frame_tag

KEY = b"test-key-0123456789abcdef"


class ReviewQueueAdapterTest(unittest.TestCase):
    def setUp(self):
        self.fx = TrialTest(methodName="test_local_gain_in_regression_costs_and_independent_examples")
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        self.trial = self.fx.record()
        with self.fx.catalog.open(True) as db:
            # The shared fixture inserts the image without present=1 (a real
            # scan sets it); _questions correctly requires a present image.
            db.execute("UPDATE images SET present=1 WHERE id=1")

    def build(self, pairs, **kwargs):
        with self.fx.catalog.open() as db:
            db.execute("BEGIN")
            return build_review_questions(db, self.fx.split, KEY, allowed_pairs=pairs, **kwargs)

    def test_filtered_questions_with_fresh_decisions(self):
        pair = [(self.fx.baseline, self.fx.candidate)]
        questions = self.build(pair)
        self.assertTrue(questions)
        tags = {q.tag for q in questions}
        self.assertEqual(tags, {"ribbon", "hair", "bow"})
        for q in questions:
            self.assertFalse(q.unbound)
            if q.confirmed:
                self.assertEqual(q.decision, "yes")
        # The region-scoped hair delta has no user decision for that exact
        # identity (fixture decided the frame-scope hair) -> unknown, not
        # fabricated; frame-scope decisions are confirmed.
        ear_hair = [q for q in questions if q.tag == "hair" and q.region == "ear"]
        self.assertTrue(ear_hair)
        self.assertTrue(all(q.decision == "unknown" and not q.confirmed for q in ear_hair))
        self.assertTrue(any(q.confirmed for q in questions))
        decisions = decisions_by_frame_tag(questions)
        self.assertTrue(decisions)
        self.assertTrue(all(v == "yes" for v in decisions.values()))
        blind = json.dumps([q.blind_entry() for q in questions])
        self.assertNotIn(self.fx.baseline, blind)
        self.assertNotIn(self.fx.candidate, blind)

    def test_pair_and_frame_filters(self):
        self.assertEqual(self.build([("nope-a", "nope-b")]), ())
        self.assertEqual(self.build([(self.fx.baseline, self.fx.candidate)], allowed_frame_refs={"nope"}), ())
        limited = self.build([(self.fx.baseline, self.fx.candidate)], limit=1)
        self.assertEqual(len(limited), 1)
        self.assertEqual(self.build([(self.fx.baseline, self.fx.candidate)], limit=0), ())

    def test_unknown_decision_not_fabricated(self):
        for region in ("", "ear"):
            case = dict(image=1, version=1, tag="bow", region=region)
            head = self.fx.memory.feedback_history(self.fx.review, self.fx.ref, **case)["head"]
            self.fx.memory.record_user(
                self.fx.review, self.fx.ref, **case,
                event=f"reset-bow-{region or 'frame'}", author="user", decision="unknown", previous=head,
            )
        questions = self.build([(self.fx.baseline, self.fx.candidate)])
        bow = [q for q in questions if q.tag == "bow"]
        self.assertTrue(bow)
        for q in bow:
            self.assertEqual(q.decision, "unknown")
            self.assertFalse(q.confirmed)
        decisions = decisions_by_frame_tag(questions)
        self.assertNotIn((self.fx.ref, "bow"), decisions)


if __name__ == "__main__":
    unittest.main()

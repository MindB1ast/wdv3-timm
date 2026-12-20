import unittest

from manager.comparative import compare
from manager.review_types import FeaturePair


def report(uid, labels, verdicts=None):
    params = {
        "width": 1024,
        "height": 1024,
        "steps": 10,
        "cfg_scale": 1,
        "seed": "42",
        "sampler_name": "er_sde",
        "scheduler": "simple",
    }
    job = {
        "id": uid,
        "seed": "42",
        "model": "test",
        "request": {"params": params, "prompt": ", ".join(labels)},
    }
    return {
        "event": uid,
        "version": 1,
        "image": 1,
        "scene": "scene",
        "agent_version": "test",
        "outcome": "success",
        "generation": {
            "trial": "",
            "job": job,
            "parts": [{"side": "positive", "text": t} for t in labels],
        },
        "checks": [
            {"index": i, "verdict": v, "evidence": "test"}
            for i, v in enumerate(verdicts or ["met"] * len(labels))
        ],
    }


class Comparative(unittest.TestCase):
    def test_negative_horde_must_match_exactly(self):
        a, b = report("a", ["sky"]), report("b", ["cloud"])
        for item, negative in ((a, "fog"), (b, "rain")):
            item["generation"]["job"]["request"]["prompt"] += "###"+negative
        with self.assertRaisesRegex(ValueError, "negative_prompt"):
            compare(a, b, [])

    def test_edit_and_loss(self):
        a = report("a", ["red", "shirt", "hat", "day", "park", "tree"])
        b = report(
            "b",
            ["red shirt", "cap", "park", "day", "bush"],
            ["met", "met", "partial", "met", "met"],
        )
        result = compare(
            a,
            b,
            [
                FeaturePair(feature="shirt", before=[0, 1], after=[0]),
                FeaturePair(feature="headwear", before=[2], after=[1]),
            ],
        )
        self.assertTrue(result["reordered"])
        self.assertEqual(
            {r["operation"] for r in result["rows"]},
            {"merge", "replace", "same", "remove", "add"},
        )
        self.assertEqual(
            [r["feature"] for r in result["rows"] if r["effect"] == "loss"], ["park"]
        )

    def test_ambiguous(self):
        a = report("a", ["pants", "pants", "red"])
        b = report("b", ["pants", "red"], ["missed", "uncertain"])
        data = compare(a, b, [])
        self.assertEqual(list(map(len, data["unmatched"])), [2, 1])
        self.assertEqual(data["rows"][0]["effect"], "unrated")
        for indices in [[-1], [0, 0], [3]]:
            with self.assertRaises(ValueError):
                compare(a, b, [FeaturePair(feature="x", before=indices, after=[0])])

    def test_conditions(self):
        a = report("a", ["shirt"])
        for field in ("seed", "model", "steps", "width", "scheduler"):
            b = report("b", ["red shirt"])
            job = b["generation"]["job"]
            target = job if field in job else job["request"]["params"]
            target[field] = "different"
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare(a, b, [])
        for change in [{"image": 2}, {"outcome": "partial"}, {"checks": []}]:
            with self.assertRaises(ValueError):
                compare(a, report("b", ["red shirt"]) | change, [])

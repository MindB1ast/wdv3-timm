import json
import sqlite3
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from audit.test_optimizer_data import png
from audit.test_optimizer_store import plan, versions
from manager import optimizer_data as data, optimizer_evaluation as evaluation
from manager.catalog import Catalog
from manager.optimizer_contract import ContractError, profile_digest
from manager.optimizer_store import OptimizerStore

VOCABULARY = b"name,category\nbow,0\nribbon,0\ncharacter,4\nsafe,9\n"


class ScoringTest(unittest.TestCase):
    def test_formula_missing_empty_unknown_and_macro_f1(self):
        labels = [
            {"id": "a/frame", "tags": ["bow", "ribbon", "unknown"]},
            {"id": "b/frame", "tags": ["bow"]},
            {"id": "c/frame", "tags": []},
            {"id": "d/frame", "tags": []},
        ]
        predictions = [
            {"id": "a/frame", "tags": [" bow ", "bow", "outside"]},
            {"id": "c/frame", "tags": ["ribbon"]},
            {"id": "d/frame", "tags": []},
        ]
        score = evaluation.score_complete(labels, predictions, {"bow", "ribbon"})
        eps = 1e-8
        p, r = (1 / (1 + eps)) / 4, (1 / (2 + eps)) / 4
        self.assertEqual((score["Precision"], score["Recall"], score["F1-score"]),
                         (p, r, 2 * p * r / (p + r + eps)))
        self.assertNotEqual(score["F1-score"], score["by_sample"]["a/frame"]["f1_score"] / 4)
        self.assertEqual([score[key] for key in ("TP", "FP", "FN")], [1, 1, 2])
        self.assertEqual(score["coverage"], 0.75)
        self.assertEqual(score["missing_ids"], ["b/frame"])
        self.assertEqual(score["by_tag"]["ribbon"]["FN"], 1)
        self.assertEqual(score["by_sample"]["d/frame"]["f1_score"], 0)
        self.assertEqual(score["out_of_vocabulary"], {
            "reference": {"a/frame": ["unknown"]}, "prediction": {"a/frame": ["outside"]},
        })
        for truth, preds in (([], []), (labels * 2, predictions), (labels, predictions * 2),
                             (labels, [{"id": "unknown", "tags": []}])):
            with self.assertRaises(ContractError):
                evaluation.score_complete(truth, preds, {"bow"})

    def test_partial_feedback_latest_human_and_owned_regions(self):
        scope = {"frame": "a", "region": "object", "owner": "person"}
        baseline = [dict(scope, tags=["ribbon"]), {"frame": "lost", "tags": ["bow"]}]
        candidate = [dict(scope, tags=["bow", "character"])]
        decisions = [
            dict(scope, tag="bow", source="user", order=1, decision="no"),
            dict(scope, tag="bow", source="user", order=2, decision="yes"),
            dict(scope, tag="bow", source="model", order=3, decision="no"),
            dict(scope, tag="ribbon", source="user", order=1, decision="yes"),
            dict(scope, tag="ribbon", source="user", order=2, decision="unclear"),
            dict(scope, owner="other", tag="character", source="user", order=1, decision="yes"),
        ]
        report = evaluation.partial_feedback(baseline, candidate, decisions)
        self.assertEqual([row["tag"] for row in report["better"]], ["bow"])
        self.assertEqual([row["tag"] for row in report["unknown"]], ["character", "ribbon"])
        self.assertEqual({row["frame"] for row in report["unprocessed"]}, {"lost", "a"})
        with self.assertRaises(ContractError):
            evaluation.partial_feedback(baseline, candidate, [
                *decisions, dict(scope, tag="bow", source="user", order=1, decision="yes"),
            ])


class ClosedEvaluationTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.catalog = Catalog(Path(work.name))
        self.store = OptimizerStore(self.catalog)
        self.evaluator = evaluation.OptimizerEvaluator(self.catalog)
        pilot = [png(index) for index in range(4)]
        self.enterContext(patch.object(data, "REVEALED_PILOT_IMAGE_SHA256",
                                       frozenset(sha256(raw).hexdigest() for raw in pilot)))
        data.OptimizerData(self.catalog).register_pilot_pixels(pilot)

    def prepare(self, *, incomplete=False, regressions=None, min_coverage=1.0, min_samples=2):
        self.images, self.labels = {}, {}
        vocab_hash = sha256(VOCABULARY).hexdigest()
        frames = []
        for index in range(4):
            key = f"{index}/image.png"
            self.images[key] = png(index + 10)
            self.labels[key] = json.dumps({
                "tags": ["bow", "ribbon"],
                "regions": None if index == 0 else [{"id": "verified-anchor", "tags": ["ribbon"]}],
            }).encode()
            frames.append({
                "id": key, "image_sha256": sha256(self.images[key]).hexdigest(),
                "label_status": "unverified" if incomplete else "verified",
                "label_sha256": sha256(self.labels[key]).hexdigest(),
            })
            # One distinct caption digest per independent frame.
            self.labels[key] += b" " * index
            frames[-1]["label_sha256"] = sha256(self.labels[key]).hexdigest()
        snapshot = {"schema_version": 1, "vocabulary_sha256": vocab_hash, "frames": frames}
        split_id = data.OptimizerData(self.catalog).seal_split(snapshot, load_image=self.images.__getitem__)
        self.plan = plan()
        self.plan["profile"]["tagger"]["labels_sha256"] = vocab_hash
        self.plan["metric"].update(
            metric="Recall", direction="maximize", min_improvement=0.1, min_samples=min_samples,
            min_coverage=min_coverage, allowed_regressions=regressions or {},
        )
        with self.catalog.open() as db:
            self.plan["snapshot"] = data.search_snapshot(db, split_id)
        run = self.store.create_run(self.plan, split_id=split_id, versions=versions())
        self.access = data.AccessContext("evaluation", split_id, run["id"])
        self.changes = [{"op": "set_full_threshold", "category": "general", "value": 0.42}]
        self.attempt = self.store.reserve_attempt(run["id"], self.changes)["attempt"]["id"]
        self.store.update_attempt(self.attempt, state="completed")

    def evaluate(self, predictor, vocabulary=VOCABULARY):
        return self.evaluator.evaluate(
            self.access, load_image=self.images.__getitem__, load_label=self.labels.__getitem__,
            vocabulary_bytes=vocabulary, predict=predictor,
        )

    def predictor(self, profile, selection, load_image, expected):
        self.calls.append((profile, selection))
        self.assertEqual(expected, versions())
        self.assertEqual(set(selection[0]), {"id", "image_sha256"})
        for item in selection:
            self.assertEqual(sha256(load_image(item["id"])).hexdigest(), item["image_sha256"])
        candidate = profile["full"]["gen_threshold"] == 0.42
        return {
            "profile_digest": profile_digest(profile), "versions": expected,
            "frames": [
                dict(item, complete=True, tags=["bow", "ribbon", "character"] if candidate else ["bow"],
                     regions=[{"id": "verified-anchor", "tags": ["ribbon"]}])
                for item in selection
            ],
        }

    def test_pin_one_shot_same_input_both_bases_and_saved_report(self):
        self.prepare()
        self.calls = []
        with self.assertRaises(data.AccessDenied):
            self.evaluate(self.predictor)
        active = self.store.reserve_attempt(
            self.access.run_id, [{"op": "set_full_threshold", "category": "general", "value": 0.43}]
        )["attempt"]
        with self.assertRaises(data.AccessDenied):
            self.evaluator.pin_final(self.access, self.attempt)
        self.store.update_attempt(active["id"], state="failed")
        self.evaluator.pin_final(self.access, self.attempt)
        for _ in range(2):
            with self.assertRaises(data.AccessDenied):
                self.store.reserve_attempt(self.access.run_id, self.changes)
        with self.assertRaises(data.AccessDenied):
            self.store.update_attempt(self.attempt, state="running")
        with self.assertRaises(data.AccessDenied):
            self.evaluator.pin_final(self.access, self.attempt)
        with self.assertRaises(ContractError):
            self.evaluate(self.predictor, b"wrong dictionary")
        report = self.evaluate(self.predictor)
        self.assertTrue(report["eligible"])
        self.assertEqual(self.evaluator.report(self.access), report)
        self.assertEqual(len(self.calls), 3)
        self.assertTrue(all(selection == self.calls[0][1] for _, selection in self.calls))
        full, regional, candidate = [profile for profile, _ in self.calls]
        self.assertFalse(any(row["enabled"] for row in full["detectors"]))
        self.assertTrue(any(row["enabled"] for row in regional["detectors"]))
        self.assertEqual(candidate["full"]["gen_threshold"], 0.42)
        self.assertEqual(report["regional"]["candidate"]["status"], "measured")
        self.assertEqual(report["scores"]["candidate"]["FP"], 2)
        with self.assertRaises(data.AccessDenied):
            self.evaluate(self.predictor)
        with self.assertRaises(sqlite3.IntegrityError), self.catalog.open(True) as db:
            db.execute("UPDATE optimizer_evaluation_finals SET body='{}'")
        other = data.AccessContext("evaluation", self.access.split_id, "foreign-run")
        with self.assertRaises(data.AccessDenied):
            self.evaluator.report(other)

    def test_regression_and_missing_predictions_are_visible(self):
        self.prepare(regressions={"Precision": 0})
        self.calls = []
        self.evaluator.pin_final(self.access, self.attempt)

        def partial(profile, frames, load_image, expected):
            result = self.predictor(profile, frames, load_image, expected)
            if profile["full"]["gen_threshold"] == 0.42:
                # Incomplete predictions are treated as empty, even when they
                # carry a partial tag list.
                result["frames"][0]["complete"] = False
            return result

        report = self.evaluate(partial)
        self.assertFalse(report["eligible"])
        self.assertIn("coverage", [reason["kind"] for reason in report["reasons"]])
        self.assertIn("regression", [reason["kind"] for reason in report["reasons"]])
        candidate = report["scores"]["candidate"]
        self.assertEqual((candidate["TP"], candidate["FN"], candidate["coverage"]), (2, 2, 0.5))

    def test_returned_profile_or_image_cannot_be_substituted(self):
        self.prepare()
        self.calls = []
        self.evaluator.pin_final(self.access, self.attempt)

        def substitute(profile, frames, load_image, expected):
            result = self.predictor(profile, frames, load_image, expected)
            result["profile_digest"] = "0" * 64
            return result

        report = self.evaluate(substitute)
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["eligible"])
        with self.assertRaises(data.AccessDenied):
            self.evaluate(self.predictor)
        expected = [{"id": "frame", "image_sha256": "a" * 64}]
        profile = self.plan["profile"]
        for rows in (expected * 2, [{"id": "frame", "image_sha256": "b" * 64}]):
            with self.assertRaises(ContractError):
                evaluation._execution_rows({
                    "profile_digest": profile_digest(profile), "versions": versions(), "frames": rows,
                }, profile, expected, versions())

    def test_incomplete_labels_never_run_predictor_and_absent_regions_are_unmeasured(self):
        self.prepare(incomplete=True)
        self.calls = []
        self.evaluator.pin_final(self.access, self.attempt)
        report = self.evaluate(self.predictor)
        self.assertEqual(report["status"], "research_only")
        self.assertFalse(report["eligible"])
        self.assertEqual(self.calls, [])
        self.assertEqual(evaluation._score_regions(
            [{"id": "image", "tags": ["bow"], "regions": None}],
            {"image": {"regions": [{"id": "region", "tags": ["bow"]}]}},
            {"bow"},
        )["status"], "unmeasured")

    def test_independent_minimum_is_required_even_with_improvement(self):
        self.prepare(min_samples=3)
        self.calls = []
        self.evaluator.pin_final(self.access, self.attempt)
        report = self.evaluate(self.predictor)
        self.assertEqual(report["independent_groups"], 2)
        self.assertEqual(report["reasons"], [{"kind": "insufficient_independent_groups"}])
        self.assertFalse(report["eligible"])

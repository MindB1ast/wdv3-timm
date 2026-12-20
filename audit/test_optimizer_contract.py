import copy
import unittest

from manager.optimizer_contract import (
    ContractError,
    apply_changes,
    canonical,
    digest,
    plan_digest,
    profile_digest,
    repeat_key,
    snapshot_digest,
    validate_bounds,
    validate_budget,
    validate_candidate,
    validate_hypothesis,
    validate_metric,
    validate_plan,
    validate_profile,
    validate_snapshot,
    validate_versions,
)

HASH_A = "a" * 64
HASH_B = "b" * 64


def raw_profile():
    return {
        "schema_version": 1,
        "name": "base",
        "description": "Базовый профиль для тестов",
        "tagger": {
            "model": "wd-eva02-large-tagger-v3",
            "weights_sha256": HASH_A,
            "labels_sha256": HASH_B,
            "preprocess": {"input_size": 448},
        },
        "full": {
            "gen_threshold": 0.35,
            "char_threshold": 0.75,
            "remove_tags": ["lowres"],
        },
        "detectors": [
            {
                "name": "bow_yolo",
                "kind": "yolo",
                "model_path": "models/yolo/bow.pt",
                "model_sha256": HASH_A,
                "confidence": 0.25,
                "classes": [0],
                "rules": {
                    "remove_tags_from_region": ["wide shot"],
                    "add_tags_to_region": {"bow": 1.0},
                    "region_gen_threshold": 0.35,
                },
                "wd_view": {
                    "padding_unit": "px",
                    "padding_value": 8,
                    "background_rgb": [255, 255, 255],
                },
            },
            {
                "name": "ribbon_sam",
                "kind": "sam",
                "prompt": "ribbon",
                "confidence": 0.5,
                "mask_threshold": 0.5,
                "min_mask_area_px": 4,
                "max_regions": 16,
                "rules": {"region_char_threshold": 0.8},
                "view": {
                    "mode": "bbox",
                    "edge_policy": "redistribute",
                    "padding_unit": "percent",
                    "padding_value": 5,
                    "background_rgb": [255, 255, 255],
                },
            },
        ],
    }


def raw_snapshot():
    return {
        "schema_version": 1,
        "name": "fixture",
        "vocabulary_sha256": HASH_B,
        "frames": [
            {
                "id": "group1/frame01",
                "image_sha256": HASH_A,
                "label_status": "verified",
                "label_sha256": HASH_B,
                "evidence": {"model": HASH_A},
                "width": 640,
                "height": 480,
            },
            {
                "id": "group2/frame02",
                "image_sha256": HASH_B,
                "label_status": "none",
            },
        ],
    }


def raw_bounds():
    return {
        "schema_version": 1,
        "operations": [
            "set_full_threshold",
            "set_region_threshold",
            "set_rule_tags",
            "set_padding",
            "set_view_mode",
            "set_confidence",
            "set_classes",
            "set_sam_query",
            "set_enabled",
        ],
        "detectors": ["bow_yolo", "ribbon_sam"],
        "fields": [
            "remove_tags_from_region",
            "add_tags_to_region",
            "remove_tags_from_region_regex",
        ],
        "classes": [0, 1],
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


def raw_metric():
    return {
        "schema_version": 1,
        "metric": "F1-score",
        "direction": "maximize",
        "epsilon": 1e-8,
        "policy_version": "complete-labels-epsilon-v1",
        "min_coverage": 1.0,
        "min_samples": 2,
        "min_improvement": 0.01,
        "allowed_regressions": {"F1-score": 0.0},
    }


def raw_budget():
    return {
        "schema_version": 1,
        "max_candidates": 8,
        "max_attempts": 12,
        "max_seconds": 600,
        "max_cost": 0.0,
    }


def raw_hypothesis():
    return {
        "schema_version": 1,
        "problem": "Пропуски бантов в областях",
        "change": "Снизить региональный порог общих тегов",
        "targets": {"detectors": ["bow_yolo"], "tags": ["bow"]},
        "expected_effect": "Рост Recall при допустимом Precision",
        "origin": {"source": "user", "version": "1", "ref": "pilot"},
        "changes": [
            {
                "op": "set_region_threshold",
                "detector": "bow_yolo",
                "category": "general",
                "value": 0.3,
            }
        ],
    }


def raw_plan():
    return {
        "schema_version": 1,
        "profile": raw_profile(),
        "snapshot": raw_snapshot(),
        "hypothesis": raw_hypothesis(),
        "bounds": raw_bounds(),
        "metric": raw_metric(),
        "budget": raw_budget(),
    }


def raw_versions():
    return {
        "models": {"wd": HASH_A, "bow_yolo": HASH_A},
        "rules": HASH_B,
        "code": "git:abc123",
        "metric_policy": "complete-labels-epsilon-v1",
    }


class ContractTest(unittest.TestCase):
    def test_valid_plan_normalises_without_mutation(self):
        plan = raw_plan()
        original = copy.deepcopy(plan)
        result = validate_plan(plan)
        self.assertEqual(plan, original)
        self.assertEqual(
            result["profile"]["detectors"][0]["rules"]["remove_tags_from_region"],
            ["wide_shot"],
        )
        self.assertEqual(result["hypothesis"]["changes"][0]["value"], 0.3)
        self.assertEqual(result["bounds"]["ranges"]["threshold"], {"min": 0.05, "max": 0.95})
        self.assertEqual(validate_plan(result), result)
        self.assertEqual(plan_digest(plan), plan_digest(copy.deepcopy(plan)))

        reordered = {
            key: plan[key]
            for key in ("budget", "metric", "bounds", "hypothesis", "snapshot", "profile", "schema_version")
        }
        self.assertEqual(plan_digest(plan), plan_digest(reordered))
        self.assertEqual(canonical(result["budget"]), canonical(validate_budget(plan["budget"])))
        self.assertEqual(
            digest(validate_profile(plan["profile"])), profile_digest(plan["profile"])
        )
        self.assertEqual(
            digest(validate_snapshot(plan["snapshot"])),
            snapshot_digest(plan["snapshot"]),
        )

    def test_incomplete_policy_refused(self):
        for key in raw_plan():
            with self.subTest(top_level=key):
                plan = raw_plan()
                del plan[key]
                with self.assertRaisesRegex(ContractError, "неполное описание"):
                    validate_plan(plan)

        cases = [
            ("profile", lambda p: p["profile"]["full"].pop("gen_threshold")),
            ("profile", lambda p: p["profile"]["tagger"].pop("model")),
            ("profile", lambda p: p["profile"]["detectors"][0].pop("confidence")),
            ("profile", lambda p: p["profile"]["detectors"][1].pop("prompt")),
            ("snapshot", lambda p: p["snapshot"]["frames"][0].pop("image_sha256")),
            ("snapshot", lambda p: p["snapshot"].update(frames=[])),
            ("bounds", lambda p: p["bounds"].pop("operations")),
            ("bounds", lambda p: p["bounds"]["ranges"].pop("threshold")),
            ("bounds", lambda p: p["bounds"]["ranges"]["threshold"].pop("max")),
            ("metric", lambda p: p["metric"].pop("min_coverage")),
            ("metric", lambda p: p["metric"].pop("policy_version")),
            ("budget", lambda p: p["budget"].pop("max_cost")),
            ("hypothesis", lambda p: p["hypothesis"].pop("expected_effect")),
            ("hypothesis", lambda p: p["hypothesis"].pop("problem")),
            ("hypothesis", lambda p: p["hypothesis"].pop("targets")),
        ]
        for section, mutate in cases:
            with self.subTest(section=section):
                plan = raw_plan()
                mutate(plan)
                with self.assertRaises(ContractError):
                    validate_plan(plan)

        with self.assertRaisesRegex(ContractError, "schema_version"):
            validate_budget({**raw_budget(), "schema_version": 2})
        with self.assertRaisesRegex(ContractError, "неизвестные поля"):
            validate_metric({**raw_metric(), "extra": 1})

    def test_unknown_operation_refused(self):
        with self.assertRaisesRegex(ContractError, "неизвестная операция"):
            validate_candidate([{"op": "run_python", "value": 1}], raw_bounds())
        with self.assertRaisesRegex(ContractError, "неизвестное поле правил"):
            validate_candidate(
                [{"op": "set_rule_tags", "detector": "bow_yolo", "field": "magic", "value": []}],
                raw_bounds(),
            )
        with self.assertRaisesRegex(ContractError, "не разрешена границами"):
            bounds = raw_bounds()
            bounds["operations"].remove("set_confidence")
            validate_candidate(
                [{"op": "set_confidence", "detector": "bow_yolo", "value": 0.3}],
                bounds,
            )
        with self.assertRaisesRegex(ContractError, "не разрешён границами"):
            validate_candidate(
                [{"op": "set_confidence", "detector": "unknown", "value": 0.3}],
                raw_bounds(),
            )
        with self.assertRaisesRegex(ContractError, "не разрешено границами"):
            validate_candidate(
                [{"op": "set_rule_tags", "detector": "bow_yolo", "field": "allowed_tags", "value": ["bow"]}],
                raw_bounds(),
            )
        with self.assertRaisesRegex(ContractError, "отсутствует в профиле"):
            validate_candidate(
                [{"op": "set_confidence", "detector": "other", "value": 0.3}],
                {**raw_bounds(), "detectors": ["bow_yolo", "other"]},
                raw_profile(),
            )
        with self.assertRaisesRegex(ContractError, "запрос SAM применим только"):
            validate_candidate(
                [{"op": "set_sam_query", "detector": "bow_yolo", "prompt": "bow"}],
                raw_bounds(),
                raw_profile(),
            )
        with self.assertRaisesRegex(ContractError, "wd_view применим только"):
            validate_candidate(
                [{"op": "set_padding", "detector": "ribbon_sam", "view": "wd_view", "unit": "px", "value": 4}],
                raw_bounds(),
                raw_profile(),
            )

        hypothesis = raw_hypothesis()
        hypothesis["changes"] = [{"op": "unknown_operation"}]
        with self.assertRaisesRegex(ContractError, "неизвестная операция"):
            validate_hypothesis(hypothesis, raw_bounds(), raw_profile())

    def test_out_of_range_refused(self):
        operations = [
            ({"op": "set_full_threshold", "category": "general", "value": 1.2}, "вне диапазона"),
            ({"op": "set_full_threshold", "category": "general", "value": 0.01}, "вне диапазона"),
            ({"op": "set_region_threshold", "detector": "bow_yolo", "category": "general", "value": -0.1}, "вне диапазона"),
            ({"op": "set_confidence", "detector": "bow_yolo", "value": 1.5}, "вне диапазона"),
            ({"op": "set_padding", "detector": "bow_yolo", "view": "wd_view", "unit": "px", "value": -1}, "вне диапазона"),
            ({"op": "set_padding", "detector": "ribbon_sam", "view": "view", "unit": "percent", "value": 75}, "вне диапазона"),
            ({"op": "set_padding", "detector": "bow_yolo", "view": "wd_view", "unit": "fraction", "value": 0.1}, "единица"),
            ({"op": "set_sam_query", "detector": "ribbon_sam", "min_mask_area_px": 0}, "вне диапазона"),
            ({"op": "set_sam_query", "detector": "ribbon_sam", "max_regions": 64}, "вне диапазона"),
            ({"op": "set_classes", "detector": "bow_yolo", "value": [5]}, "не разрешены"),
        ]
        for op, message in operations:
            with self.subTest(op=op):
                with self.assertRaisesRegex(ContractError, message):
                    validate_candidate([op], raw_bounds(), raw_profile())

        # wd_view accepts percent because it always redistributes edges.
        self.assertEqual(
            validate_candidate(
                [{"op": "set_padding", "detector": "bow_yolo", "view": "wd_view", "unit": "percent", "value": 10}],
                raw_bounds(),
                raw_profile(),
            )[0]["value"],
            10.0,
        )
        with self.assertRaisesRegex(ContractError, "единица"):
            validate_profile(
                {
                    **raw_profile(),
                    "detectors": [
                        {
                            **raw_profile()["detectors"][1],
                            "view": {
                                "mode": "mask",
                                "edge_policy": "redistribute",
                                "padding_unit": "fraction",
                                "padding_value": 0.1,
                            },
                        }
                    ],
                }
            )

        bounds = raw_bounds()
        bounds["ranges"]["threshold"] = {"min": 0.8, "max": 0.2}
        with self.assertRaisesRegex(ContractError, "нижняя граница больше верхней"):
            validate_bounds(bounds)
        bounds = raw_bounds()
        bounds["ranges"]["confidence"] = {"min": 0, "max": 1.5}
        with self.assertRaisesRegex(ContractError, "вне допустимого"):
            validate_bounds(bounds)
        bounds = raw_bounds()
        bounds["ranges"]["min_mask_area_px"] = {"min": 1.5, "max": 10}
        with self.assertRaises(ContractError):
            validate_bounds(bounds)

        metric = raw_metric()
        metric["epsilon"] = 0.0
        with self.assertRaisesRegex(ContractError, "epsilon"):
            validate_metric(metric)
        metric = raw_metric()
        metric["policy_version"] = "other"
        with self.assertRaisesRegex(ContractError, "policy_version"):
            validate_metric(metric)
        metric = raw_metric()
        metric["direction"] = "minimize"
        with self.assertRaisesRegex(ContractError, "direction"):
            validate_metric(metric)
        metric = raw_metric()
        metric["metric"] = "accuracy"
        with self.assertRaisesRegex(ContractError, "неизвестная метрика"):
            validate_metric(metric)
        metric = raw_metric()
        metric["min_coverage"] = 0
        with self.assertRaisesRegex(ContractError, "min_coverage"):
            validate_metric(metric)
        metric = raw_metric()
        metric["allowed_regressions"] = {"magic": 0}
        with self.assertRaisesRegex(ContractError, "неизвестная метрика"):
            validate_metric(metric)

        for field, value in (
            ("max_candidates", 0),
            ("max_attempts", 0),
            ("max_seconds", 0),
            ("max_cost", -1),
            ("max_candidates", True),
            ("max_seconds", float("nan")),
        ):
            with self.subTest(budget=field, value=value):
                budget = raw_budget()
                budget[field] = value
                with self.assertRaises(ContractError):
                    validate_budget(budget)

        snapshot = raw_snapshot()
        snapshot["frames"][0]["id"] = "../escape"
        with self.assertRaisesRegex(ContractError, "относительным"):
            validate_snapshot(snapshot)
        snapshot = raw_snapshot()
        snapshot["frames"][1]["id"] = "group1/frame01"
        with self.assertRaisesRegex(ContractError, "повторяющийся"):
            validate_snapshot(snapshot)
        snapshot = raw_snapshot()
        snapshot["frames"][0]["image_sha256"] = "not-a-hash"
        with self.assertRaisesRegex(ContractError, "SHA-256"):
            validate_snapshot(snapshot)
        snapshot = raw_snapshot()
        snapshot["frames"][1]["label_sha256"] = HASH_A
        with self.assertRaisesRegex(ContractError, "label_status=none"):
            validate_snapshot(snapshot)
        snapshot = raw_snapshot()
        snapshot["frames"][0]["label_status"] = "unknown"
        with self.assertRaisesRegex(ContractError, "label_status"):
            validate_snapshot(snapshot)

        profile = raw_profile()
        profile["detectors"][0]["name"] = "ribbon_sam"
        with self.assertRaisesRegex(ContractError, "повторяющееся имя"):
            validate_profile(profile)
        profile = raw_profile()
        profile["detectors"][0]["kind"] = "magic"
        with self.assertRaisesRegex(ContractError, "неизвестный тип"):
            validate_profile(profile)
        profile = raw_profile()
        profile["full"]["gen_threshold"] = float("inf")
        with self.assertRaisesRegex(ContractError, "конечным"):
            validate_profile(profile)

        plan = raw_plan()
        plan["bounds"]["detectors"] = ["unknown"]
        with self.assertRaisesRegex(ContractError, "отсутствуют в профиле"):
            validate_plan(plan)
        plan = raw_plan()
        plan["hypothesis"]["targets"] = {"detectors": [], "tags": []}
        with self.assertRaisesRegex(ContractError, "затронутые"):
            validate_plan(plan)

    def test_apply_changes_and_repeat_key(self):
        profile = raw_profile()
        bounds = raw_bounds()
        changes = validate_candidate(
            [
                {"op": "set_full_threshold", "category": "general", "value": 0.4},
                {"op": "set_region_threshold", "detector": "bow_yolo", "category": "character", "value": 0.7},
                {
                    "op": "set_rule_tags",
                    "detector": "bow_yolo",
                    "field": "add_tags_to_region",
                    "value": {"ribbon": 0.9},
                },
                {"op": "set_padding", "detector": "bow_yolo", "view": "wd_view", "unit": "px", "value": 12},
                {"op": "set_padding", "detector": "ribbon_sam", "view": "view", "unit": "percent", "value": 8},
                {"op": "set_view_mode", "detector": "ribbon_sam", "mode": "mask"},
                {"op": "set_classes", "detector": "bow_yolo", "value": [1]},
                {"op": "set_enabled", "detector": "ribbon_sam", "enabled": False},
            ],
            bounds,
            profile,
        )
        updated = apply_changes(profile, changes)
        self.assertEqual(updated["full"]["gen_threshold"], 0.4)
        self.assertEqual(updated["detectors"][0]["rules"]["region_char_threshold"], 0.7)
        self.assertEqual(updated["detectors"][0]["rules"]["add_tags_to_region"], {"ribbon": 0.9})
        self.assertEqual(updated["detectors"][0]["wd_view"]["padding_value"], 12.0)
        self.assertEqual(updated["detectors"][0]["classes"], [1])
        self.assertEqual(updated["detectors"][1]["view"]["mode"], "mask")
        self.assertEqual(updated["detectors"][1]["view"]["padding_value"], 8.0)
        self.assertFalse(updated["detectors"][1]["enabled"])
        self.assertEqual(profile, raw_profile())
        self.assertNotEqual(profile_digest(profile), profile_digest(updated))

        base = repeat_key(raw_profile(), raw_snapshot(), raw_versions())
        self.assertEqual(base, repeat_key(raw_profile(), raw_snapshot(), raw_versions()))
        self.assertNotEqual(base, repeat_key(updated, raw_snapshot(), raw_versions()))
        self.assertEqual(
            base, repeat_key(profile_digest(raw_profile()), snapshot_digest(raw_snapshot()), raw_versions())
        )

        other_snapshot = raw_snapshot()
        other_snapshot["frames"][0]["label_sha256"] = HASH_A
        self.assertNotEqual(base, repeat_key(raw_profile(), other_snapshot, raw_versions()))
        for name in ("models", "rules", "code", "metric_policy"):
            with self.subTest(version=name):
                versions = raw_versions()
                versions[name] = "changed"
                with self.assertRaises(ContractError):
                    validate_versions({k: v for k, v in versions.items() if k != name})
                self.assertNotEqual(base, repeat_key(raw_profile(), raw_snapshot(), versions))
        versions = raw_versions()
        versions["models"]["wd"] = HASH_B
        self.assertNotEqual(base, repeat_key(raw_profile(), raw_snapshot(), versions))

        with self.assertRaisesRegex(ContractError, "SHA-256"):
            repeat_key("bad-profile", raw_snapshot(), raw_versions())


if __name__ == "__main__":
    unittest.main()

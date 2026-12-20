import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from manager.dot_research_protocol import (
    ProtocolError,
    DecisionPolicy,
    parse_response,
)

HASH_A = "a" * 64
HASH_B = "b" * 64
SNAP = "c" * 64


def raw_profile():
    return {
        "schema_version": 1,
        "name": "base",
        "description": "fixture",
        "tagger": {
            "model": "wd-eva02-large-tagger-v3",
            "weights_sha256": HASH_A,
            "labels_sha256": HASH_B,
            "preprocess": {"input_size": 448},
        },
        "full": {"gen_threshold": 0.35, "char_threshold": 0.75, "remove_tags": ["lowres"]},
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


def raw_bounds(operations=None):
    return {
        "schema_version": 1,
        "operations": operations or [
            "set_full_threshold",
            "set_region_threshold",
            "set_rule_tags",
            "set_enabled",
        ],
        "detectors": ["bow_yolo", "ribbon_sam"],
        "fields": ["remove_tags_from_region", "add_tags_to_region"],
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


def policy(**overrides):
    data = {
        "cycle_ref": "cycle-fixture-1",
        "bounds": raw_bounds(),
        "baseline_profile": raw_profile(),
        "inspect_refs": {"ref-frame-1": "frame", "ref-cov-1": "coverage"},
        "control_refs": {"ctrl-baseline"},
        "known_refs": {"ref-frame-1", "ref-cov-1", "ctrl-baseline", "result-1"},
    }
    data.update(overrides)
    return DecisionPolicy.from_mapping(data)


def envelope(action, payload, **overrides):
    doc = {
        "schema_version": 1,
        "cycle_ref": "cycle-fixture-1",
        "turn": 2,
        "snapshot_digest": SNAP,
        "action": action,
        "reason": "fixture reason",
        action: payload,
    }
    doc.update(overrides)
    return doc


def propose_payload(candidates=None):
    if candidates is None:
        candidates = [
            {
                "name": "cand-a",
                "changes": [
                    {"op": "set_region_threshold", "detector": "bow_yolo", "category": "general", "value": 0.3}
                ],
            },
            {
                "name": "cand-b",
                "changes": [
                    {"op": "set_full_threshold", "category": "general", "value": 0.4}
                ],
            },
        ]
    return {
        "hypothesis": "lower region threshold improves recall",
        "control_ref": "ctrl-baseline",
        "expected_effect": "recall up",
        "candidates": candidates,
    }


class ProtocolValidTest(unittest.TestCase):
    def test_valid_inspect(self):
        doc = envelope("inspect", {"ref": "ref-frame-1", "kind": "frame", "page": 1, "limit": 10})
        out = parse_response(json.dumps(doc), policy=policy(), expected_turn=2, expected_snapshot_digest=SNAP)
        self.assertEqual(out.action, "inspect")
        self.assertEqual(out.payload["ref"], "ref-frame-1")
        self.assertEqual(out.candidate_digests, ())

    def test_valid_propose_with_digests(self):
        doc = envelope("propose", propose_payload())
        out = parse_response(json.dumps(doc), policy=policy(), expected_turn=2, expected_snapshot_digest=SNAP)
        self.assertEqual(len(out.candidate_digests), 2)
        self.assertEqual(len(set(out.candidate_digests)), 2)
        self.assertEqual(out.payload["candidates"][0]["changes"][0]["value"], 0.3)

    def test_valid_finish(self):
        doc = envelope(
            "finish",
            {
                "conclusion": "done",
                "grounds": [{"ref": "result-1", "note": "covered"}, "ref-cov-1"],
                "unknowns": ["face-only subset"],
            },
        )
        out = parse_response(json.dumps(doc), policy=policy(), expected_turn=2, expected_snapshot_digest=SNAP)
        self.assertEqual(out.payload["grounds"][1], {"ref": "ref-cov-1", "note": ""})


class ProtocolRejectTest(unittest.TestCase):
    def assertRejected(self, raw, pol=None):
        with self.assertRaises(ProtocolError):
            parse_response(raw, policy=pol or policy(), expected_turn=2, expected_snapshot_digest=SNAP)

    def test_wrong_version_and_binding(self):
        good = envelope("inspect", {"ref": "ref-frame-1", "kind": "frame", "page": 1, "limit": 10})
        for mutate in (
            {"schema_version": 2},
            {"schema_version": "1"},
            {"schema_version": True},
            {"cycle_ref": "other-cycle"},
            {"turn": 3},
            {"turn": "2"},
            {"turn": True},
            {"snapshot_digest": "d" * 64},
            {"snapshot_digest": "ZZZ"},
        ):
            doc = copy.deepcopy(good)
            doc.update(mutate)
            self.assertRejected(json.dumps(doc))

    def test_action_payload_mismatch_and_extras(self):
        doc = envelope("propose", {"ref": "ref-frame-1", "kind": "frame", "page": 1, "limit": 10})
        self.assertRejected(json.dumps(doc))  # payload key inspect != action propose
        doc = envelope("inspect", {"ref": "ref-frame-1", "kind": "frame", "page": 1, "limit": 10})
        doc["finish"] = {"conclusion": "x", "grounds": ["ref-cov-1"], "unknowns": []}
        self.assertRejected(json.dumps(doc))  # second payload
        doc = envelope("inspect", {"ref": "ref-frame-1", "kind": "frame", "page": 1, "limit": 10, "path": "../x"})
        self.assertRejected(json.dumps(doc))  # unknown payload field (authority/path smuggling)
        doc = envelope("inspect", {"ref": "ref-frame-1", "kind": "frame", "page": 1, "limit": 10})
        doc["execute"] = {"command": "run"}
        self.assertRejected(json.dumps(doc))  # unknown envelope field

    def test_duplicate_keys_and_nonfinite(self):
        raw = (
            '{"schema_version":1,"schema_version":1,"cycle_ref":"cycle-fixture-1","turn":2,'
            '"snapshot_digest":"' + SNAP + '","action":"inspect","reason":"r",'
            '"inspect":{"ref":"ref-frame-1","kind":"frame","page":1,"limit":10}}'
        )
        self.assertRejected(raw)
        doc = envelope("propose", propose_payload())
        text = json.dumps(doc).replace("0.3", "NaN")
        self.assertRejected(text)
        text = json.dumps(doc).replace("0.3", "1e999")
        self.assertRejected(text)
        text = json.dumps(doc).replace("0.3", "Infinity")
        self.assertRejected(text)

    def test_inspect_rejections(self):
        base = {"ref": "ref-frame-1", "kind": "frame", "page": 1, "limit": 10}
        for payload in (
            {**base, "ref": "unknown-ref"},
            {**base, "kind": "coverage"},  # kind mismatch for this ref
            {**base, "kind": "bogus"},
            {**base, "page": 0},
            {**base, "page": True},
            {**base, "limit": 0},
            {**base, "limit": 51},  # over policy max 50
            {**base, "limit": "10"},
        ):
            self.assertRejected(json.dumps(envelope("inspect", payload)))

    def test_propose_rejections(self):
        cases = []
        p = propose_payload()
        p["control_ref"] = "ctrl-unknown"
        cases.append(p)
        p = propose_payload([{"name": "x", "changes": [{"op": "run_python", "value": 1}]}])
        cases.append(p)  # unknown operation (authority escalation)
        p = propose_payload(
            [
                {"name": "ok", "changes": [{"op": "set_region_threshold", "detector": "bow_yolo", "category": "general", "value": 0.3}]},
                {"name": "bad", "changes": [{"op": "set_region_threshold", "detector": "bow_yolo", "category": "general", "value": "0.3"}]},
            ]
        )
        cases.append(p)  # mixed valid + invalid -> whole response rejected
        p = propose_payload(
            [
                {"name": "dup", "changes": [{"op": "set_region_threshold", "detector": "bow_yolo", "category": "general", "value": 0.3}]},
                {"name": "dup", "changes": [{"op": "set_full_threshold", "category": "general", "value": 0.4}]},
            ]
        )
        cases.append(p)  # duplicate names
        p = propose_payload(
            [
                {"name": "a", "changes": [{"op": "set_region_threshold", "detector": "bow_yolo", "category": "general", "value": 0.3}]},
                {"name": "b", "changes": [{"op": "set_region_threshold", "detector": "bow_yolo", "category": "general", "value": 0.3}]},
            ]
        )
        cases.append(p)  # duplicate resulting profile
        p = propose_payload([{"name": "x", "changes": [], "extra": 1}])
        cases.append(p)  # unknown candidate field (+ empty changes)
        p = propose_payload([{"name": "x", "changes": [{"op": "set_region_threshold", "detector": "bow_yolo", "category": "general", "value": True}]}])
        cases.append(p)  # bool where number expected
        p = propose_payload([{"name": "x", "changes": [{"op": "set_region_threshold", "detector": "bow_yolo", "category": "general", "value": 2.0}]}])
        cases.append(p)  # outside bounds range
        for payload in cases:
            self.assertRejected(json.dumps(envelope("propose", payload)))
        # op allowed by contract but NOT by this policy's bounds subset
        pol = policy(bounds=raw_bounds(operations=["set_enabled"]))
        self.assertRejected(json.dumps(envelope("propose", propose_payload())), pol=pol)

    def test_finish_rejections(self):
        for payload in (
            {"conclusion": "done", "grounds": [], "unknowns": []},
            {"conclusion": "done", "grounds": ["unknown-ref"], "unknowns": []},
            {"conclusion": "done", "grounds": [{"ref": "result-1", "path": "../x"}], "unknowns": []},
            {"conclusion": "done", "grounds": [{"ref": "result-1"}], "unknowns": [123]},
            {"conclusion": "", "grounds": ["result-1"], "unknowns": []},
        ):
            self.assertRejected(json.dumps(envelope("finish", payload)))

    def test_size_and_shape(self):
        doc = envelope("inspect", {"ref": "ref-frame-1", "kind": "frame", "page": 1, "limit": 10})
        pol = policy(max_response_bytes=100)
        self.assertRejected(json.dumps(doc), pol=pol)
        self.assertRejected("[1,2,3]")
        self.assertRejected("not json")
        self.assertRejected(b"\xff\xfe{}")

    def test_deep_nesting_and_surrogates_unified(self):
        deep = "[" * 5000 + "]" * 5000
        self.assertRejected(deep)
        doc = envelope("inspect", {"ref": "ref-frame-1", "kind": "frame", "page": 1, "limit": 10})
        doc["reason"] = "bad \ud800 surrogate"
        self.assertRejected(json.dumps(doc))
        # Deeply nested candidate changes: ProtocolError, not RecursionError.
        deep_changes = []
        cur = deep_changes
        for _ in range(2000):
            nxt = []
            cur.append(nxt)
            cur = nxt
        payload = propose_payload([{"name": "x", "changes": deep_changes}])
        self.assertRejected(json.dumps(envelope("propose", payload)))

    def test_policy_from_mapping_strict(self):
        good = {
            "cycle_ref": "cycle-fixture-1",
            "bounds": raw_bounds(),
            "baseline_profile": raw_profile(),
            "inspect_refs": {"ref-frame-1": "frame"},
            "control_refs": {"ctrl-baseline"},
        }
        DecisionPolicy.from_mapping(good)
        with self.assertRaises(ProtocolError):
            DecisionPolicy.from_mapping({**good, "surprise": 1})
        with self.assertRaises(ProtocolError):
            DecisionPolicy.from_mapping({k: v for k, v in good.items() if k != "bounds"})
        with self.assertRaises(ProtocolError):
            DecisionPolicy.from_mapping({**good, "bounds": {"schema_version": 1}})


if __name__ == "__main__":
    unittest.main()

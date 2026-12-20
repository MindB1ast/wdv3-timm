"""Closed audit control: synthetic server work and model-free operator checks."""
import hashlib
import json
import struct
import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

from audit.pod_campaign_fixture import _color, _png
from audit.pod_evaluation_fixture import NAMES, PIN_NAMES, build_fixture
from audit.pod_synthetic_control import _campaign_profiles, wrap_fixture
from manager import optimizer_data
from wdv3_server import contract, manifest
from wdv3_server.journal import encode_result


class SyntheticControlTest(unittest.TestCase):
    def setUp(self):
        self.entries = []
        self.pixels = {}
        self.references = {}
        for i in (224, 101, 100):
            raw = _png(i, 10, 10)
            sha = hashlib.sha256(raw).hexdigest()
            self.entries.append(manifest.Original(f"{i:032x}", sha, len(raw), "png", 10, 10))
            self.pixels[sha] = hashlib.sha256(
                b"optimizer-rgba-v1\0" + struct.pack(">II", 10, 10) + (_color(i) + b"\xff")*100
            ).hexdigest()
            self.references[sha] = ["bow", f"item{i}"]
        self.entries = tuple(self.entries)
        self.profiles = dict(zip(NAMES, _campaign_profiles(), strict=True))
        self.options = dict(profiles=self.profiles, synthetic=True,
                            vocabulary_sha256=self.profiles["full"]["tagger"]["labels_sha256"],
                            versions=dict(models="synthetic", rules="v1", code="v2", metric_policy="v3"),
                            pins={name: contract.digest(name) for name in PIN_NAMES},
                            session_id="e"*32, generation=1)
        self.fixture = build_fixture(self.entries, **self.options)
        self.plan = self.fixture.plan
        self.kw = dict(profiles=self.profiles, pixels=self.pixels, synthetic=True)
        self.control = wrap_fixture(self.fixture, self.entries, **self.kw)

    def execute(self, progress=lambda count: None, cancelled=lambda: False):
        return self.control.executor(self.plan, progress, cancelled)

    def test_server_and_operator(self):
        self.assertIs(self.control.plan, self.plan)
        self.assertEqual(self.control.grants, self.fixture.grants)
        progress = []
        with patch.dict("sys.modules", {"_wdv3_backend.comfy_nodes": None, "torch": None}), \
                patch.object(optimizer_data, "image_identity", wraps=optimizer_data.image_identity) as decode:
            result = self.execute(progress.append)
            self.assertEqual([call.args[0] for call in decode.call_args_list],
                             [_png(i, 10, 10) for i in (224, 101, 100)])
        self.assertEqual(progress, [1, 2, 3])
        self.assertEqual([result[k] for k in ("frames", "projections", "synthetic_wd",
                                              "synthetic_yolo", "model_calls")], [3, 9, 9, 6, 0])
        self.assertEqual([p["general_count"] for p in result["profiles"]], [0, 3, 4])
        self.assertEqual(result["rows"][1]["general"],
                         dict(full=[], regional_base=["bow"], candidate=["bow", "low"]))
        job = "a"*32
        envelope = json.loads(encode_result(job, self.plan.sha256, result))
        with patch.object(optimizer_data, "image_identity", side_effect=AssertionError), \
                patch("PIL.Image.open", side_effect=AssertionError), \
                patch("audit.pod_synthetic_control._filter", side_effect=AssertionError):
            accepted = contract.accept_result(self.plan, job, envelope, self.control.accept)
            summary = self.control.compare(accepted, self.references)
        self.assertEqual(summary["status"], "research_only")
        self.assertIs(summary["eligible"], False)
        self.assertEqual(summary["profiles"], dict(full=dict(tp=0, fp=0, fn=6),
                                                 regional_base=dict(tp=3, fp=0, fn=3),
                                                 candidate=dict(tp=3, fp=1, fn=3)))
        self.assertNotIn("item101", json.dumps(envelope))
        self.assertNotIn("person.pt", json.dumps(envelope))
        self.assertNotIn("rows", summary)

    def test_reject_out_of_scope_before_decode(self):
        first, *rest = self.entries
        with patch.object(optimizer_data, "image_identity", side_effect=AssertionError):
            for change in (dict(synthetic=1), dict(synthetic=False), dict(pixels={}),
                           dict(pixels=self.pixels | {first.image_sha256: "0"*64}),
                           dict(pixels=self.pixels | {"0"*64: "1"*64}),
                           dict(profiles=self.profiles | {"candidate": self.profiles["full"]})):
                with self.assertRaises(ValueError):
                    wrap_fixture(self.fixture, self.entries, **(self.kw | change))
            for i in (99, 225):
                sha = hashlib.sha256(_png(i, 10, 10)).hexdigest()
                entries = (replace(first, image_sha256=sha), *rest)
                pixels = dict(self.pixels)
                pixels[sha] = pixels.pop(first.image_sha256)
                with self.assertRaises(ValueError):
                    wrap_fixture(build_fixture(entries, **self.options), entries, **(self.kw | dict(pixels=pixels)))
            for entries in (self.entries[::-1], (replace(first, size=1), *rest)):
                with self.assertRaises(ValueError):
                    wrap_fixture(self.fixture, entries, **self.kw)
            changed = deepcopy(self.profiles)
            changed["candidate"]["detectors"][0]["model_path"] = "elsewhere.pt"
            fixture = build_fixture(self.entries, **(self.options | dict(profiles=changed)))
            with self.assertRaises(ValueError):
                wrap_fixture(fixture, self.entries, **(self.kw | dict(profiles=changed)))
            with self.assertRaises(ValueError):
                self.control.executor(replace(self.plan, generation=2), self.fail, lambda: False)

    def test_corrupt_decode_and_cancel(self):
        with patch.object(optimizer_data, "image_identity", return_value=dict(
                image_sha256=self.entries[0].image_sha256, pixel_sha256="0"*64, width=10, height=10)):
            with self.assertRaises(ValueError):
                self.execute(self.fail)
        progress = []
        with self.assertRaises(contract.Cancelled):
            self.execute(progress.append, lambda: bool(progress))
        self.assertEqual(progress, [1])

    def test_strict_acceptance_and_reference_coverage(self):
        result = self.execute()
        rows = result["rows"]
        profiles = result["profiles"]
        bad_row = dict(rows[0], general=dict(rows[0]["general"], candidate=["low"]))
        for change in (dict(rows=rows[:-1]), dict(rows=rows[::-1]), dict(rows=[rows[0]]*3),
                       dict(rows=[bad_row, *rows[1:]]),
                       dict(rows=[dict(rows[0], pixel_sha256="0"*64), *rows[1:]]),
                       dict(profiles=profiles[::-1]), dict(profiles=profiles[:2]),
                       dict(profiles=[dict(profiles[0], general_count=False), *profiles[1:]]),
                       dict(status="accepted"), dict(eligible=0), dict(simulated=1),
                       dict(projections=9.0), dict(synthetic_wd=3), dict(extra=True),
                       dict(plan_sha256="0"*64), dict(versions_sha256="0"*64)):
            with self.assertRaises(ValueError):
                self.control.accept(self.plan, result | change)
        for refs in ({}, self.references | {"extra": []},
                     self.references | {self.entries[0].image_sha256: ["bow", "item101"]}):
            with self.assertRaises(ValueError):
                self.control.compare(result, refs)

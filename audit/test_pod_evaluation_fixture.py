"""Metadata-only tests of the audit executor and Journal acceptance callbacks."""
import hashlib
import json
import unittest
from dataclasses import replace

from audit.pod_evaluation_fixture import EvaluationFixture, build_fixture
from manager.optimizer_contract import profile_digest
from wdv3_server import contract, manifest
from wdv3_server.journal import encode_result


class EvaluationFixtureTest(unittest.TestCase):
    def setUp(self):
        self.entries = tuple(
            manifest.Original(f"{i:032x}", contract.digest(["synthetic", i]), 123, "jpg", 10000, 5000)
            for i in range(3)
        )
        detector = dict(name="test", kind="yolo", model_path="private/test.pt",
                        model_sha256="a" * 64, confidence=0.25, classes=[0])
        base = dict(schema_version=1, name="private base",
                    tagger=dict(model="wd-eva02-large-tagger-v3", weights_sha256="a" * 64,
                                labels_sha256="b" * 64),
                    full=dict(gen_threshold=0.35, char_threshold=0.75), detectors=[detector])
        profiles = dict(full=dict(base, detectors=[dict(detector, enabled=False)]),
                        regional_base=base, candidate=dict(base, full=dict(base["full"], gen_threshold=0.42)))
        self.options = dict(
            profiles=profiles, vocabulary_sha256="b" * 64, synthetic=True,
            versions=dict(models="synthetic", rules="v1", code="v2", metric_policy="v3"),
            pins={key + "_sha256": contract.digest(key)
                  for key in ("manifest", "final", "environment", "permission")},
            session_id="e" * 32, generation=1,
        )
        self.fixture = build_fixture(self.entries, **self.options)
        self.plan = self.fixture.plan

    def execute(self, progress=lambda count: None):
        return self.fixture.executor(self.plan, progress, lambda: False)

    def test_executor_and_accept_callbacks_share_ordered_inputs(self):
        plan = self.plan
        self.assertEqual((plan.role, plan.partition, plan.ends), ("evaluate", "closed", (1, 2, 3)))
        manifest.check_manifest(plan, self.entries)
        self.assertEqual(contract.authorize((plan,), self.fixture.grants), {plan.sha256: plan})
        progress = []
        raw = self.execute(progress.append)
        self.assertEqual(progress, [1, 2, 3])
        self.assertIs(raw["simulated"], True)
        self.assertEqual(raw, self.execute())
        self.assertEqual([(r["name"], r["profile_sha256"], r["count"]) for r in raw["profiles"]],
                         [(name, profile_digest(p), 3) for name, p in self.options["profiles"].items()])
        ordered = b"".join(bytes.fromhex(entry.commitment) for entry in self.entries)
        for row in raw["profiles"]:
            prefix = contract.digest([raw["schema"], plan.sha256, row["name"], row["profile_sha256"]])
            self.assertEqual(row["sequence_sha256"], hashlib.sha256(bytes.fromhex(prefix) + ordered).hexdigest())
        job = "f" * 32
        encoded = encode_result(job, plan.sha256, self.fixture.accept(plan, raw))
        self.assertEqual(contract.accept_result(plan, job, json.loads(encoded), self.fixture.accept), raw)
        for value in ("private", "labels", "pixels", self.entries[0].ref, self.entries[0].image_sha256):
            self.assertNotIn(value.encode(), encoded)

    def test_binding_at_construction_replace_and_callback_boundaries(self):
        raw = self.execute()
        profiles, pins = self.fixture._profiles, self.fixture._pins
        for field, values in (("_profiles", profiles), ("_pins", pins)):
            changed = [values[:i] + ("0" * 64,) + values[i + 1:] for i in range(len(values))]
            for value in (*changed, values[::-1], values[:-1], list(values), (True, *values[1:])):
                with self.subTest(field=field, value=value):
                    change = {field: value}
                    with self.assertRaises(ValueError):
                        EvaluationFixture(self.plan, **(dict(_profiles=profiles, _pins=pins) | change))
                    with self.assertRaises(ValueError):
                        replace(self.fixture, **change)
                    corrupted = replace(self.fixture)
                    object.__setattr__(corrupted, field, value)
                    with self.assertRaises(ValueError):
                        corrupted.executor(self.plan, self.fail, lambda: False)
                    with self.assertRaises(ValueError):
                        corrupted.accept(self.plan, raw)

    def test_pin_snapshot_and_manifest_binding(self):
        raw = self.execute()
        self.options["pins"].clear()
        self.assertEqual(self.fixture.accept(self.plan, raw), raw)
        with self.assertRaises(ValueError):
            replace(self.fixture, plan=replace(self.plan, split_sha256="0" * 64))

    def test_full_metadata_preserves_json_types(self):
        profiles = self.options["profiles"]
        profiles["regional_base"]["metadata"] = {"flag": 1}
        for value in (True, 1.0):
            profiles["full"]["metadata"] = {"flag": value}
            with self.assertRaises(ValueError):
                build_fixture(self.entries, **self.options)

    def test_result_substitutions(self):
        raw = self.execute()
        rows = raw["profiles"]
        changes = [dict(simulated=1), dict(simulated=False), dict(labels=[]),
                   dict(plan_sha256="0" * 64), dict(versions_sha256="0" * 64),
                   dict(vocabulary_sha256="0" * 64), dict(profiles=rows[::-1]),
                   dict(profiles=rows[:-1]), dict(profiles=rows + rows[:1])]
        for change in (dict(count=2), dict(count=3.0), dict(sequence_sha256=rows[1]["sequence_sha256"]),
                       dict(profile_sha256=rows[1]["profile_sha256"]), dict(path="private")):
            changes.append(dict(profiles=[rows[0] | change, *rows[1:]]))
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.fixture.accept(self.plan, raw | change)

    def test_foreign_plans_and_rebinding(self):
        raw = self.execute()
        options = self.options
        profiles = options["profiles"]
        variants = [
            build_fixture(self.entries[::-1], **options),
            build_fixture(self.entries[:-1], **options),
            build_fixture(self.entries, **dict(options, versions=dict(options["versions"], code="v4"))),
            build_fixture(self.entries, **dict(options, profiles=dict(profiles, candidate=profiles["regional_base"]))),
        ]
        for key in options["pins"]:
            pins = options["pins"] | {key: "0" * 64}
            variants.append(build_fixture(self.entries, **(options | dict(pins=pins))))
        for variant in variants:
            with self.assertRaises(ValueError):
                contract.authorize((variant.plan,), self.fixture.grants)
            with self.assertRaises(ValueError):
                self.fixture.executor(variant.plan, self.fail, lambda: False)
            with self.assertRaises(ValueError):
                variant.accept(variant.plan, raw)
        with self.assertRaises(ValueError):
            self.fixture.accept(replace(self.plan, role="search", partition="search"), raw)

    def test_invalid_inputs(self):
        profiles = self.options["profiles"]
        for change in (dict(synthetic=1), dict(versions={}), dict(pins={}),
                       dict(vocabulary_sha256="a" * 64), dict(profiles=dict(profiles, candidate={})),
                       dict(profiles=dict(profiles, full=profiles["regional_base"])),
                       dict(profiles=dict(profiles, other=profiles["full"]))):
            with self.assertRaises(ValueError):
                build_fixture(self.entries, **(self.options | change))
        for entries in ((), self.entries * 2, (replace(self.entries[0], cdn_md5="f" * 32),)):
            with self.assertRaises(ValueError):
                build_fixture(entries, **self.options)

    def test_cancellation_even_after_final_progress(self):
        for stop in (0, 1, len(self.entries)):
            progress = []
            with self.assertRaises(contract.Cancelled):
                self.fixture.executor(self.plan, progress.append, lambda: len(progress) >= stop)
            self.assertEqual(progress, list(range(1, stop + 1)))

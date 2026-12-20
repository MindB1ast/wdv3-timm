"""Audit 4.1 only: in-memory control for the fixed pod_campaign_e2e seed.

The operator supplies closed image -> pixel commitments, never paths or bytes.
References are only used by compare(), after transport acceptance.
"""
import hashlib
import json
import struct
from dataclasses import dataclass

from audit.pod_campaign_fixture import _color, _png
from audit.pod_evaluation_fixture import EvaluationFixture, NAMES
from manager import optimizer_contract as optimizer
from wdv3_server import contract, manifest
from wdv3_server.contract import require


SCHEMA = "audit-synthetic-control-v1"


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _campaign_profiles():
    # Exact InferenceTest seed, including the contents of its dummy weights.
    # Never resolve a supplied model name, path or rule.
    vocab = _sha(b"name,category\nbow,0\nlow,0\nhero,4\nsafe,9\n")
    base = optimizer.validate_profile(dict(
        schema_version=1, name="ready",
        tagger=dict(model="vit", labels_sha256=vocab, weights_sha256=_sha(b"fixture")),
        detectors=[dict(name=name, model_path=name + ".pt", model_sha256=_sha(name.encode()),
                        classes=[0], kind="yolo", confidence=.3) for name in ("person", "face")],
        full=dict(gen_threshold=.6, char_threshold=.7)))
    full = dict(base, detectors=[dict(d, enabled=False) for d in base["detectors"]])
    candidate = optimizer.apply_changes(base, [dict(op="set_full_threshold", category="general", value=.3)])
    return full, base, candidate


def _inventory(entries, pixels):
    require(len(entries) <= 25 and type(pixels) is tuple and len(pixels) == len(entries)
            and len({e.image_sha256 for e in entries}) == len(entries))
    allowed = {_sha(_png(i, 10, 10)): i for i in range(100, 225)}
    indices = []
    for entry, pixel in zip(entries, pixels, strict=True):
        i = allowed.get(entry.image_sha256)
        require(i is not None and entry.ext == "png" and entry.cdn_md5 is None
                and (entry.width, entry.height, entry.size) == (10, 10, len(_png(i, 10, 10))))
        # Analytic commitment to the flat colour; no decoder on the operator.
        rgba = (_color(i) + b"\xff") * 100
        require(contract.is_hex(pixel, 64)
                and pixel == _sha(b"optimizer-rgba-v1\0" + struct.pack(">II", 10, 10) + rgba))
        indices.append(i)
    return indices


def _filter(ops, profiles, index):
    from manager.optimizer_planner import policy_options
    from wdv3_server.replay import _target_config

    def wd(bow, low):
        return dict(general=dict(bow=bow, low=low), character=dict(hero=.75), ratings=dict(safe=.94))

    # One shared full WD record and two YOLO hits with one WD record each.
    # 'low' probes the candidate threshold, including strict equality.
    full = wd(.4, .4 if index % 2 else .3)
    hits = {
        "person": dict(wd(.8, .01), region_id=1, bbox=[0, 1, 8, 8], class_id=0, confidence=.92),
        "face": dict(wd(.7, .01), region_id=2, bbox=[1, 1, 8, 8], class_id=0, confidence=.92),
    }
    # Like replay, give _target_config the source's qualified model identity.
    # Bare .pt names trigger ComfyUI's model-directory lookup in detector_path.
    # These synthetic paths are compared as geometry only, never opened.
    source_paths = {name: f"synthetic/yolo/{name}.pt" for name in hits}
    predictions = []
    for profile in profiles:
        configs = [_target_config(d, source_paths[d["name"]])
                   for d in profile["detectors"] if d["enabled"]]
        detected = {}
        for config in configs:
            hit = hits[config.name]
            detected[config.name] = [hit] if (hit["class_id"] in config.classes
                                               and hit["confidence"] >= config.confidence) else []
        frame = dict(full_image=full, detectors=detected, geometry={},
                     source_settings=[config.to_dict() for config in configs])
        evidence = ops.Bundle.pack("evidence", dict(model={"synthetic": True}, frames=[frame]))
        result = ops.apply_filters(evidence, policy_options(profile), configs).data()["frames"][0]
        predictions.append(sorted(result["merged_tags"]["general"]))
    return predictions


@dataclass(frozen=True)
class SyntheticControl:
    fixture: EvaluationFixture
    entries: tuple[manifest.Original, ...]
    pixels: tuple[str, ...]
    profile_json: tuple[str, ...]
    synthetic: bool

    @property
    def plan(self):
        return self.fixture.plan

    @property
    def grants(self):
        return self.fixture.grants

    def _check(self, plan):
        require(self.synthetic is True and type(self.fixture) is EvaluationFixture
                and type(plan) is contract.Plan and plan == self.plan)
        self.fixture._check_binding()
        manifest.check_manifest(plan, self.entries)
        require(self.profile_json == tuple(map(optimizer.canonical, _campaign_profiles())))
        profiles = tuple(map(json.loads, self.profile_json))
        require(tuple(map(optimizer.digest, profiles)) == self.fixture._profiles
                and plan.vocabulary_sha256 == profiles[0]["tagger"]["labels_sha256"])
        return profiles, _inventory(self.entries, self.pixels)

    def _project(self, plan, predict, progress, cancelled):
        rows = []

        def append(count):
            index = count - 1
            general = predict(index)
            rows.append(dict(input_sha256=plan.inputs[index], pixel_sha256=self.pixels[index],
                             general=dict(zip(NAMES, general, strict=True))))
            progress(count)

        # Retain the fixture's pin/sequence commitments and cancellation checks.
        result = self.fixture.executor(plan, append, cancelled)
        for profile in result["profiles"]:
            profile["general_count"] = sum(len(row["general"][profile["name"]]) for row in rows)
        return dict(result, schema=SCHEMA, rows=rows, frames=len(rows), projections=len(rows)*len(NAMES),
                    synthetic_wd=len(rows)*3, synthetic_yolo=len(rows)*2, model_calls=0,
                    status="research_only", eligible=False)

    def executor(self, plan, progress, cancelled):
        profiles, indices = self._check(plan)
        if cancelled():
            raise contract.Cancelled
        from audit.pod_campaign_e2e import _check_server_process
        _check_server_process()
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        from manager.optimizer_data import image_identity
        from wdv3_server import replay
        # Load the shared config types (including NumPy/Pillow) outside the
        # temporary backend import scope, also for repeated unit-test runs.
        replay._detector_config()

        def predict(index):
            entry = self.entries[index]
            i = indices[index]
            facts = image_identity(_png(i, 10, 10))
            require(facts == dict(image_sha256=entry.image_sha256, pixel_sha256=self.pixels[index],
                                  width=10, height=10))
            return _filter(ops, profiles, i)

        # Same import-only doubles as audit's replay worker. No model forwards.
        with patch.dict(sys.modules, {
            "_wdv3_backend.Scripts.region_tagging": SimpleNamespace(RegionTagger=None),
            "_wdv3_backend.Scripts.model": SimpleNamespace(load_yolo_model=None),
            "torch": None,
        }), patch.object(replay, "_OPS", None):
            ops = replay._ops()
            return self._project(plan, predict, progress, cancelled)

    def accept(self, plan, result):
        _, indices = self._check(plan)

        def oracle(index):
            # Independent of the server filter and its imports.
            return [], ["bow"], ["bow", "low"] if indices[index] % 2 else ["bow"]

        expected = self._project(plan, oracle, lambda count: None, lambda: False)
        require(type(result) is dict and result == expected
                and optimizer.canonical(result) == optimizer.canonical(expected))
        return expected

    def compare(self, result, references):
        accepted = self.accept(self.plan, result)
        require(type(references) is dict and set(references) == {e.image_sha256 for e in self.entries})
        totals = {name: dict(tp=0, fp=0, fn=0) for name in NAMES}
        for entry, i, row in zip(self.entries, _inventory(self.entries, self.pixels),
                                 accepted["rows"], strict=True):
            labels = references[entry.image_sha256]
            require(type(labels) is list and labels == ["bow", f"item{i}"])
            truth = set(labels)
            for name, tags in row["general"].items():
                predicted = set(tags)
                totals[name]["tp"] += len(predicted & truth)
                totals[name]["fp"] += len(predicted - truth)
                totals[name]["fn"] += len(truth - predicted)
        return dict(status="research_only", eligible=False, simulated=True, frames=len(self.entries),
                    plan_sha256=self.plan.sha256, result_sha256=optimizer.digest(accepted), profiles=totals)


def wrap_fixture(fixture, entries, *, profiles, pixels, synthetic):
    """Bind the existing closed plan to the exact synthetic campaign only."""
    require(synthetic is True and type(fixture) is EvaluationFixture)
    manifest.check_manifest(fixture.plan, entries)
    require(type(profiles) is dict and set(profiles) == set(NAMES))
    frozen = tuple(optimizer.canonical(optimizer.validate_profile(profiles[name])) for name in NAMES)
    require(type(pixels) is dict and set(pixels) == {e.image_sha256 for e in entries})
    control = SyntheticControl(fixture, entries, tuple(pixels[e.image_sha256] for e in entries), frozen, synthetic)
    control._check(fixture.plan)
    return control

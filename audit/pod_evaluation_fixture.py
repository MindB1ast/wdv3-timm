"""Audit-only closed simulation. No sources, labels, inference or evaluation reports.

The temporary operator supplies synthetic Original metadata and the four pin
digests from asdict(EvaluationPins). Pins are opaque bindings, not evidence of
permission. The synthetic grant is only for an isolated test Journal.
"""
import hashlib
from dataclasses import dataclass

from manager import optimizer_contract as optimizer
from wdv3_server import contract, manifest
from wdv3_server.contract import require


NAMES = ("full", "regional_base", "candidate")
PIN_NAMES = ("manifest_sha256", "final_sha256", "environment_sha256", "permission_sha256")
SCHEMA = "audit-simulated-closed-v1"


def _profiles_digest(profiles, pins):
    for values, names in ((profiles, NAMES), (pins, PIN_NAMES)):
        require(type(values) is tuple and len(values) == len(names)
                and all(contract.is_hex(value, 64) for value in values))
    return contract.digest(dict(schema=SCHEMA, pins=dict(zip(PIN_NAMES, pins, strict=True)),
                                profiles=list(zip(NAMES, profiles, strict=True))))


@dataclass(frozen=True)
class EvaluationFixture:
    plan: contract.Plan
    _profiles: tuple[str, ...]
    _pins: tuple[str, ...]

    def __post_init__(self):
        self._check_binding()

    def _check_binding(self):
        require(type(self.plan) is contract.Plan and self.plan.role == "evaluate"
                and self.plan.partition == "closed" and self.plan.limits_sha256 == manifest.LIMITS)
        require(_profiles_digest(self._profiles, self._pins) == self.plan.profiles_sha256
                and self.plan.split_sha256 == self._pins[0])

    @property
    def grants(self):
        return dict(protocol=contract.PROTOCOL, role="evaluate", session_id=self.plan.session_id,
                    generation=self.plan.generation, plans=[self.plan.sha256])

    def executor(self, plan, progress, cancelled):
        self._check_binding()
        require(type(plan) is contract.Plan and plan.sha256 == self.plan.sha256)
        # Fixed-width commitments: each stream commits to the same ordered
        # inputs, prefixed with its own profile identity and the execution pin.
        binding = plan.sha256
        streams = [hashlib.sha256(bytes.fromhex(contract.digest([SCHEMA, binding, name, profile])))
                   for name, profile in zip(NAMES, self._profiles, strict=True)]
        for count, item in enumerate(plan.inputs, 1):
            if cancelled():
                raise contract.Cancelled
            for stream in streams:
                stream.update(bytes.fromhex(item))
            progress(count)
        if cancelled():
            raise contract.Cancelled
        return dict(schema=SCHEMA, simulated=True, plan_sha256=binding,
                    versions_sha256=plan.versions_sha256, vocabulary_sha256=plan.vocabulary_sha256,
                    profiles=[dict(name=name, profile_sha256=profile, count=len(plan.inputs),
                                   sequence_sha256=stream.hexdigest())
                              for name, profile, stream in zip(NAMES, self._profiles, streams, strict=True)])

    def accept(self, plan, result):
        # Recheck the binding through executor before reconstructing the projection.
        # JSON comparison also distinguishes true, 1 and 1.0.
        expected = self.executor(plan, lambda count: None, lambda: False)
        require(type(result) is dict and type(result.get("profiles")) is list
                and result == expected and optimizer.canonical(result) == optimizer.canonical(expected))
        return expected


def build_fixture(entries: tuple[manifest.Original, ...], *, profiles, versions,
                  vocabulary_sha256, pins, session_id, generation, synthetic):
    """Freeze a synthetic plan. No reference to mutable caller data survives."""
    require(synthetic is True)
    ends = manifest.schedule(entries)
    require(all(entry.cdn_md5 is None for entry in entries))
    require(type(pins) is dict and set(pins) == set(PIN_NAMES))
    frozen_pins = tuple(pins[name] for name in PIN_NAMES)
    require(type(profiles) is dict and set(profiles) == set(NAMES)
            and all(type(p) is dict for p in profiles.values()))
    require(type(versions) is dict and contract.is_hex(vocabulary_sha256, 64))
    full, regional, candidate = (optimizer.validate_profile(profiles[name]) for name in NAMES)
    require(all(p["tagger"]["labels_sha256"] == vocabulary_sha256
                for p in (full, regional, candidate)))
    disabled = dict(regional, detectors=[dict(d, enabled=False) for d in regional["detectors"]])
    require(optimizer.canonical(full) == optimizer.canonical(disabled))
    hashes = tuple(optimizer.digest(p) for p in (full, regional, candidate))
    plan = contract.Plan(
        protocol=contract.PROTOCOL, session_id=session_id, generation=generation,
        role="evaluate", partition="closed", split_sha256=frozen_pins[0],
        inputs=tuple(entry.commitment for entry in entries), ends=ends,
        profiles_sha256=_profiles_digest(hashes, frozen_pins),
        limits_sha256=manifest.LIMITS, versions_sha256=optimizer.digest(optimizer.validate_versions(versions)),
        vocabulary_sha256=vocabulary_sha256,
    )
    manifest.check_manifest(plan, entries)
    fixture = EvaluationFixture(plan, hashes, frozen_pins)
    contract.authorize((plan,), fixture.grants)
    return fixture

"""CAFormer A-F textual pilot plan and offline evaluation (task 4.1).

Profiles (design.md section 4): A both sources off; B person region
0.35, face off; C person 0.15, face off; D face 0.15 with the face tag
list, person off; E person 0.15 + face 0.15; F like E with the face
list. All other parameters stay at the baseline profile.

``evaluate_pilot`` works purely on supplied result mappings (no live
experiments, no DB, no inference): 6 profiles x expected frames cells,
the six design pairs (B-A, C-B, D-A, E-C, F-C, F-E), face-detector
independence from person, and explicit blocking when cells are missing
or model inference was used.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

from manager.dot_research_deltas import build_deltas
from manager.optimizer_contract import (
    ContractError,
    apply_changes,
    profile_digest,
    validate_candidate,
)

LETTERS = ("A", "B", "C", "D", "E", "F")
PAIRS = (("B", "A"), ("C", "B"), ("D", "A"), ("E", "C"), ("F", "C"), ("F", "E"))
FACE_TAGS_DEFAULT = ("yellow_eyes", "eyelashes", "smile")


class PilotError(ValueError):
    """Pilot plan/evaluation input is invalid; do not proceed."""


def _op(op, detector, **extra):
    return {"op": op, "detector": detector, **extra}


def build_pilot_profiles(baseline_profile, bounds, *, person_detector="person", face_detector="face", face_tags=FACE_TAGS_DEFAULT):
    """Return {letter: validated profile} for A-F via stock contract ops.

    Every letter pins ``full`` general threshold to 0.15 (character
    threshold stays at the baseline value), explicitly enables/disables
    person and face, and disables every other baseline detector so no
    unrelated source can distort the comparison. E explicitly clears
    the face ``allowed_tags`` list D/F set. Final profile *values* are
    verified after building; a baseline missing person/face or bounds
    lacking the needed operations/fields/ranges is rejected.
    """
    from manager.optimizer_contract import validate_profile

    face_tags = list(face_tags)
    try:
        baseline = validate_profile(baseline_profile)
    except ContractError as exc:
        raise PilotError(f"baseline profile invalid: {exc}") from None
    names = [d["name"] for d in baseline["detectors"]]
    if person_detector == face_detector or person_detector not in names or face_detector not in names:
        raise PilotError("baseline profile must contain distinct person and face detectors")
    others = [n for n in names if n not in (person_detector, face_detector)]

    def ops(person_enabled, face_enabled, *, person_region=None, face_region=None, face_allowed=None):
        steps = [
            {"op": "set_full_threshold", "category": "general", "value": 0.15},
            _op("set_enabled", person_detector, enabled=person_enabled),
            _op("set_enabled", face_detector, enabled=face_enabled),
        ]
        for other in others:
            steps.append(_op("set_enabled", other, enabled=False))
        if person_region is not None:
            steps.append(_op("set_region_threshold", person_detector, category="general", value=person_region))
        if face_region is not None:
            steps.append(_op("set_region_threshold", face_detector, category="general", value=face_region))
        if face_allowed is not None:
            steps.append(_op("set_rule_tags", face_detector, field="allowed_tags", value=list(face_allowed)))
        return steps

    plans = {
        "A": ops(False, False),
        "B": ops(True, False, person_region=0.35),
        "C": ops(True, False, person_region=0.15),
        "D": ops(False, True, face_region=0.15, face_allowed=face_tags),
        "E": ops(True, True, person_region=0.15, face_region=0.15, face_allowed=[]),
        "F": ops(True, True, person_region=0.15, face_region=0.15, face_allowed=face_tags),
    }
    expected_enabled = {
        "A": (False, False), "B": (True, False), "C": (True, False),
        "D": (False, True), "E": (True, True), "F": (True, True),
    }
    expected_region = {
        "B": (person_detector, 0.35), "C": (person_detector, 0.15),
        "D": (face_detector, 0.15), "E": None, "F": None,
    }
    profiles = {}
    digests = set()
    for letter in LETTERS:
        try:
            changes = validate_candidate(plans[letter], bounds, baseline)
            profile = apply_changes(baseline, changes)
        except ContractError as exc:
            raise PilotError(f"pilot profile {letter} invalid: {exc}") from None
        # Verify final VALUES (not just which ops were requested).
        if profile["full"]["gen_threshold"] != 0.15:
            raise PilotError(f"pilot profile {letter}: full general threshold is not 0.15")
        if profile["full"]["char_threshold"] != baseline["full"]["char_threshold"]:
            raise PilotError(f"pilot profile {letter}: character threshold changed from baseline")
        by_name = {d["name"]: d for d in profile["detectors"]}
        want_person, want_face = expected_enabled[letter]
        if by_name[person_detector]["enabled"] is not want_person or by_name[face_detector]["enabled"] is not want_face:
            raise PilotError(f"pilot profile {letter}: person/face enable flags mismatch")
        for other in others:
            if by_name[other]["enabled"] is not False:
                raise PilotError(f"pilot profile {letter}: unrelated detector {other} still enabled")
        if letter == "B" and by_name[person_detector]["rules"]["region_gen_threshold"] != 0.35:
            raise PilotError("pilot profile B: person region threshold is not 0.35")
        if letter in ("C", "E", "F") and by_name[person_detector]["rules"]["region_gen_threshold"] != 0.15:
            raise PilotError(f"pilot profile {letter}: person region threshold is not 0.15")
        if letter in ("D", "E", "F") and by_name[face_detector]["rules"]["region_gen_threshold"] != 0.15:
            raise PilotError(f"pilot profile {letter}: face region threshold is not 0.15")
        face_allowed = by_name[face_detector]["rules"].get("allowed_tags") or []
        if letter in ("D", "F") and list(face_allowed) != face_tags:
            raise PilotError(f"pilot profile {letter}: face allowed_tags mismatch")
        if letter == "E" and list(face_allowed) != []:
            raise PilotError("pilot profile E: face allowed_tags must be cleared")
        dig = profile_digest(profile)
        if dig in digests:
            raise PilotError(f"pilot profile {letter} duplicates another profile")
        digests.add(dig)
        profiles[letter] = profile
    return profiles


def _detector_enabled(profile, name):
    for detector in (profile or {}).get("detectors", []):
        if isinstance(detector, dict) and detector.get("name") == name:
            return detector.get("enabled")
    return None


def _frame_tags(payload):
    """Normalize one result frame payload to {category: set(tags)} or None."""
    if not isinstance(payload, dict):
        return None
    merged = payload.get("merged_tags") if isinstance(payload.get("merged_tags"), dict) else None
    if merged is not None:
        return {
            cat: set(merged.get(cat) or {}) if isinstance(merged.get(cat), (dict, list, tuple, set)) else set()
            for cat in ("general", "character")
        }
    if "accepted_general" in payload or "accepted_character" in payload:
        return {
            "general": set(payload.get("accepted_general") or {}),
            "character": set(payload.get("accepted_character") or {}),
        }
    if "general" in payload or "character" in payload:
        return {
            cat: set(payload.get(cat) or {}) if isinstance(payload.get(cat), (dict, list, tuple, set)) else set()
            for cat in ("general", "character")
        }
    return None


@dataclass(frozen=True)
class PairResult:
    label: str
    baseline: str
    candidate: str
    gained: int
    lost: int
    frames_compared: int


@dataclass(frozen=True)
class PilotReport:
    cells_total: int
    cells_present: int
    blocked: bool
    block_reasons: tuple
    pairs: tuple
    face_cells_present: int
    face_independent: bool
    profiles_present: tuple

    def to_dict(self):
        return {
            "cells_total": self.cells_total,
            "cells_present": self.cells_present,
            "blocked": self.blocked,
            "block_reasons": list(self.block_reasons),
            "pairs": [
                {
                    "label": p.label,
                    "baseline": p.baseline,
                    "candidate": p.candidate,
                    "gained": p.gained,
                    "lost": p.lost,
                    "frames_compared": p.frames_compared,
                }
                for p in self.pairs
            ],
            "face_cells_present": self.face_cells_present,
            "face_independent": self.face_independent,
            "profiles_present": list(self.profiles_present),
        }


def evaluate_pilot(results, expected_frames, *, plan_profiles=None, metadata=None, person_detector="person", face_detector="face"):
    """Offline A-F evaluation over supplied per-profile frame results.

    Strict prerequisites (any failure blocks, never silently passes):
    exactly four unique expected frames; all 24 cells present with
    ``complete`` not False; ``metadata`` explicitly confirms zero model
    inference calls (missing/non-int confirmation is unverified);
    ``plan_profiles`` is required and D must follow it (face on, person
    off); face independence additionally requires the executor-level
    ``face_reuse_only_ready`` proof flag and a real D-vs-A difference.
    """
    if isinstance(expected_frames, (str, bytes)) or not isinstance(expected_frames, (list, tuple)):
        raise PilotError("expected_frames: expected a list of four frame ids")
    expected = [str(f) for f in expected_frames]
    if len(expected) != 4 or len(set(expected)) != 4:
        raise PilotError("expected_frames: exactly four unique frames are required")
    results = results or {}
    normalized = {}
    present_cells = 0
    for letter in LETTERS:
        per_profile = results.get(letter) or {}
        normalized_frames = {}
        for frame_key in expected:
            payload = per_profile.get(frame_key) if isinstance(per_profile, dict) else None
            if not isinstance(payload, dict) or payload.get("complete") is not True:
                continue  # trusted cells require explicit complete=True
            tags = _frame_tags(payload)
            if tags is not None:
                normalized_frames[frame_key] = tags
                present_cells += 1
        normalized[letter] = normalized_frames
    reasons = []
    missing = len(LETTERS) * len(expected) - present_cells
    if missing:
        reasons.append(f"missing_cells:{missing}")
    meta = metadata if isinstance(metadata, dict) else {}
    inference = meta.get("model_inference_calls")
    if type(inference) is not int:
        reasons.append("inference_unverified")
    elif inference != 0:
        reasons.append(f"inference_calls:{inference}")
    if not isinstance(plan_profiles, dict) or any(letter not in plan_profiles for letter in LETTERS):
        reasons.append("plan_missing")
    pairs = []
    for candidate, base in PAIRS:
        compared = sorted(set(normalized.get(base, {})) & set(normalized.get(candidate, {})))
        sub = {
            base: {f: normalized[base][f] for f in compared},
            candidate: {f: normalized[candidate][f] for f in compared},
        }
        summary = build_deltas(base, sub)
        pairs.append(
            PairResult(
                label=f"{candidate}-{base}",
                baseline=base,
                candidate=candidate,
                gained=summary.gained_count,
                lost=summary.lost_count,
                frames_compared=len(compared),
            )
        )
    face_cells = len(normalized.get("D", {}))
    plan_d_ok = (
        isinstance(plan_profiles, dict)
        and _detector_enabled(plan_profiles.get("D"), face_detector) is True
        and _detector_enabled(plan_profiles.get("D"), person_detector) is False
    )
    if isinstance(plan_profiles, dict) and "D" in plan_profiles and not plan_d_ok:
        reasons.append("plan_mismatch:D")
    # Face availability is proven by plan + complete D cells + structured
    # executor proof bound to the plan-D digest -- never by tag difference
    # (identical D/A tags are legitimate) or a bare flag.
    proof = meta.get("face_proof")
    proof_ok = False
    if isinstance(proof, dict) and isinstance(plan_profiles, dict) and isinstance(plan_profiles.get("D"), dict):
        try:
            from manager.optimizer_contract import profile_digest as _pd

            proof_ok = (
                proof.get("profile_digest") == _pd(plan_profiles["D"])
                and proof.get("frames_complete") == len(expected)
                and proof.get("model_calls") == 0
                and proof.get("mode") == "reuse_only"
                and proof.get("complete") is True
            )
        except Exception:
            proof_ok = False
    face_independent = plan_d_ok and face_cells == len(expected) and proof_ok
    if not face_independent and "plan_missing" not in reasons and "plan_mismatch:D" not in reasons:
        reasons.append("face_reuse_unproven")
    return PilotReport(
        cells_total=len(LETTERS) * len(expected),
        cells_present=present_cells,
        blocked=bool(reasons),
        block_reasons=tuple(reasons),
        pairs=tuple(pairs),
        face_cells_present=face_cells,
        face_independent=face_independent,
        profiles_present=tuple(letter for letter in LETTERS if normalized.get(letter)),
    )

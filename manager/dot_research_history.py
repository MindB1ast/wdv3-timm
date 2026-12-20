"""Historical optimizer reports as hints -- never receipts (task 2.2).

Reads historical ``refilter_results.json``-style artifacts (and generic
frame-report mappings) and classifies them: complete / partial /
absent / incomparable / corrupt. A historical hint is NEVER promoted
to a verified receipt: ``HistoricalHint.is_receipt`` is always False
and only whitelisted summary counts leave this module (no tag lists,
paths, scores or raw payloads by default).

Provenance contract for the future 3.5 delta reconstruction: a tag's
entry in ``merged_tags.provenance`` does NOT by itself prove every
source intersection (a tag may be present via several sources while
provenance records one). Reconstruction must therefore go through the
verified evidence path (``comfy_evidence.apply_filters`` decisions +
verified receipts), not through provenance alone. Here, missing
provenance is reported explicitly: affected tags are "unknown" source,
counted in ``provenance_gap_count`` -- never silently guessed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HistoricalHint:
    classification: str  # complete|partial|absent|incomparable|corrupt
    frames_covered: int
    frames_expected: int
    has_raw_scores: bool
    provenance_complete: bool
    provenance_gap_count: int
    gained_count: int
    lost_count: int
    gaps: tuple = ()
    extra_frame_count: int = 0
    duplicate_frame_count: int = 0

    is_receipt = False  # a hint is never a verified receipt (class-level)

    def to_summary(self):
        """Whitelisted summary safe to hand to Dot/audit logs."""
        return {
            "classification": self.classification,
            "frames_covered": self.frames_covered,
            "frames_expected": self.frames_expected,
            "has_raw_scores": self.has_raw_scores,
            "provenance_complete": self.provenance_complete,
            "provenance_gap_count": self.provenance_gap_count,
            "gained_count": self.gained_count,
            "lost_count": self.lost_count,
            "gaps": list(self.gaps),
            "extra_frame_count": self.extra_frame_count,
            "duplicate_frame_count": self.duplicate_frame_count,
            "is_receipt": self.is_receipt,
        }


def _normalize_variant_payload(payload):
    if not isinstance(payload, dict):
        return {}
    if isinstance(payload.get("merged_tags"), dict):
        return payload
    if "accepted_general" in payload or "accepted_character" in payload:
        merged = {
            "general": payload.get("accepted_general") or {},
            "character": payload.get("accepted_character") or {},
            "provenance": payload.get("provenance") or {},
        }
        normalized = dict(payload)
        normalized["merged_tags"] = merged
        return normalized
    return payload


def _frame_payloads(data, variant=None):
    """(payloads, variant_gap) from supported shapes.

    blind4 ``variants`` hold per-variant results (A/B/... are separate
    payloads); ``evaluator_provenance.frames`` are evaluator counts for
    ALL variants combined and are never a variant's result.
    """
    if not isinstance(data, dict):
        return None, None
    blind = data.get("blind4") if isinstance(data.get("blind4"), dict) else {}
    variants = blind.get("variants") if isinstance(blind, dict) else None
    if isinstance(variants, dict) and variants:
        if variant is None:
            return [], "variant_unspecified"
        chosen = variants.get(variant)
        if not isinstance(chosen, dict) or not isinstance(chosen.get("frames"), dict):
            return [], "variant_missing"
        return [(str(k), _normalize_variant_payload(v)) for k, v in chosen["frames"].items()], None
    frames = data.get("frames")
    if isinstance(frames, dict):
        return [(str(k), v) for k, v in frames.items() if isinstance(v, dict)], None
    if isinstance(blind, dict):
        names = blind.get("frame_names")
        evaluator = blind.get("evaluator_provenance")
        eframes = evaluator.get("frames") if isinstance(evaluator, dict) else None
        if isinstance(names, list) and isinstance(eframes, dict):
            payloads = [(str(n), eframes.get(n) if isinstance(eframes.get(n), dict) else {}) for n in names]
            if any(isinstance(p.get("merged_tags"), dict) for _n, p in payloads):
                return payloads, None
            return [(str(n), {}) for n in names], None
    return None, None


def _profile_of(data, variant):
    if isinstance(data, dict):
        blind = data.get("blind4") if isinstance(data.get("blind4"), dict) else {}
        variants = blind.get("variants") if isinstance(blind, dict) else None
        if variant and isinstance(variants, dict) and isinstance(variants.get(variant), dict):
            chosen = variants[variant]
            for key in ("profile_name", "variant"):
                if isinstance(chosen.get(key), str) and chosen[key]:
                    return chosen[key]
        caformer = data.get("caformer_3177")
        if isinstance(caformer, dict) and isinstance(caformer.get("profile"), str):
            return caformer["profile"]
    return None


def _expected_frames(data, payloads, expected_frame_count, expected_ids):
    if expected_ids is not None:
        return len(expected_ids)
    if type(expected_frame_count) is int and expected_frame_count > 0:
        return expected_frame_count
    blind = data.get("blind4") if isinstance(data, dict) else None
    if isinstance(blind, dict) and isinstance(blind.get("frame_names"), list):
        return len({str(n) for n in blind["frame_names"]})
    return len({name for name, _p in (payloads or [])})


def _parse_expected_frames(expected_frames):
    """Return (ids-set-or-None, {name: sha}) from the caller's expectation."""
    if expected_frames is None:
        return None, {}
    if isinstance(expected_frames, dict):
        ids = {str(k) for k in expected_frames}
        shas = {str(k): v for k, v in expected_frames.items() if isinstance(v, str)}
        return ids, shas
    if isinstance(expected_frames, (list, tuple, set, frozenset)):
        return {str(x) for x in expected_frames}, {}
    raise TypeError("expected_frames must be a mapping or iterable of frame ids")


def _vocabulary_of(data):
    if not isinstance(data, dict):
        return None
    hash_value = data.get("vocabulary_sha256")
    if isinstance(hash_value, str):
        return hash_value
    blind = data.get("blind4")
    if isinstance(blind, dict):
        evaluator = blind.get("evaluator_provenance")
        if isinstance(evaluator, dict):
            selected = evaluator.get("selected_tags")
            if isinstance(selected, dict) and isinstance(selected.get("sha256"), str):
                return selected["sha256"]
    return None


def _dash_counts(data):
    """Gained/lost counts from refilter-style added/lost sections."""
    gained = lost = 0
    caformer = data.get("caformer_3177") if isinstance(data, dict) else None
    if isinstance(caformer, dict):
        for key, target in (("added_vs_035", "gained"), ("lost_vs_035", "lost")):
            section = caformer.get(key)
            if isinstance(section, dict):
                total = sum(len(v) for v in section.values() if isinstance(v, list))
            elif isinstance(section, list):
                total = len(section)
            else:
                total = 0
            if target == "gained":
                gained = total
            else:
                lost = total
    return gained, lost


def _provenance_gaps(payloads):
    """Count tags present without a provenance entry (explicit unknowns)."""
    gaps = 0
    sources_present = False
    for _name, payload in payloads or []:
        merged = payload.get("merged_tags") if isinstance(payload, dict) else None
        if not isinstance(merged, dict):
            continue
        provenance = merged.get("provenance")
        if isinstance(provenance, dict):
            sources_present = True
        prov = provenance if isinstance(provenance, dict) else {}
        for category in ("general", "character"):
            tags = merged.get(category)
            if isinstance(tags, dict):
                gaps += sum(1 for tag in tags if tag not in prov)
            elif isinstance(tags, list):
                gaps += sum(1 for tag in tags if tag not in prov)
    return gaps, sources_present


def _has_raw_scores(payloads):
    for _name, payload in payloads or []:
        if isinstance(payload, dict) and "raw_scores" in payload:
            return True
    return False


def _identity_of(payload):
    if not isinstance(payload, dict):
        return None
    for key in ("image_sha256", "image", "id"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def classify_historical(
    data,
    *,
    expected_frame_count=None,
    expected_vocabulary_sha256=None,
    expected_frames=None,
    expected_profile=None,
    variant=None,
):
    """Classify one historical report mapping as a hint (never a receipt).

    Identity discipline: a frame counts only when its name is among the
    expected frames (when given), it is not a duplicate, and its payload
    identity (when a sha expectation exists) matches. Missing expected
    vocabulary or profile identity makes the hint incomparable rather
    than silently accepting it.
    """
    if not isinstance(data, dict):
        return HistoricalHint("corrupt", 0, 0, False, False, 0, 0, 0, ("not_an_object",))
    payloads, variant_gap = _frame_payloads(data, variant)
    if payloads is None:
        return HistoricalHint("corrupt", 0, 0, False, False, 0, 0, 0, ("unknown_shape",))
    expected_ids, expected_shas = _parse_expected_frames(expected_frames)
    expected = _expected_frames(data, payloads, expected_frame_count, expected_ids)
    seen = set()
    duplicates = 0
    extra = 0
    substituted = 0
    covered = 0
    gaps = []
    if variant_gap:
        gaps.append(variant_gap)
    for name, payload in payloads:
        if name in seen:
            duplicates += 1
            continue
        seen.add(name)
        if expected_ids is not None and name not in expected_ids:
            extra += 1
            continue
        want_sha = expected_shas.get(name)
        if want_sha is not None:
            actual = _identity_of(payload)
            if actual is not None and actual != want_sha:
                substituted += 1
                continue
        if isinstance(payload.get("merged_tags"), dict) and payload.get("complete", True) is not False:
            covered += 1
    if extra:
        gaps.append("extra_frames")
    if duplicates:
        gaps.append("duplicate_frames")
    if substituted:
        gaps.append("substituted_frames")
    vocab = _vocabulary_of(data)
    if expected_vocabulary_sha256 is not None:
        if vocab is None:
            gaps.append("vocabulary_unknown")
        elif vocab != expected_vocabulary_sha256:
            gaps.append("vocabulary_mismatch")
    profile = _profile_of(data, variant)
    if expected_profile is not None:
        if profile is None:
            gaps.append("profile_unknown")
        elif profile != expected_profile:
            gaps.append("profile_mismatch")
    gap_count, sources_present = _provenance_gaps(payloads)
    if gap_count:
        gaps.append("provenance_incomplete")
    elif not sources_present and covered:
        gaps.append("provenance_absent")
    gained, lost = _dash_counts(data)
    incomparable = any(
        g in gaps
        for g in ("vocabulary_mismatch", "vocabulary_unknown", "profile_mismatch", "profile_unknown")
    )
    if incomparable:
        classification = "incomparable"
    elif covered == 0:
        classification = "absent"
    elif covered < expected:
        classification = "partial"
    else:
        classification = "complete"
    return HistoricalHint(
        classification=classification,
        frames_covered=covered,
        frames_expected=expected,
        has_raw_scores=_has_raw_scores(payloads),
        provenance_complete=(gap_count == 0 and (sources_present or covered == 0)),
        provenance_gap_count=gap_count,
        gained_count=gained,
        lost_count=lost,
        gaps=tuple(gaps),
        extra_frame_count=extra,
        duplicate_frame_count=duplicates,
    )


def load_historical_file(
    path,
    *,
    expected_frame_count=None,
    expected_vocabulary_sha256=None,
    expected_frames=None,
    expected_profile=None,
    variant=None,
):
    """Read one historical JSON file read-only and classify it as a hint.

    Unreadable/corrupt files classify as ``corrupt`` instead of raising,
    so a damaged artifact can never be mistaken for evidence.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return HistoricalHint("corrupt", 0, expected_frame_count or 0, False, False, 0, 0, 0, ("unreadable",))
    return classify_historical(
        data,
        expected_frame_count=expected_frame_count,
        expected_vocabulary_sha256=expected_vocabulary_sha256,
        expected_frames=expected_frames,
        expected_profile=expected_profile,
        variant=variant,
    )

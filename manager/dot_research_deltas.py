"""Verified delta summaries and the blind dispute queue (task 3.5).

Compares candidate profiles against a baseline over plain tag sets.
Source accounting is evidence-driven: when verified reconstruction
decisions are supplied (``comfy_evidence.apply_filters`` output --
per-source ``decisions`` with ``status='accepted'`` and reason
``'merged'`` for the score winner / ``'lower_score'`` for accepted
non-winners), ALL accepted sources are recorded and intersections are
computed across profiles; the winner is never treated as the sole
source. Without evidence, provenance contributes at most one source
per tag. Missing provenance is an explicit ``unknown`` -- never a
guessed source. Human decisions (latest wins) map gained/lost tags to
better/worse/unknown effects; unknown-effect deltas form the bounded,
deduplicated blind dispute queue (profile identity withheld there).
"""

from __future__ import annotations

from dataclasses import dataclass

CATEGORIES = ("general", "character")


@dataclass(frozen=True)
class TagDelta:
    frame: str
    category: str
    tag: str
    gained: bool
    sources: dict  # profile -> tuple of accepted sources (may be empty)
    winners: dict  # profile -> tuple of 'merged'-reason sources
    source_unknown: bool
    effect: str  # better|worse|unknown
    changed_source: bool = False  # tag present in both, source/winner changed

    @property
    def dispute(self):
        return self.effect == "unknown" or self.source_unknown

    def blind_entry(self):
        """Profile-anonymized queue entry (no profile names/winners)."""
        return {
            "frame": self.frame,
            "category": self.category,
            "tag": self.tag,
            "gained": self.gained,
            "effect": self.effect,
        }


@dataclass(frozen=True)
class DeltaSummary:
    baseline: str
    deltas: tuple
    denominators: dict
    gained_count: int
    lost_count: int
    unknown_source_count: int
    source_changed_count: int = 0
    incomplete_frames: tuple = ()  # frames missing on one side of some pair
    dispute_limit: int = 20

    def blind_queue(self, limit=None):
        """Bounded, deduplicated dispute queue without profile identity.

        ``limit=None`` uses the summary's ``dispute_limit`` (from the
        build call); ``limit=0`` returns an empty queue.
        """
        if limit is None:
            limit = self.dispute_limit
        if type(limit) is not int or limit < 0:
            raise ValueError("limit: expected non-negative integer")
        if limit == 0:
            return ()
        seen = set()
        queue = []
        for delta in self.deltas:
            if not delta.dispute:
                continue
            key = (delta.frame, delta.category, delta.tag)
            if key in seen:
                continue
            seen.add(key)
            queue.append(delta.blind_entry())
            if len(queue) >= limit:
                break
        return tuple(queue)


def _tag_sets(profiles):
    """Normalize profile -> frame -> category -> iterable tags into sets."""
    normalized = {}
    for profile_name, frames in (profiles or {}).items():
        per_frame = {}
        for frame_key, payload in (frames or {}).items():
            categories = {}
            for category in CATEGORIES:
                tags = (payload or {}).get(category) if isinstance(payload, dict) else None
                if isinstance(tags, dict):
                    categories[category] = set(tags)
                elif isinstance(tags, (list, tuple, set, frozenset)):
                    categories[category] = set(tags)
                else:
                    categories[category] = set()
            per_frame[str(frame_key)] = categories
        normalized[profile_name] = per_frame
    return normalized


def _provenance_source(value):
    if isinstance(value, dict):
        value = value.get("source")
    if not isinstance(value, str) or not value.strip():
        return None
    source = value.split(":")[0].strip()
    return source or None


def _sources_for(profile, frame_key, category, tag, provenance, evidence):
    """(accepted sources, winner sources) for one tag in one profile."""
    if evidence is not None:
        decisions = ((evidence.get(profile) or {}).get(frame_key)) or []
        accepted = []
        winners = []
        for decision in decisions:
            if not isinstance(decision, dict):
                continue
            if decision.get("tag") != tag or decision.get("category") != category:
                continue
            if decision.get("status") != "accepted":
                continue
            source = decision.get("source")
            if not isinstance(source, str) or not source:
                continue
            if source not in accepted:
                accepted.append(source)
            if decision.get("reason") == "merged" and source not in winners:
                winners.append(source)
        return tuple(accepted), tuple(winners)
    if provenance is not None:
        per_profile = (provenance.get(profile) or {}).get(frame_key) or {}
        source = _provenance_source(per_profile.get(tag)) if isinstance(per_profile, dict) else None
        if source:
            return (source,), (source,)
    return (), ()


def _effect(gained, decision):
    if decision == "yes":
        return "better" if gained else "worse"
    if decision == "no":
        return "worse" if gained else "better"
    return "unknown"


def build_deltas(
    baseline,
    profiles,
    *,
    provenance_by_profile=None,
    evidence_by_profile=None,
    human_decisions=None,
    dispute_limit=20,
):
    """Build gained/lost deltas of every other profile against ``baseline``.

    ``human_decisions``: mapping ``(frame, category, tag) -> yes|no|unknown``
    or an iterable of ``((frame, category, tag), decision)`` pairs where
    LATER entries win (the user's last decision has priority).
    """
    if baseline not in (profiles or {}):
        raise ValueError("baseline profile is missing")
    if type(dispute_limit) is not int or dispute_limit < 0:
        raise ValueError("dispute_limit: expected non-negative integer")
    normalized = _tag_sets(profiles)
    decisions = {}
    if human_decisions:
        pairs = human_decisions.items() if isinstance(human_decisions, dict) else human_decisions
        for key, value in pairs:
            if value in ("yes", "no", "unknown"):
                decisions[tuple(key)] = value
    base_frames = normalized[baseline]
    all_frames = set()
    for per_frame in normalized.values():
        all_frames.update(per_frame)
    deltas = []
    unknown_source_count = 0
    source_changed_count = 0
    incomplete = set()
    for candidate in sorted(p for p in normalized if p != baseline):
        cand_frames = normalized[candidate]
        # Only frames present on BOTH sides are comparable; a frame absent
        # on one side is incompleteness, never an empty tag set (which
        # would fabricate losses/gains).
        common = sorted(set(base_frames) & set(cand_frames))
        incomplete.update((set(base_frames) | set(cand_frames)) - set(common))
        for frame_key in common:
            for category in CATEGORIES:
                base_tags = base_frames.get(frame_key, {}).get(category, set())
                cand_tags = cand_frames.get(frame_key, {}).get(category, set())

                def sources_for(tag):
                    sources = {}
                    winners = {}
                    for profile_name in (baseline, candidate):
                        src, win = _sources_for(
                            profile_name, frame_key, category, tag,
                            provenance_by_profile, evidence_by_profile,
                        )
                        sources[profile_name] = src
                        winners[profile_name] = win
                    return sources, winners

                for tag in sorted(base_tags ^ cand_tags):
                    gained = tag in cand_tags
                    sources, winners = sources_for(tag)
                    unknown = False
                    for profile_name in (baseline, candidate):
                        present = tag in (cand_tags if profile_name == candidate else base_tags)
                        if present and not sources[profile_name]:
                            unknown = True
                    if unknown:
                        unknown_source_count += 1
                    deltas.append(
                        TagDelta(
                            frame=frame_key,
                            category=category,
                            tag=tag,
                            gained=gained,
                            sources=sources,
                            winners=winners,
                            source_unknown=unknown,
                            effect=_effect(gained, decisions.get((frame_key, category, tag), "unknown")),
                        )
                    )
                # Unchanged tag, changed source/winner: still a delta.
                for tag in sorted(base_tags & cand_tags):
                    sources, winners = sources_for(tag)
                    if sources[baseline] == sources[candidate] and winners[baseline] == winners[candidate]:
                        continue
                    unknown = not sources[baseline] or not sources[candidate]
                    if unknown:
                        unknown_source_count += 1
                    source_changed_count += 1
                    deltas.append(
                        TagDelta(
                            frame=frame_key,
                            category=category,
                            tag=tag,
                            gained=False,
                            sources=sources,
                            winners=winners,
                            source_unknown=unknown,
                            effect="unknown",
                            changed_source=True,
                        )
                    )
    gained_count = sum(1 for d in deltas if d.gained)
    lost_count = sum(1 for d in deltas if not d.gained and not d.changed_source)
    pairs = max(len(normalized) - 1, 0)
    denominators = {
        "frames": len(all_frames),
        "candidate_profiles": pairs,
        "comparisons": pairs * len(all_frames),
        "deltas": len(deltas),
        "incomplete_frames": len(incomplete),
    }
    return DeltaSummary(
        baseline=baseline,
        deltas=tuple(deltas),
        denominators=denominators,
        gained_count=gained_count,
        lost_count=lost_count,
        unknown_source_count=unknown_source_count,
        source_changed_count=source_changed_count,
        incomplete_frames=tuple(sorted(incomplete)),
        dispute_limit=dispute_limit,
    )

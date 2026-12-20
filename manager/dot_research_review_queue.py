"""Verified adapter from Manager's operator review queue to Dot deltas (3.5).

Wraps the EXISTING operator surface instead of inventing decisions:

- questions come from ``optimizer_review._questions`` (real memory
  trials + feedback targets of this split, ranked/deduped there);
- only identities belonging to the coordinator's allowed attempt
  pairs (and, optionally, allowed frame refs) are kept -- identities
  are derived from ``optimizer_memory._trial_rows`` for those pairs;
- the current user decision is re-read fresh per question through
  ``optimizer_memory.feedback_history`` (review access), so the
  coordinator never acts on a stale snapshot;
- items without a complete binding, or whose fresh decision cannot be
  read, are marked unconfirmed/unbound -- never guessed.

No writes are performed here: recording answers remains the existing
operator endpoint (``record_user`` via the review router by the
operator/coordinator service calling it). The blind output withholds
profile/pair identity.
"""

from __future__ import annotations

from dataclasses import dataclass

from manager import optimizer_data as data
from manager import optimizer_memory as memory
from manager import optimizer_review as review
from manager.optimizer_contract import ContractError


@dataclass(frozen=True)
class ReviewQuestion:
    handle: str
    frame_ref: str
    region: str
    owner: str
    tag: str
    before: bool
    after: bool
    source: str
    outcome: object  # str or None
    decision: str  # yes|no|unknown (fresh from feedback_history)
    confirmed: bool
    unbound: bool

    def blind_entry(self):
        return {
            "handle": self.handle,
            "frame_ref": self.frame_ref,
            "region": self.region,
            "owner": self.owner,
            "tag": self.tag,
            "before": self.before,
            "after": self.after,
            "decision": self.decision,
            "confirmed": self.confirmed,
            "unbound": self.unbound,
        }


def _normalized_pairs(allowed_pairs):
    pairs = set()
    for pair in allowed_pairs or ():
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            a, b = pair
            pairs.add(tuple(sorted((str(a), str(b)))))
    return pairs


def _pair_identities(db, split_id, allowed_pairs):
    """Identities (frame, image, version, region, owner, tag) of allowed pairs."""
    identities = set()
    runs = [r[0] for r in db.execute(
        "SELECT run FROM optimizer_run_splits WHERE split=?", (split_id,)
    ).fetchall()]
    for run_id in runs:
        access = data.AccessContext("memory", split_id, run_id)
        try:
            rows = list(memory._trial_rows(db, access))
        except (data.AccessDenied, data.SplitError):
            continue
        for row, _frozen, deltas, _frames in rows:
            pair = tuple(sorted((str(row["baseline"]), str(row["candidate"]))))
            if pair not in allowed_pairs:
                continue
            for delta in deltas:
                binding = delta.get("binding")
                if not binding or len(binding) != 2:
                    continue  # unbound delta cannot become a question
                identities.add(
                    (delta["frame"], binding[0], binding[1], delta.get("region", ""), delta.get("owner", ""), delta["tag"])
                )
    return identities


def build_review_questions(db, split_id, key, *, allowed_pairs, allowed_frame_refs=None, limit=20):
    """Current operator questions for this cycle's allowed pairs.

    ``allowed_pairs``: iterable of ``(baseline_attempt, candidate_attempt)``
    (order-insensitive pairs). ``allowed_frame_refs``: optional iterable
    of internal frame refs to keep. At most ``limit`` questions are
    returned (pilot blind cap is 20 for the whole pilot; callers pass
    the remaining budget). Sorted deterministically by identity.
    """
    if type(limit) is not int or limit < 0:
        raise ValueError("limit: expected non-negative integer")
    if limit == 0:
        return ()
    pairs = _normalized_pairs(allowed_pairs)
    if not pairs:
        return ()
    allowed_frames = None if allowed_frame_refs is None else {str(r) for r in allowed_frame_refs}
    identities = _pair_identities(db, split_id, pairs)
    access = data.AccessContext("review", split_id)
    questions = []
    for item in review._questions(db, split_id, key):
        identity = item.get("identity")
        if not identity or len(identity) != 6:
            continue
        frame_ref, image, version, region, owner, tag = identity
        if identity not in identities:
            continue
        if allowed_frames is not None and frame_ref not in allowed_frames:
            continue
        unbound = not (image is not None and version is not None)
        decision = "unknown"
        if not unbound:
            try:
                proof = memory.feedback_history(
                    db, access, frame_ref, image=image, version=version, region=region, tag=tag
                )
                decision = proof["decision"]
            except (data.AccessDenied, data.SplitError, ContractError, KeyError, TypeError, ValueError):
                decision = "unknown"
                unbound = True
        comparisons = item.get("comparisons") or [{}]
        first = comparisons[0] if comparisons else {}
        questions.append(
            ReviewQuestion(
                handle=item["id"],
                frame_ref=frame_ref,
                region=region,
                owner=owner,
                tag=tag,
                before=bool(first.get("before", False)),
                after=bool(first.get("after", False)),
                source=str(first.get("source", "unknown")),
                outcome=first.get("outcome"),
                decision=decision,
                confirmed=decision != "unknown" and not unbound,
                unbound=unbound,
            )
        )
    questions.sort(key=lambda q: (q.frame_ref, q.region, q.owner, q.tag))
    return tuple(questions[:limit])


def decisions_by_frame_tag(questions):
    """Confirmed decisions keyed by (frame_ref, tag) for delta mapping.

    The coordinator maps frame refs through its snapshot frame map and
    tags to categories via the candidate tag sets; unconfirmed
    questions are excluded (never fabricated into decisions).
    """
    out = {}
    for question in questions:
        if question.confirmed:
            out[(question.frame_ref, question.tag)] = question.decision
    return out

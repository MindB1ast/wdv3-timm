"""Opaque Dot snapshot projection for the research coordinator (task 2.1).

Builds the anonymized snapshot a Dot turn may see: search plan/snapshot
digest, cache coverage from VERIFIED queue receipts only, memory trial
projections, attempt counts and the pinned method digest -- all linked
by cycle-scoped opaque references. Internal frame refs, file paths,
artifact locations, detector names and raw evidence never leave this
module: the coordinator (3.1) only receives the whitelisted public
dict / paged items, and keeps the bundle object for pagination.

Access discipline: every grant is checked through the real
``OptimizerAPI.run_access(..., search=True)`` (per surface), receipts
are read exclusively via ``optimizer_memory._worker_result`` (hash-
checked), and artifacts are read only through the memory service's
own queue-receipt reader. Closed/search-sealed splits fail closed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from manager import optimizer_data as data
from manager import optimizer_memory as memory
from manager import optimizer_store as store
import copy

from manager.optimizer_contract import (
    ContractError,
    digest as contract_digest,
    profile_digest,
    snapshot_digest,
    validate_cache_summary,
    validate_profile,
)

try:  # api access denial surface (fastapi HTTPException via _deny())
    from fastapi import HTTPException as _HttpDenied
except Exception:  # pragma: no cover - fastapi is a Manager dependency
    _HttpDenied = ()

CONTROL_REF = "control:baseline"
COVERAGE_REF = "coverage:cycle"


class SnapshotAccessError(Exception):
    """Snapshot access was denied or a required service is unavailable."""


def _opaque(cycle_ref, namespace, key):
    digest = hashlib.sha256(f"{cycle_ref}:{namespace}:{key}".encode("utf-8")).hexdigest()
    return f"{namespace}_{digest[:16]}"


@dataclass(frozen=True)
class DotSnapshot:
    cycle_ref: str
    snapshot_digest: str
    baseline_profile_digest: str
    method_digest: object  # str hex or None
    frames: tuple  # public: {"ref", "kind": "frame"}
    positions: tuple  # public: {"ref", "position", "state", "verified", "complete", "missing"}
    memory_items: tuple  # whitelisted trial projections with dot frame refs
    attempt_counts: dict
    planned: tuple = ()  # pre-launch check_cache projection (separate from receipts)
    run_ref: str = ""
    _frame_map: dict = field(default_factory=dict, repr=False)  # internal ref -> dot ref
    _memory_by_frame: dict = field(default_factory=dict, repr=False)
    _memory_by_source: dict = field(default_factory=dict, repr=False)
    _memory_by_tag: dict = field(default_factory=dict, repr=False)
    _memory_by_trial: dict = field(default_factory=dict, repr=False)

    def protocol_refs(self):
        """(inspect_refs, control_refs, known_refs) for dot_research_protocol."""
        inspect_refs = {f["ref"]: "frame" for f in self.frames}
        inspect_refs[COVERAGE_REF] = "coverage"
        for pos in self.positions:
            inspect_refs[pos["ref"]] = "result"
        for entry in self.planned:
            inspect_refs[entry["ref"]] = "result"
        for item in self.memory_items:
            inspect_refs[item["trial_ref"]] = "result"
        for ref in self._memory_by_source:
            inspect_refs[ref] = "source"
        for ref in self._memory_by_tag:
            inspect_refs[ref] = "tag"
        control_refs = frozenset({CONTROL_REF})
        known = frozenset(inspect_refs) | control_refs
        return inspect_refs, control_refs, known

    def to_dict(self):
        """Whitelisted public snapshot for Dot (no internal refs/paths)."""
        return {
            "cycle_ref": self.cycle_ref,
            "snapshot_digest": self.snapshot_digest,
            "baseline_profile_digest": self.baseline_profile_digest,
            "method_digest": self.method_digest,
            "frames": [dict(f) for f in self.frames],
            "coverage": {
                "ref": COVERAGE_REF,
                "frames_total": len(self.frames),
                "positions": [dict(p) for p in self.positions],
            },
            "planned": [dict(p) for p in self.planned],
            "attempt_counts": dict(self.attempt_counts),
            "memory": [dict(item) for item in self.memory_items],
        }

    def inspect(self, ref, page, limit):
        """One bounded page for an inspectable dot reference."""
        if type(page) is not int or page < 1:
            raise SnapshotAccessError("page: expected positive integer")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise SnapshotAccessError("limit: expected integer 1..100")
        frame_refs = {f["ref"] for f in self.frames}
        if ref == COVERAGE_REF:
            items = [dict(p) for p in self.positions]
        elif ref in frame_refs:
            # A declared frame with no deltas is a valid empty page, not an error.
            items = [dict(d) for d in self._memory_by_frame.get(ref, [])]
        elif ref in self._memory_by_source:
            items = [dict(d) for d in self._memory_by_source[ref]]
        elif ref in self._memory_by_tag:
            items = [dict(d) for d in self._memory_by_tag[ref]]
        elif ref in self._memory_by_trial:
            items = [dict(d) for d in self._memory_by_trial[ref]]
        else:
            match = [p for p in self.positions if p["ref"] == ref] or [p for p in self.planned if p["ref"] == ref]
            if not match:
                raise SnapshotAccessError("inspect: unknown reference")
            items = [dict(match[0])]
        start = (page - 1) * limit
        return {
            "ref": ref,
            "page": page,
            "limit": limit,
            "total": len(items),
            "items": items[start : start + limit],
        }


def _planned_projection(api, db, grant_name, run_id, cycle_ref, profiles, *, deadline_at=None):
    """Pre-launch check_cache projection via the real Manager worker.

    Distinct from receipt coverage: this is what the worker *plans* to
    reuse before anything runs. Calls ``api._plan_in_worker`` (which
    itself re-checks run_access(search=True) after the worker read);
    summaries are strictly shape-checked before use.
    """
    _name, access = api.run_access(db, grant_name, run_id, "queue", search=True)
    run = store.run(db, run_id)
    snapshot = data.search_snapshot(db, access.split_id)
    validated = []
    digests = []
    for profile in profiles:
        normalized = validate_profile(copy.deepcopy(profile))
        validated.append(normalized)
        digests.append(profile_digest(normalized))
    options = {} if deadline_at is None else {"deadline_at": deadline_at}
    summaries = api._plan_in_worker(grant_name, access, run, snapshot, validated, **options)
    if not isinstance(summaries, list) or len(summaries) != len(validated):
        raise SnapshotAccessError("planned check_cache: malformed worker summary")
    entries = []
    for dig, summary in zip(digests, summaries):
        validate_cache_summary(summary, "reuse_only")
        entries.append(
            {
                "ref": _opaque(cycle_ref, "plan", f"{run_id}:{dig}"),
                "profile_digest": dig,
                "ready": summary["ready"],
                "estimated_calls": sum(summary["estimated_calls"].values()),
                **{k: summary[k] for k in ("deferred_regions", "invalid_inputs", "missing_resources")},
            }
        )
    return tuple(entries)


def plan_cache_projection(api, grant_name, run_id, cycle_ref, profiles, *, deadline_at=None):
    """Standalone planned check_cache projection (before any launch)."""
    if not isinstance(cycle_ref, str) or not cycle_ref.strip():
        raise SnapshotAccessError("cycle_ref: expected non-empty string")
    if not isinstance(profiles, (list, tuple)) or not profiles:
        raise SnapshotAccessError("profiles: expected non-empty list")
    try:
        with api.catalog.open() as db:
            db.execute("BEGIN")
            return _planned_projection(api, db, grant_name, run_id, cycle_ref, list(profiles),
                                       deadline_at=deadline_at)
    except SnapshotAccessError:
        raise
    except (data.AccessDenied, ContractError, KeyError, TypeError, ValueError):
        raise SnapshotAccessError("planned check_cache denied or unavailable") from None


def build_dot_snapshot(api, grant_name, run_id, cycle_ref, *, memory_limit=20, plan_profiles=None):
    """Build the opaque Dot snapshot for one authorized search run."""
    if not isinstance(cycle_ref, str) or not cycle_ref.strip():
        raise SnapshotAccessError("cycle_ref: expected non-empty string")
    if type(memory_limit) is not int or not 1 <= memory_limit <= 100:
        raise SnapshotAccessError("memory_limit: expected integer 1..100")
    try:
        grants = api.grants
        grant = grants[grant_name]
        conditions = grant["conditions"]
        service = memory.OptimizerMemory(api.catalog)
        with api.catalog.open() as db:
            db.execute("BEGIN")
            _name, access = api.run_access(db, grant_name, run_id, "api", search=True)
            run = store.run(db, run_id)
            snapshot = data.search_snapshot(db, access.split_id)
            snap_digest = snapshot_digest(snapshot)
            profile = store.profile(db, run["profile_id"])["profile"]
            baseline_digest = profile_digest(profile)
            detector_names = {row["name"] for row in profile["detectors"]}

            eligible = data._eligible_frames(db, access.split_id, "search")
            frame_map = {}
            frames_public = []
            frames_by_id = {}
            for frame, internal_ref in eligible:
                # Key by verified pixel identity when available so the same
                # frame across runs of one cycle keeps one dot reference.
                dot_ref = _opaque(cycle_ref, "frame", frame.get("image_sha256") or internal_ref)
                frame_map[internal_ref] = dot_ref
                frames_by_id[frame["id"]] = internal_ref
                frames_public.append({"ref": dot_ref, "kind": "frame"})

            # Cache coverage: ONLY hash-verified queue receipts.
            positions = []
            rows = db.execute(
                "SELECT position,attempt,state FROM optimizer_queue_items WHERE run=? ORDER BY position",
                (run_id,),
            ).fetchall()
            run_ref = _opaque(cycle_ref, "run", run_id)
            for row in rows:
                row = dict(row) if not isinstance(row, dict) else row
                # Unique per (run, position, attempt): two runs of one cycle
                # never share a result reference at the same position.
                result_ref = _opaque(cycle_ref, "result", f"{run_id}:{row['position']}:{row['attempt']}")
                entry = {
                    "ref": result_ref,
                    "run_ref": run_ref,
                    "position": row["position"],
                    "state": row["state"],
                    "attempt_status": None,
                    "receipt": "unavailable",
                    "receipt_verified": False,
                    "ready": False,
                    "complete": None,
                    "missing": None,
                }
                try:
                    attempt, _meta, complete = memory._worker_result(
                        db, run, row["attempt"], frames_by_id, service._read_queue_receipt
                    )
                    complete_refs = {
                        frame_map[frames_by_id[name]] for name in complete if name in frames_by_id
                    }
                    entry["attempt_status"] = attempt.get("status")
                    entry["receipt_verified"] = True
                    entry["complete"] = len(complete_refs)
                    entry["missing"] = len(frames_public) - len(complete_refs)
                    # failed/stopped attempts are NEVER ready, even with a
                    # verified (partial) receipt.
                    if attempt.get("status") == "completed" and len(complete_refs) == len(frames_public):
                        entry["receipt"] = "complete"
                        entry["ready"] = True
                    else:
                        entry["receipt"] = "partial"
                except (ContractError, data.AccessDenied, KeyError, TypeError, ValueError):
                    pass  # no verified receipt: no coverage claim at all
                positions.append(entry)

            method_row = db.execute(
                "SELECT digest FROM optimizer_run_methods WHERE run=?", (run_id,)
            ).fetchone()
            method_digest = method_row["digest"] if method_row else None

            # Memory projection (own run + authorized history runs), remapped.
            _n, mem_access = api.run_access(db, grant_name, run_id, "memory", search=True)
            counts = data.project_memory(db, mem_access)
            history = []
            for uid in grant.get("history") or []:
                try:
                    _hn, prev = api.run_access(db, None, uid, "memory", search=True)
                    history.append(prev)
                except Exception:
                    continue
            trials = memory.search_trials(
                db, mem_access, conditions=conditions, history=history, limit=memory_limit
            )
            memory_items = []
            by_frame = {}
            by_source = {}
            by_tag = {}
            by_trial = {}
            for item in trials.get("items", []):
                trial_ref = _opaque(cycle_ref, "trial", f"{run_id}:{item['trial_ref']}")
                deltas = []
                for delta in item.get("deltas", []):
                    dot_frame = frame_map.get(delta["frame"])
                    if dot_frame is None:
                        continue  # frame outside this snapshot: drop, never leak
                    source = delta.get("source")
                    if source in detector_names:
                        source = "detector"
                    elif source not in ("full", "yolo", "sam", "mixed", "unknown"):
                        source = "unknown"
                    projected = {
                        "frame": dot_frame,
                        "tag": delta["tag"],
                        "added": bool(delta["added"]),
                        "source": source,
                        "effect": delta["effect"],
                        "scope": delta.get("scope", "frame"),
                    }
                    deltas.append(projected)
                    by_frame.setdefault(dot_frame, []).append(projected)
                    by_source.setdefault(_opaque(cycle_ref, "source", source), []).append(projected)
                    by_tag.setdefault(_opaque(cycle_ref, "tag", str(projected["tag"])), []).append(projected)
                projected_item = {
                    "trial_ref": trial_ref,
                    "outcome": item.get("outcome"),
                    "comparable": bool(item.get("comparable")),
                    "deltas": deltas,
                }
                memory_items.append(projected_item)
                by_trial[trial_ref] = deltas

            planned = ()
            if plan_profiles:
                planned = _planned_projection(api, db, grant_name, run_id, cycle_ref, list(plan_profiles))

            return DotSnapshot(
                cycle_ref=cycle_ref,
                snapshot_digest=snap_digest,
                baseline_profile_digest=baseline_digest,
                method_digest=method_digest,
                frames=tuple(frames_public),
                positions=tuple(positions),
                planned=planned,
                run_ref=run_ref,
                memory_items=tuple(memory_items),
                attempt_counts=dict(counts.get("attempt_counts", counts)),
                _frame_map=frame_map,
                _memory_by_frame=by_frame,
                _memory_by_source=by_source,
                _memory_by_tag=by_tag,
                _memory_by_trial=by_trial,
            )
    except SnapshotAccessError:
        raise
    except (data.AccessDenied, ContractError, KeyError, TypeError, ValueError) + ((_HttpDenied,) if isinstance(_HttpDenied, type) else ()):
        raise SnapshotAccessError("snapshot access denied or unavailable") from None


def build_cycle_snapshot(api, runs, cycle_ref, *, memory_limit=20, plan_profiles=None):
    """Merge per-run snapshots of one cycle (two runs share no references).

    ``runs`` is a non-empty sequence of ``(grant_name, run_id)`` pairs (or
    mappings with those keys). Every run is access-checked independently
    via :func:`build_dot_snapshot`; frames deduplicate by pixel identity.
    """
    if not isinstance(runs, (list, tuple)) or not runs:
        raise SnapshotAccessError("runs: expected non-empty sequence")
    singles = []
    for entry in runs:
        if isinstance(entry, dict):
            grant_name, run_id = entry["grant_name"], entry["run_id"]
        else:
            grant_name, run_id = entry
        singles.append(
            build_dot_snapshot(
                api, grant_name, run_id, cycle_ref,
                memory_limit=memory_limit, plan_profiles=plan_profiles,
            )
        )
    frames = {}
    for snap in singles:
        for frame in snap.frames:
            frames.setdefault(frame["ref"], frame)
    by_frame, by_source, by_tag, by_trial = {}, {}, {}, {}
    for target, source_map in (
        (by_frame, "_memory_by_frame"),
        (by_source, "_memory_by_source"),
        (by_tag, "_memory_by_tag"),
        (by_trial, "_memory_by_trial"),
    ):
        for snap in singles:
            for key, items in getattr(snap, source_map).items():
                target.setdefault(key, []).extend(items)
    counts = {}
    for snap in singles:
        for key, value in snap.attempt_counts.items():
            if type(value) is int:
                counts[key] = counts.get(key, 0) + value
    method_digests = {snap.method_digest for snap in singles}
    frame_map = {}
    for snap in singles:
        frame_map.update(snap._frame_map)
    return DotSnapshot(
        cycle_ref=cycle_ref,
        snapshot_digest=contract_digest({"runs": sorted(s.snapshot_digest for s in singles)}),
        baseline_profile_digest=singles[0].baseline_profile_digest,
        method_digest=next(iter(method_digests)) if len(method_digests) == 1 else None,
        frames=tuple(frames.values()),
        positions=tuple(p for s in singles for p in s.positions),
        planned=tuple(p for s in singles for p in s.planned),
        run_ref="",
        memory_items=tuple(i for s in singles for i in s.memory_items),
        attempt_counts=counts,
        _frame_map=frame_map,
        _memory_by_frame=by_frame,
        _memory_by_source=by_source,
        _memory_by_tag=by_tag,
        _memory_by_trial=by_trial,
    )

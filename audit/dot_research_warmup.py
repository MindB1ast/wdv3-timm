"""Operator warmup driver for tasks 4.1.3-4.1.4 (offline-safe).

One-shot, confirmation-gated execution over the four authorized
``search`` frames of an already-sealed split:

1. build the A-F pilot plan (stock contract ops, pinned values);
2. verify local model pins (CAFormer B36 + person/face YOLO files,
   hashes must match the profile pins -- no downloads, no SAM);
3. require an exact operator confirmation of the computed plan
   digest (snapshot, pins, split, versions, settings fingerprint and
   finite limits are all bound into it) before anything executes;
4. memory-reserve preflight via the stock low-RAM monitor;
5. ONE shared staged_cpu series for all profiles (common evidence
   keys computed once) in monitored subprocesses. Before the run, an
   estimate phase checks planned calls against the remaining finite
   budget; during the run, a group guard re-verifies access/deadline
   and reserves each real group's cost (including model load) and
   its exact unique ``wd_crop`` count BEFORE delegating -- deferred
   geometry keys are never trusted as crop counts. Costs are durable
   in an exclusively-locked journal: an interrupted warmup blocks
   any repeat under the same confirmation (no auto-retry);
6. separately verify readiness with reuse_only (24/24 cells, zero
   model calls) -- never conflating warmup with readiness.

Default mode is dry-run planning only via CLI unless
``--confirm-plan-digest`` matches exactly. ``--check-only`` reuses the
same confirmation gate and never computes evidence (no auto-warmup).
No execution is possible without a journal file.

Run (operator):
  python -m audit.dot_research_warmup --catalog <data> --split <id> \\
      --baseline-profile profile.json --bounds bounds.json \\
      --settings worker-settings.json            # dry-run: prints digest
  python -m audit.dot_research_warmup ... --confirm-plan-digest <digest>
  python -m audit.dot_research_warmup ... --check-only --confirm-plan-digest <digest>
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from manager.dot_research_pilot import LETTERS, PilotError, build_pilot_profiles
from manager.optimizer_contract import digest, profile_digest, snapshot_digest

EXPECTED_PERSON_FILE = "person_yolov8s-seg.pt"
EXPECTED_FACE_FILE = "face_yolov9c.pt"
MIN_RESERVE_MIB = 768
MAX_TREE_LIMIT_MIB = 4608
_REQUIRED_COUNTERS = {"wd_load", "wd_inference", "yolo_load", "yolo_inference", "sam_inference"}
# Conservative accounting for the interrupted first attempt (38.8 s by
# journal ts, 10 calls reserved, 5 confirmed, full spend unknown): a
# continuation deducts the full reservation + rounded-up seconds from
# the original totals instead of trusting confirmed actuals.
_CONTINUATION_PRIOR_RESERVED_CALLS = 10
_CONTINUATION_PRIOR_SECONDS = 39.0


def _expected_continuation_digest(plan_digest, journal_path, confirmed_keys, prior_reason):
    """One-time continuation token bound to the previous interrupted
    journal bytes, the plan digest and the confirmed evidence keys."""
    try:
        journal_sha = hashlib.sha256(Path(journal_path).read_bytes()).hexdigest()
    except OSError:
        journal_sha = hashlib.sha256(b"").hexdigest()
    token = digest({
        "op": "warmup_continuation_authorization",
        "plan_digest": plan_digest,
        "journal_sha256": journal_sha,
        "confirmed_evidence_keys": sorted(confirmed_keys or []),
        "prior_reserved_calls": _CONTINUATION_PRIOR_RESERVED_CALLS,
        "prior_seconds": _CONTINUATION_PRIOR_SECONDS,
        "prior_interrupted_reason": prior_reason,
    })
    return token, journal_sha


class WarmupBlocked(Exception):
    """Operational block with a safe reason code (no paths/payloads)."""

    def __init__(self, reason, *, guard=None, inner_report=None):
        super().__init__(reason)
        self.reason = reason
        self.guard = guard
        self.inner_report = inner_report


@dataclass(frozen=True)
class WarmupLimits:
    max_wall_seconds: float = 1800.0
    max_compute_seconds: float = 1200.0
    max_model_calls: int = 200
    max_regions_total: int = 512
    reserve_mib: int = 768
    tree_limit_mib: int = 4608

    def __post_init__(self):
        for name in ("max_wall_seconds", "max_compute_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise WarmupBlocked(f"limit_{name}")
        for name in ("max_model_calls", "max_regions_total", "reserve_mib", "tree_limit_mib"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise WarmupBlocked(f"limit_{name}")
        # Immutable guardrails: reserve can only grow, tree cap can only shrink.
        if self.reserve_mib < MIN_RESERVE_MIB:
            raise WarmupBlocked("limit_reserve_mib_below_minimum")
        if self.tree_limit_mib > MAX_TREE_LIMIT_MIB:
            raise WarmupBlocked("limit_tree_limit_mib_above_maximum")

    def to_dict(self):
        return {
            "max_wall_seconds": self.max_wall_seconds,
            "max_compute_seconds": self.max_compute_seconds,
            "max_model_calls": self.max_model_calls,
            "max_regions_total": self.max_regions_total,
            "reserve_mib": self.reserve_mib,
            "tree_limit_mib": self.tree_limit_mib,
        }


@dataclass(frozen=True)
class WarmupReport:
    status: str  # dry_run|warmed|ready_24|blocked|incomplete
    reasons: tuple = ()
    plan_digest: str = ""
    snapshot_digest: str = ""
    cells_present: int = 0
    cells_total: int = 0
    model_calls_total: int = 0
    compute_seconds_total: float = 0.0
    profiles_completed: tuple = ()
    pins_verified: bool = False
    estimates: tuple = ()
    evidence_new: tuple = ()
    evidence_reused: tuple = ()
    telemetry: object = None
    guard: object = None
    inner_report: object = None

    def to_dict(self):
        return {
            "status": self.status,
            "reasons": list(self.reasons),
            "plan_digest": self.plan_digest,
            "snapshot_digest": self.snapshot_digest,
            "cells_present": self.cells_present,
            "cells_total": self.cells_total,
            "model_calls_total": self.model_calls_total,
            "compute_seconds_total": round(float(self.compute_seconds_total), 3),
            "profiles_completed": list(self.profiles_completed),
            "pins_verified": self.pins_verified,
            "estimates": [dict(e) for e in self.estimates],
            "evidence_new": list(self.evidence_new),
            "evidence_reused": list(self.evidence_reused),
            "telemetry": self.telemetry,
            "guard": self.guard,
            "inner_report": self.inner_report,
        }


def _default_digest_fn(path):
    from Scripts.inference_plan import file_digest

    return file_digest(Path(path))


def _default_versions_fn(settings):
    from Scripts.optimizer_versions import observed_versions

    return observed_versions(settings)


def _verify_pins(baseline_profile, worker_settings, digest_fn, person_detector, face_detector):
    tagger = baseline_profile["tagger"]
    model_key = str(tagger.get("model") or "")
    if "caformer" not in model_key.lower() or "b36" not in model_key.lower():
        raise WarmupBlocked("tagger_not_caformer_b36")
    wd_models = worker_settings.get("wd_models") or {}
    entry = wd_models.get(model_key)
    if entry is None:
        raise WarmupBlocked("tagger_unmapped")
    root = Path(entry)
    weights = root / "model.safetensors" if root.is_dir() else root
    labels = (root / "selected_tags.csv") if root.is_dir() else (root.parent / "selected_tags.csv")
    if not weights.is_file() or digest_fn(weights) != tagger.get("weights_sha256"):
        raise WarmupBlocked("tagger_weights_pin")
    if not labels.is_file() or digest_fn(labels) != tagger.get("labels_sha256"):
        raise WarmupBlocked("tagger_labels_pin")
    yolo_models = worker_settings.get("yolo_models") or {}
    pins = {}
    for detector, expected_file in ((person_detector, EXPECTED_PERSON_FILE), (face_detector, EXPECTED_FACE_FILE)):
        row = next((d for d in baseline_profile["detectors"] if d["name"] == detector), None)
        if row is None:
            raise WarmupBlocked(f"detector_missing:{detector}")
        resolved = yolo_models.get(row["model_path"])
        if resolved is None:
            raise WarmupBlocked(f"detector_unmapped:{detector}")
        path = Path(resolved)
        if path.name != expected_file:
            raise WarmupBlocked(f"detector_file:{detector}")
        if not path.is_file() or digest_fn(path) != row.get("model_sha256"):
            raise WarmupBlocked(f"detector_pin:{detector}")
        pins[detector] = row["model_sha256"]
    return {
        "tagger_weights": tagger["weights_sha256"],
        "tagger_labels": tagger["labels_sha256"],
        **pins,
    }


def _default_snapshot_loader(catalog_path, split_id):
    from manager.catalog import Catalog
    from manager import optimizer_data as data

    catalog = Catalog(Path(catalog_path))
    with catalog.open() as db:
        data.assert_search_open(db, split_id)
        return data.search_snapshot(db, split_id)


def _default_memory_preflight(limits):
    from Scripts.low_ram_monitor import LowRamLimits, LowRamMonitor

    monitor = LowRamMonitor(
        LowRamLimits(reserve_mib=limits.reserve_mib, tree_limit_mib=limits.tree_limit_mib)
    )
    monitor.preflight()
    return True


def _valid_int(value, *, minimum=0):
    return type(value) is int and value >= minimum


def _validate_estimate(summary):
    if not isinstance(summary, dict):
        return False
    by_stage = summary.get("estimated_by_stage")
    return (
        _valid_int(summary.get("estimated_calls_total"))
        and isinstance(by_stage, dict)
        and all(isinstance(k, str) and _valid_int(v) for k, v in by_stage.items())
        and _valid_int(summary.get("deferred_regions"))
        and isinstance(summary.get("profiles_ready"), dict)
        and all(k in LETTERS and type(v) is bool for k, v in summary["profiles_ready"].items())
    )


def _validate_batch_summary(summary, expected_ids):
    """Strict shape for warmup/check batch summaries (no zero-filling)."""
    if not isinstance(summary, dict):
        return False
    per_profile = summary.get("per_profile")
    if not isinstance(per_profile, dict) or set(per_profile) != set(LETTERS):
        return False
    if not _valid_int(summary.get("model_calls_total")):
        return False
    total_seconds = summary.get("total_seconds")
    if isinstance(total_seconds, bool) or not isinstance(total_seconds, (int, float)):
        return False
    if not math.isfinite(float(total_seconds)) or float(total_seconds) < 0:
        return False
    guard = summary.get("guard")
    if guard is not None:
        if not isinstance(guard, dict) or not _valid_int(guard.get("reserved_calls")) or not _valid_int(guard.get("reserved_crops")):
            return False
        if not isinstance(guard.get("loaders"), list) or not isinstance(guard.get("groups_checked"), int):
            return False
        for key in ("actual_calls", "actual_crops", "groups_executed"):
            if key in guard and not _valid_int(guard.get(key)):
                return False
    if summary.get("inner_report") is not None and not isinstance(summary.get("inner_report"), dict):
        return False
    for letter in LETTERS:
        row = per_profile[letter]
        if not isinstance(row, dict):
            return False
        if type(row.get("complete")) is not bool:
            return False
        if not _valid_int(row.get("frames_complete")) or not _valid_int(row.get("evidence_refs")):
            return False
        for key in ("complete_frame_ids", "evidence_frame_ids", "evidence_keys", "sources_present"):
            value = row.get(key)
            if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
                return False
        if row["complete"] and set(row["complete_frame_ids"]) != set(expected_ids):
            return False
    telemetry = summary.get("telemetry")
    if telemetry is not None:
        if not isinstance(telemetry, dict):
            return False
        for key in ("samples", "min_available_bytes", "peak_private_bytes"):
            value = telemetry.get(key)
            if value is not None and not _valid_int(value):
                return False
    return True


@contextmanager
def _journal_lock(journal_path):
    """Exclusive interprocess lock guarding one warmup run per journal."""
    lock_path = Path(str(journal_path) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = None
    import os

    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            except OSError:
                raise WarmupBlocked("journal_locked") from None
            try:
                yield
            finally:
                try:
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl

            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise WarmupBlocked("journal_locked") from None
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        if fd is not None:
            os.close(fd)


def _journal_read(path):
    if path is None or not Path(path).is_file():
        return []
    events = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except Exception:
            raise WarmupBlocked("journal_corrupt") from None
        if not isinstance(event, dict) or not isinstance(event.get("event"), str):
            raise WarmupBlocked("journal_corrupt")
        events.append(event)
    return events


def _journal_append(path, event):
    journal_path = Path(path)
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    with journal_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")
        fh.flush()
        try:
            import os

            os.fsync(fh.fileno())
        except OSError:
            pass


def run_warmup(
    *,
    catalog_path=None,
    split_id=None,
    baseline_profile,
    bounds,
    worker_settings,
    limits=None,
    confirm_digest=None,
    continuation_digest=None,
    check_only=False,
    dry_run=False,
    executor_factory=None,
    memory_preflight=None,
    digest_fn=None,
    snapshot_loader=None,
    versions_fn=None,
    journal_path=None,
    person_detector="person",
    face_detector="face",
    clock=time.monotonic,
):
    """Plan, gate and (confirmed) warmup/check the A-F series. Fail closed.

    ``executor_factory(profiles, frames, operation, timeout_s=...)`` is
    called with all six profiles per phase (shared staged series);
    operation is ``estimate`` | ``warmup`` | ``check``. Refuses to run
    without an exclusively-locked journal.
    """
    limits = limits or WarmupLimits()
    if journal_path is None:
        return WarmupReport(status="blocked", reasons=("journal_required",))
    try:
        with _journal_lock(journal_path):
            return _run_warmup_locked(
                catalog_path=catalog_path,
                split_id=split_id,
                baseline_profile=baseline_profile,
                bounds=bounds,
                worker_settings=worker_settings,
                limits=limits,
                confirm_digest=confirm_digest,
                continuation_digest=continuation_digest,
                check_only=check_only,
                dry_run=dry_run,
                executor_factory=executor_factory,
                memory_preflight=memory_preflight,
                digest_fn=digest_fn,
                snapshot_loader=snapshot_loader,
                versions_fn=versions_fn,
                journal_path=journal_path,
                person_detector=person_detector,
                face_detector=face_detector,
                clock=clock,
            )
    except WarmupBlocked as exc:
        return WarmupReport(
            status="blocked", reasons=(exc.reason,),
            guard=exc.guard, inner_report=exc.inner_report,
        )


def _run_warmup_locked(
    *,
    catalog_path,
    split_id,
    baseline_profile,
    bounds,
    worker_settings,
    limits,
    confirm_digest,
    continuation_digest,
    check_only,
    dry_run,
    executor_factory,
    memory_preflight,
    digest_fn,
    snapshot_loader,
    versions_fn,
    journal_path,
    person_detector,
    face_detector,
    clock,
):
    digest_fn = digest_fn or _default_digest_fn
    loader = snapshot_loader or (lambda: _default_snapshot_loader(catalog_path, split_id))
    try:
        snapshot = loader()
    except Exception:
        return WarmupReport(status="blocked", reasons=("snapshot_unavailable",))
    frames = snapshot.get("frames") if isinstance(snapshot, dict) else None
    frame_rows = [
        {"id": str(f["id"]), "image_sha256": f["image_sha256"]}
        for f in (frames or [])
        if isinstance(f, dict) and isinstance(f.get("id"), str) and isinstance(f.get("image_sha256"), str)
    ]
    if len(frames or []) != 4 or len(frame_rows) != 4 or len({f["id"] for f in frame_rows}) != 4:
        return WarmupReport(status="blocked", reasons=("frames_not_four_unique",))
    expected_ids = frozenset(f["id"] for f in frame_rows)
    try:
        snap_digest = snapshot_digest(snapshot)
    except Exception:
        return WarmupReport(status="blocked", reasons=("snapshot_unavailable",))
    try:
        profiles = build_pilot_profiles(
            baseline_profile, bounds, person_detector=person_detector, face_detector=face_detector
        )
    except PilotError:
        return WarmupReport(status="blocked", reasons=("plan_invalid",), snapshot_digest=snap_digest)
    try:
        pins = _verify_pins(baseline_profile, worker_settings, digest_fn, person_detector, face_detector)
    except WarmupBlocked as exc:
        return WarmupReport(status="blocked", reasons=(exc.reason,), snapshot_digest=snap_digest)
    try:
        versions_settings = {
            k: v for k, v in (worker_settings or {}).items()
            if k not in ("dataset_root", "store_path", "mode")
        }
        versions_digest = digest((versions_fn or _default_versions_fn)(versions_settings))
    except Exception:
        return WarmupReport(status="blocked", reasons=("versions_unavailable",), snapshot_digest=snap_digest)
    settings_fingerprint = digest(
        {
            "wd_keys": sorted((worker_settings.get("wd_models") or {}).keys()),
            "yolo_keys": sorted((worker_settings.get("yolo_models") or {}).keys()),
            "dataset_root_sha": hashlib.sha256(str(worker_settings.get("dataset_root", "")).encode()).hexdigest(),
            "store_path_sha": hashlib.sha256(str(worker_settings.get("store_path", "")).encode()).hexdigest(),
        }
    )
    plan_digest = digest(
        {
            "snapshot_digest": snap_digest,
            "split_digest": hashlib.sha256(str(split_id).encode()).hexdigest(),
            "versions_digest": versions_digest,
            "settings_fingerprint": settings_fingerprint,
            "profiles": {letter: profile_digest(profiles[letter]) for letter in LETTERS},
            "pins": pins,
            "limits": limits.to_dict(),
            "frames_count": len(frame_rows),
        }
    )
    base = dict(plan_digest=plan_digest, snapshot_digest=snap_digest, cells_total=24, pins_verified=True)
    try:
        prior = [e for e in _journal_read(journal_path) if e.get("plan_digest") == plan_digest]
    except WarmupBlocked as exc:
        return WarmupReport(status="blocked", reasons=(exc.reason,), **base)
    warmup_completed = next((e for e in prior if e.get("event") == "warmup_completed"), None)
    warmup_started = any(e.get("event") == "warmup_started" for e in prior)
    prior_evidence = set()
    for event in prior:
        if event.get("event") == "warmup_completed":
            prior_evidence.update(event.get("evidence_keys") or [])
    prior_interrupted = next(
        (e for e in reversed(prior) if e.get("event") == "warmup_interrupted"), None
    )
    continuation_used = any(e.get("event") == "continuation_authorized" for e in prior)
    continuation_mode = False
    if warmup_started and warmup_completed is None and not check_only:
        if not continuation_digest:
            return WarmupReport(status="blocked", reasons=("uncertain_previous_run",), **base)
        if continuation_used:
            return WarmupReport(status="blocked", reasons=("continuation_already_used",), **base)
        if prior_interrupted is None:
            return WarmupReport(status="blocked", reasons=("continuation_not_applicable",), **base)
        continuation_mode = True
    elif continuation_digest and not dry_run:
        return WarmupReport(status="blocked", reasons=("continuation_not_applicable",), **base)

    if dry_run:
        estimates = ()
        if executor_factory is not None:
            try:
                summary = executor_factory(
                    profiles, frame_rows, "estimate", timeout_s=float(limits.max_wall_seconds)
                )
            except Exception:
                return WarmupReport(status="blocked", reasons=("estimate_unavailable",), **base)
            if not _validate_estimate(summary):
                return WarmupReport(status="blocked", reasons=("estimate_invalid",), **base)
            estimates = tuple(
                {
                    "profile": letter,
                    "estimated_calls": summary["estimated_by_stage"],
                    "estimated_calls_total": summary["estimated_calls_total"],
                    "deferred_regions": summary["deferred_regions"],
                }
                for letter in LETTERS
                if letter in summary.get("profiles_ready", {})
            )
        return WarmupReport(status="dry_run", estimates=estimates, **base)
    if not confirm_digest or confirm_digest != plan_digest:
        return WarmupReport(status="blocked", reasons=("confirmation_missing",), **base)
    if executor_factory is None:
        return WarmupReport(status="blocked", reasons=("executor_unavailable",), **base)
    preflight = memory_preflight or (lambda: _default_memory_preflight(limits))
    try:
        if preflight() is not True:
            raise WarmupBlocked("memory_below_reserve")
    except WarmupBlocked as exc:
        return WarmupReport(status="blocked", reasons=(exc.reason,), **base)
    except Exception:
        return WarmupReport(status="blocked", reasons=("memory_telemetry_unavailable",), **base)

    # One-time continuation: validate the token bound to the previous
    # interrupted journal and append-only record it BEFORE execution
    # (still under the journal lock). The prior attempt's full reserved
    # calls + rounded-up seconds are deducted from the original totals.
    continuation_active = False
    if continuation_mode:
        expected_token, journal_sha = _expected_continuation_digest(
            plan_digest, journal_path, sorted(prior_evidence),
            prior_interrupted.get("reason") if prior_interrupted else None,
        )
        if continuation_digest != expected_token:
            return WarmupReport(status="blocked", reasons=("continuation_digest_mismatch",), **base)
        _journal_append(journal_path, {
            "event": "continuation_authorized", "plan_digest": plan_digest, "ts": time.time(),
            "continuation_digest": expected_token, "journal_sha256_before": journal_sha,
            "confirmed_evidence_keys": sorted(prior_evidence),
            "prior_reserved_calls": _CONTINUATION_PRIOR_RESERVED_CALLS,
            "prior_seconds": _CONTINUATION_PRIOR_SECONDS,
            "prior_interrupted_reason": prior_interrupted.get("reason") if prior_interrupted else None,
            "prior_confirmed_actual_calls": (prior_interrupted.get("guard") or {}).get("actual_calls")
            if prior_interrupted else None,
        })
        continuation_active = True

    started = clock() - (_CONTINUATION_PRIOR_SECONDS if continuation_active else 0.0)
    calls_total = _CONTINUATION_PRIOR_RESERVED_CALLS if continuation_active else 0
    seconds_total = _CONTINUATION_PRIOR_SECONDS if continuation_active else 0.0
    telemetry = None

    def remaining_timeout():
        return min(
            limits.max_wall_seconds - (clock() - started),
            limits.max_compute_seconds - seconds_total,
        )

    def call_factory(operation):
        timeout_s = remaining_timeout()
        if timeout_s <= 0:
            raise WarmupBlocked("limit_exceeded_prework")
        return executor_factory(profiles, frame_rows, operation, timeout_s=float(timeout_s))

    def blocked(reason, *, cells=0, completed=(), evidence_new=(), evidence_reused=(), guard=None, inner_report=None):
        return WarmupReport(
            status="blocked",
            reasons=(reason,),
            cells_present=cells,
            model_calls_total=calls_total,
            compute_seconds_total=seconds_total,
            profiles_completed=tuple(completed),
            evidence_new=tuple(evidence_new),
            evidence_reused=tuple(evidence_reused),
            telemetry=telemetry,
            guard=guard,
            inner_report=inner_report,
            **base,
        )

    if not check_only and warmup_completed is None:
        # --- Estimate phase: hard pre-work prohibition ------------------
        try:
            estimate = call_factory("estimate")
        except WarmupBlocked as exc:
            return blocked(exc.reason, guard=exc.guard, inner_report=exc.inner_report)
        except Exception:
            return blocked("estimate_unavailable")
        if not _validate_estimate(estimate):
            return blocked("estimate_invalid")
        if estimate["estimated_calls_total"] > limits.max_model_calls - calls_total:
            return blocked("estimate_exceeds_limits")
        _journal_append(
            journal_path,
            {"event": "warmup_started", "plan_digest": plan_digest, "ts": time.time(),
             "estimated_calls": estimate["estimated_calls_total"],
             "deferred_regions": estimate["deferred_regions"]},
        )
        # --- Warmup phase: ONE shared staged series ---------------------
        try:
            summary = call_factory("warmup")
        except WarmupBlocked as exc:
            _journal_append(journal_path, {"event": "warmup_interrupted", "plan_digest": plan_digest,
                                           "ts": time.time(), "reason": exc.reason,
                                           "guard": exc.guard,
                                           "inner_report": exc.inner_report,
                                           "actual_calls": (exc.guard or {}).get("actual_calls"),
                                           "confirmed_actual_calls": (exc.guard or {}).get("actual_calls")})
            return blocked(exc.reason, guard=exc.guard, inner_report=exc.inner_report)
        except Exception:
            _journal_append(journal_path, {"event": "warmup_interrupted", "plan_digest": plan_digest,
                                           "ts": time.time(), "reason": "executor_error"})
            return WarmupReport(
                status="incomplete", reasons=("executor_error",), cells_present=0,
                model_calls_total=calls_total, compute_seconds_total=seconds_total, **base,
            )
        if not _validate_batch_summary(summary, expected_ids):
            _journal_append(journal_path, {"event": "warmup_interrupted", "plan_digest": plan_digest,
                                           "ts": time.time(), "reason": "executor_summary_invalid",
                                           "guard": summary.get("guard") if isinstance(summary, dict) else None,
                                           "inner_report": _sanitize_inner_projection(
                                               summary.get("inner_report")) if isinstance(summary, dict) else None})
            return WarmupReport(
                status="incomplete", reasons=("executor_summary_invalid",), cells_present=0,
                model_calls_total=calls_total, compute_seconds_total=seconds_total,
                guard=summary.get("guard") if isinstance(summary, dict) else None,
                inner_report=_sanitize_inner_projection(
                    summary.get("inner_report")) if isinstance(summary, dict) else None,
                **base,
            )
        telemetry = summary.get("telemetry")
        calls_total += summary["model_calls_total"]
        seconds_total += float(summary["total_seconds"])
        if (
            calls_total > limits.max_model_calls
            or seconds_total > limits.max_compute_seconds
            or (clock() - started) > limits.max_wall_seconds
        ):
            _journal_append(journal_path, {"event": "warmup_interrupted", "plan_digest": plan_digest,
                                           "ts": time.time(), "reason": "limit_exceeded"})
            return blocked("limit_exceeded")
        # Per-profile completeness + evidence + D independence, in order.
        completed = []
        evidence_keys = set()
        for letter in LETTERS:
            row = summary["per_profile"][letter]
            evidence_keys.update(row["evidence_keys"])
            ok = (
                row["complete"] is True
                and set(row["complete_frame_ids"]) == set(expected_ids)
                and set(row["evidence_frame_ids"]) == set(expected_ids)
            )
            if letter == "D":
                ok = ok and row["sources_present"] == ["face"]
            if not ok:
                reason = "d_source_mismatch" if letter == "D" and row["complete"] else f"warmup_incomplete:{letter}"
                _journal_append(journal_path, {"event": "warmup_interrupted", "plan_digest": plan_digest,
                                               "ts": time.time(), "reason": reason})
                return WarmupReport(
                    status="incomplete", reasons=(reason,),
                    cells_present=sum(summary["per_profile"][l]["frames_complete"] for l in completed),
                    model_calls_total=calls_total, compute_seconds_total=seconds_total,
                    profiles_completed=tuple(completed), telemetry=telemetry, **base,
                )
            completed.append(letter)
        evidence_new = sorted(evidence_keys - prior_evidence)
        evidence_reused = sorted(evidence_keys & prior_evidence)
        _journal_append(
            journal_path,
            {"event": "warmup_completed", "plan_digest": plan_digest, "ts": time.time(),
             "model_calls_total": calls_total, "compute_seconds_total": seconds_total,
             "evidence_keys": sorted(evidence_keys),
             "evidence_new": evidence_new, "evidence_reused": evidence_reused},
        )
        if not check_only:
            return WarmupReport(
                status="warmed", cells_present=24,
                model_calls_total=calls_total, compute_seconds_total=seconds_total,
                profiles_completed=tuple(completed),
                evidence_new=tuple(evidence_new), evidence_reused=tuple(evidence_reused),
                telemetry=telemetry, guard=summary.get("guard"),
                inner_report=summary.get("inner_report"), **base,
            )
    else:
        evidence_new = ()
        evidence_reused = ()
        if warmup_completed is not None:
            evidence_reused = tuple(warmup_completed.get("evidence_keys") or [])
            calls_total = int(warmup_completed.get("model_calls_total") or 0)
            seconds_total = float(warmup_completed.get("compute_seconds_total") or 0.0)
            if not check_only:
                return WarmupReport(
                    status="warmed", cells_present=24,
                    model_calls_total=calls_total, compute_seconds_total=seconds_total,
                    profiles_completed=tuple(LETTERS),
                    evidence_new=(), evidence_reused=evidence_reused,
                    telemetry=telemetry, **base,
                )

    # --- Check phase (reuse_only, shared series, zero model calls) -----
    try:
        summary = call_factory("check")
    except WarmupBlocked as exc:
        return blocked(exc.reason, guard=exc.guard, inner_report=exc.inner_report)
    except Exception:
        return blocked("executor_error")
    if not _validate_batch_summary(summary, expected_ids):
        return WarmupReport(
            status="incomplete", reasons=("executor_summary_invalid",),
            model_calls_total=calls_total, compute_seconds_total=seconds_total,
            guard=summary.get("guard") if isinstance(summary, dict) else None,
            inner_report=_sanitize_inner_projection(
                summary.get("inner_report")) if isinstance(summary, dict) else None,
            **base,
        )
    telemetry = summary.get("telemetry") or telemetry
    check_calls = summary["model_calls_total"]
    cells = 0
    completed = []
    for letter in LETTERS:
        row = summary["per_profile"][letter]
        ok = (
            row["complete"] is True
            and set(row["complete_frame_ids"]) == set(expected_ids)
            and set(row["evidence_frame_ids"]) == set(expected_ids)
        )
        if letter == "D":
            ok = ok and row["sources_present"] == ["face"]
        if not ok:
            reason = "d_source_mismatch" if letter == "D" and row["complete"] else f"reuse_not_ready:{letter}"
            return WarmupReport(
                status="incomplete", reasons=(reason,), cells_present=cells,
                model_calls_total=calls_total + check_calls,
                compute_seconds_total=seconds_total + float(summary["total_seconds"]),
                profiles_completed=tuple(completed), telemetry=telemetry, guard=summary.get("guard"), **base,
            )
        cells += row["frames_complete"]
        completed.append(letter)
    if check_calls != 0:
        return WarmupReport(
            status="blocked", reasons=("reuse_model_calls_nonzero",), cells_present=cells,
            model_calls_total=calls_total + check_calls,
            compute_seconds_total=seconds_total + float(summary["total_seconds"]),
            profiles_completed=tuple(completed), telemetry=telemetry, guard=summary.get("guard"), **base,
        )
    return WarmupReport(
        status="ready_24", cells_present=cells,
        model_calls_total=calls_total,
        compute_seconds_total=seconds_total + float(summary["total_seconds"]),
        profiles_completed=tuple(completed),
        evidence_new=tuple(evidence_new), evidence_reused=tuple(evidence_reused),
        telemetry=telemetry, guard=summary.get("guard"), **base,
    )


def _safe_code(value):
    """Short lowercase reason/status code only; anything else (paths,
    free text, stderr) is discarded rather than propagated."""
    if not isinstance(value, str):
        return None
    code = value.strip().lower()
    if not code or len(code) > 64 or not re.fullmatch(r"[a-z0-9_.\-]+", code):
        return None
    return code


def _int_or_none(value):
    return value if type(value) is int and value >= 0 else None


def _float_or_none(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) and result >= 0 else None


def _project_monitor(value):
    """Safe monitor projection: codes/counts/aggregates only -- no phase
    names, model names, pids, diagnosis text or paths."""
    if not isinstance(value, dict):
        return None
    overall_raw = value.get("overall") if isinstance(value.get("overall"), dict) else {}
    models_raw = value.get("models")
    if isinstance(models_raw, dict):
        loads_total = 0
        calls_total = 0
        models_ok = True
        for entry in models_raw.values():
            if not isinstance(entry, dict):
                models_ok = False
                break
            loads = _int_or_none(entry.get("loads"))
            calls = _int_or_none(entry.get("calls"))
            if loads is None or calls is None:
                models_ok = False
                break
            loads_total += loads
            calls_total += calls
        if not models_ok:
            loads_total = calls_total = None
    else:
        loads_total = _int_or_none(value.get("models_loads_total"))
        calls_total = _int_or_none(value.get("models_calls_total"))
    phases_raw = value.get("phases")
    phases_count = len(phases_raw) if isinstance(phases_raw, list) else _int_or_none(value.get("phases_count"))
    return {
        "status": _safe_code(value.get("status")),
        "stop_reason": _safe_code(value.get("stop_reason")),
        "samples": _int_or_none(value.get("samples")),
        "returncode": value.get("returncode") if type(value.get("returncode")) is int else None,
        "started": value.get("started") if isinstance(value.get("started"), bool) else None,
        "overall": {
            "elapsed_seconds": _float_or_none(overall_raw.get("elapsed_seconds")),
            "peak_private_bytes": _int_or_none(overall_raw.get("peak_private_bytes")),
            "peak_rss_bytes": _int_or_none(overall_raw.get("peak_rss_bytes")),
            "min_available_bytes": _int_or_none(overall_raw.get("min_available_bytes")),
        },
        "models_loads_total": loads_total,
        "models_calls_total": calls_total,
        "phases_count": phases_count,
    }


def _project_inner_report(report):
    """Safe projection of a ProcessGroupRunner group report.

    The stock report already carries status/stop_reason/failure/monitor/
    returncode even when counters={} (refused/launch_failed/stopped/
    worker_result_missing), so this is captured BEFORE counter checks.
    ``diagnosis``/``error`` text (may embed stderr tails or paths) and
    ``group_id``/pids are never copied; outcome is classified from the
    sanitized codes only.
    """
    if not isinstance(report, dict):
        return {
            "outcome": "unknown", "status": None, "ok": None, "complete": None,
            "failure": None, "stop_reason": None, "returncode": None,
            "pid_present": False, "counters": None, "counters_complete": False,
            "counters_subset_valid": False, "actions_count": None,
            "computed_actions": None, "monitor": None,
        }
    status = _safe_code(report.get("status"))
    failure = _safe_code(report.get("failure"))
    stop_reason = _safe_code(report.get("stop_reason"))
    monitor = _project_monitor(report.get("monitor"))
    counters_raw = report.get("counters")
    subset_valid = (
        isinstance(counters_raw, dict)
        and set(counters_raw) <= _REQUIRED_COUNTERS
        and all(type(v) is int and v >= 0 for v in counters_raw.values())
    )
    counters_complete = bool(subset_valid and set(counters_raw) == _REQUIRED_COUNTERS)
    counters = {k: counters_raw[k] for k in sorted(counters_raw)} if subset_valid else None
    actions_raw = report.get("actions")
    actions_count = len(actions_raw) if isinstance(actions_raw, list) else None
    computed_actions = (
        sum(1 for a in actions_raw if isinstance(a, dict) and a.get("status") == "computed")
        if isinstance(actions_raw, list) else None
    )
    ok = report.get("ok") if isinstance(report.get("ok"), bool) else None
    complete = report.get("complete") if isinstance(report.get("complete"), bool) else None
    if status == "refused":
        outcome = "refused"
    elif failure == "launch_failed" or stop_reason == "launch_failed":
        outcome = "launch_failed"
    elif failure == "worker_result_missing":
        outcome = "worker_result_missing"
    elif (
        status == "stopped"
        or (monitor is not None and (monitor["status"] == "stopped" or monitor["stop_reason"] is not None))
    ):
        outcome = "stopped"
    elif ok is True and complete is True:
        outcome = "completed"
    elif status == "completed" and ok is not False and complete is not False:
        outcome = "completed"
    else:
        outcome = "unknown"
    pid = report.get("pid")
    return {
        "outcome": outcome,
        "status": status,
        "ok": ok,
        "complete": complete,
        "failure": failure,
        "stop_reason": stop_reason,
        "returncode": report.get("returncode") if type(report.get("returncode")) is int else None,
        "pid_present": type(pid) is int and pid > 0,
        "counters": counters,
        "counters_complete": counters_complete,
        "counters_subset_valid": bool(subset_valid),
        "actions_count": actions_count,
        "computed_actions": computed_actions,
        "monitor": monitor,
    }


def _sanitize_inner_projection(value, external_monitor=None):
    """Re-project a (possibly already projected) inner report and attach
    the projected external (worker-subprocess) monitor, if supplied."""
    projection = _project_inner_report(value)
    if external_monitor is not None:
        projection["external_monitor"] = _project_monitor(external_monitor)
    elif isinstance(value, dict) and "external_monitor" in value:
        projection["external_monitor"] = _project_monitor(value.get("external_monitor"))
    return projection


class GroupBudgetGuard:
    """Per-group gate inside the worker, wrapping the stock process runner.

    Called by SeriesRunner (via the internal ``group_runner`` seam)
    immediately before each real group executes: strictly validates the
    group/action shape (unexpected statuses, SAM stages, missing or
    mismatched keys are rejected BEFORE launch), re-verifies access,
    deadline and reserves the group's exact cost. The load is reserved
    for EVERY non-empty group: ``loader`` is only the stage family
    (e.g. ``yolo`` for both person and face model keys) and
    ProcessGroupRunner spawns a fresh process per group, so a model
    load is paid per group regardless of loader reuse. After the inner
    runner returns, actual counters are verified against the
    reservation; exceedance/unknown counters stop the series.
    """

    _ALLOWED_STAGES = {"wd_full", "wd_crop", "yolo_geometry"}
    _ALLOWED_STATUSES = {"missing", "invalidated", "reused", "skipped"}
    _REQUIRED_COUNTERS = {"wd_load", "wd_inference", "yolo_load", "yolo_inference", "sam_inference"}

    def __init__(self, inner_runner, *, max_model_calls, max_regions_total, deadline_monotonic, verify_fn):
        self._inner = inner_runner
        self.max_model_calls = int(max_model_calls)
        self.max_regions_total = int(max_regions_total)
        self.deadline = float(deadline_monotonic)
        self._verify_fn = verify_fn
        self.reserved_calls = 0
        self.actual_calls = 0
        self.reserved_crops = set()
        self.actual_crops = set()
        self.loaders = set()
        self.groups_checked = 0
        self.groups_executed = 0
        self.last_inner_report = None

    def __call__(self, request):
        if not isinstance(request, dict):
            raise WarmupBlocked("group_request_invalid", guard=self.counters())
        group = request.get("group")
        actions = request.get("actions")
        if not isinstance(group, dict) or not isinstance(actions, list) or not actions:
            raise WarmupBlocked("group_request_invalid", guard=self.counters())
        group_id = group.get("group_id")
        loader = group.get("loader")
        model_key = group.get("model_key")
        keys = group.get("keys")
        if (
            not isinstance(group_id, str) or not group_id
            or not isinstance(loader, str) or not loader
            or not isinstance(model_key, str) or not model_key
            or not isinstance(keys, list) or not keys
            or any(not isinstance(k, str) or not k for k in keys)
            or len(set(keys)) != len(keys)
        ):
            raise WarmupBlocked("group_request_invalid", guard=self.counters())
        if loader.startswith("sam") or model_key.startswith("sam"):
            raise WarmupBlocked("group_sam_not_allowed", guard=self.counters())
        action_keys = []
        for action in actions:
            if not isinstance(action, dict):
                raise WarmupBlocked("group_action_invalid", guard=self.counters())
            ck = action.get("computation_key")
            stage = action.get("stage")
            status = action.get("status")
            if not isinstance(ck, str) or not ck or not isinstance(stage, str) or not stage:
                raise WarmupBlocked("group_action_invalid", guard=self.counters())
            if stage.startswith("sam"):
                raise WarmupBlocked("group_sam_not_allowed", guard=self.counters())
            if stage not in self._ALLOWED_STAGES:
                raise WarmupBlocked("group_stage_not_allowed", guard=self.counters())
            if status not in self._ALLOWED_STATUSES:
                raise WarmupBlocked("group_action_status_unexpected", guard=self.counters())
            action_keys.append(ck)
        if set(keys) != set(action_keys) or len(action_keys) != len(keys):
            raise WarmupBlocked("group_keys_mismatch", guard=self.counters())
        executable = [a for a in actions if a["status"] in ("missing", "invalidated")]
        crop_keys = {a["computation_key"] for a in executable if a["stage"] == "wd_crop"}
        group_calls = len(executable) + 1  # fresh subprocess loads per group
        if time.monotonic() > self.deadline:
            raise WarmupBlocked("group_deadline_exceeded", guard=self.counters())
        if self.reserved_calls + group_calls > self.max_model_calls:
            raise WarmupBlocked("group_budget_exceeded_calls", guard=self.counters())
        if len(self.reserved_crops | crop_keys) > self.max_regions_total:
            raise WarmupBlocked("group_budget_exceeded_regions", guard=self.counters())
        self._verify_fn()
        if time.monotonic() > self.deadline:
            raise WarmupBlocked("group_deadline_exceeded", guard=self.counters())
        self.reserved_calls += group_calls
        self.reserved_crops |= crop_keys
        self.loaders.add(f"{loader}:{model_key}")
        self.groups_checked += 1
        report = self._inner(request)
        # Capture the safe inner-report projection BEFORE any counter
        # check: the stock runner reports refused/launch_failed/
        # stopped/worker_result_missing with counters={} alongside
        # status/stop_reason/failure/monitor/returncode.
        projection = _project_inner_report(report)
        self.last_inner_report = projection
        outcome = projection["outcome"]
        counters = projection["counters"]
        report_actions = report.get("actions") if isinstance(report, dict) else None
        actual_crops = {
            a.get("computation_key")
            for a in (report_actions if isinstance(report_actions, list) else [])
            if isinstance(a, dict) and a.get("stage") == "wd_crop" and a.get("status") == "computed"
            and isinstance(a.get("computation_key"), str)
        }
        if outcome != "completed":
            # Confirmed partial costs: valid counter subsets from a
            # stopped/unknown group are recorded, never invented.
            if projection["counters_subset_valid"] and counters:
                self.actual_calls += sum(counters.values())
                self.actual_crops |= actual_crops
                if projection["counters_complete"]:
                    self.groups_executed += 1
            reasons = {
                "refused": "group_refused",
                "launch_failed": "group_launch_failed",
                "stopped": "group_stopped",
                "worker_result_missing": "group_worker_result_missing",
            }
            reason = reasons.get(outcome)
            if reason is None:  # unknown outcome
                reason = "group_unknown_outcome" if projection["counters_complete"] else "group_counters_invalid"
            raise WarmupBlocked(reason, guard=self.counters(), inner_report=projection)
        # Completed: actuals must be complete and within the reservation.
        if not projection["counters_complete"] or not isinstance(report_actions, list):
            raise WarmupBlocked("group_counters_invalid", guard=self.counters(), inner_report=projection)
        actual_group_calls = sum(counters.values())
        self.actual_calls += actual_group_calls
        self.actual_crops |= actual_crops
        self.groups_executed += 1
        if actual_group_calls > group_calls or self.actual_calls > self.max_model_calls:
            raise WarmupBlocked("group_counters_exceeded", guard=self.counters(), inner_report=projection)
        if len(self.actual_crops) > self.max_regions_total:
            raise WarmupBlocked("group_counters_exceeded", guard=self.counters(), inner_report=projection)
        return report

    def counters(self):
        return {
            "reserved_calls": self.reserved_calls,
            "actual_calls": self.actual_calls,
            "reserved_crops": len(self.reserved_crops),
            "actual_crops": len(self.actual_crops),
            "loaders": sorted(self.loaders),
            "groups_checked": self.groups_checked,
            "groups_executed": self.groups_executed,
            "confirmed_actual_calls": self.actual_calls,
            "last_inner_report": self.last_inner_report,
        }


def _extract_worker_summary(raw_text):
    """Last JSON-object line wins. Raw stderr text is never propagated:
    diagnostics come from the structured inner-report projection and
    the external monitor instead."""
    for line in reversed(str(raw_text).splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
        except Exception:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _production_executor_factory(worker_settings, limits, *, catalog_path, split_id, snapshot_digest, versions_digest):
    """Sequential monitored subprocess per phase (shared staged series)."""

    def factory(profiles, frames, operation, timeout_s=None):
        import subprocess
        import tempfile

        from Scripts.low_ram_monitor import LowRamLimits, LowRamMonitor

        job = {
            "operation": operation,
            "timeout_s": timeout_s,
            "profiles": profiles,
            "frames": frames,
            "settings": worker_settings,
            "limits": limits.to_dict(),
            "expected": {
                "snapshot_digest": snapshot_digest,
                "versions_digest": versions_digest,
                "split_id": split_id,
                "catalog_path": str(catalog_path),
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "job.json"
            out_path = Path(tmp) / "out.json"
            in_path.write_text(json.dumps(job), encoding="utf-8")
            monitor = LowRamMonitor(
                LowRamLimits(reserve_mib=limits.reserve_mib, tree_limit_mib=limits.tree_limit_mib)
            )
            with in_path.open("rb") as fin, out_path.open("wb") as fout:
                handle = monitor.start(
                    [sys.executable, "-m", "audit.dot_research_warmup", "--worker-one"],
                    phase=f"warmup-{operation}",
                    stdin=fin,
                    stdout=fout,
                    stderr=subprocess.STDOUT,
                )
                handle.wait(timeout=max(float(timeout_s or limits.max_wall_seconds), 0.1))
            report = monitor.report()
            raw_text = out_path.read_text(encoding="utf-8", errors="replace")
            summary = _extract_worker_summary(raw_text)
            if summary is None:
                raise WarmupBlocked(
                    "worker_summary_unavailable",
                    inner_report=_sanitize_inner_projection(None, external_monitor=report),
                )
            if isinstance(summary, dict) and summary.get("blocked_reason"):
                raise WarmupBlocked(
                    str(summary["blocked_reason"]),
                    guard=summary.get("guard"),
                    inner_report=_sanitize_inner_projection(
                        summary.get("inner_report"), external_monitor=report
                    ),
                )
            if report.get("stop_reason") not in (None,):
                raise WarmupBlocked(
                    "monitor_stopped",
                    inner_report=_sanitize_inner_projection(
                        summary.get("inner_report"), external_monitor=report
                    ),
                )
            if summary.get("inner_report") is not None:
                summary["inner_report"] = _sanitize_inner_projection(
                    summary.get("inner_report"), external_monitor=report
                )
            overall = report.get("overall") or {}
            summary["telemetry"] = {
                "samples": report.get("samples"),
                "min_available_bytes": overall.get("min_available_bytes"),
                "peak_private_bytes": overall.get("peak_private_bytes"),
                "status": report.get("status"),
                "stop_reason": report.get("stop_reason"),
            }
            return summary

    return factory


def _verify_stage(request):
    """Mirror optimizer_queue_worker verification (worker lines 83-115):
    expected frame ids are pin-checked against the sealed snapshot, each
    file is really opened under dataset_root (outside store_path), its
    bytes hash-checked, and the split must still be open with the same
    snapshot digest (revocation re-check). Returns (images, offsets)."""
    from tempfile import TemporaryFile

    from manager import optimizer_data as data
    from manager.catalog import Catalog

    settings = request["settings"]
    expected = request["expected"]
    catalog = Catalog(Path(expected["catalog_path"]))
    dataset_root = Path(settings["dataset_root"]).resolve(strict=True)
    store_path = Path(settings["store_path"]).resolve()
    expected_map = {f["id"]: f["image_sha256"] for f in request["frames"]}
    images = TemporaryFile()
    offsets = {}

    def load_image(name):
        if name not in expected_map:
            raise data.AccessDenied("frame outside the pinned snapshot")
        path = (dataset_root / name).resolve(strict=True)
        if not path.is_relative_to(dataset_root) or path.is_relative_to(store_path):
            raise data.AccessDenied("frame path escapes dataset root")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_map[name]:
            raise data.AccessDenied("frame bytes differ from pinned snapshot")
        offsets[name] = (images.tell(), len(raw))
        images.write(raw)
        return raw

    with catalog.open() as db:
        db.execute("BEGIN")
        snapshot = data.search_snapshot(db, expected["split_id"])
        if snapshot_digest(snapshot) != expected["snapshot_digest"]:
            raise WarmupBlocked("snapshot_changed")
        verified = data.verify_pixels(snapshot, load_image=load_image)
    if {f["id"]: f["image_sha256"] for f in verified["frames"]} != expected_map:
        raise WarmupBlocked("verified_frames_mismatch")
    return images, offsets


def _worker_one():
    """Worker mode: one shared staged series for all profiles."""
    request = json.load(sys.stdin)
    operation = request.get("operation")
    settings = request.get("settings") or {}
    if settings.get("sam_models"):
        print(json.dumps({"blocked_reason": "sam_not_allowed"}))
        return
    from Scripts.artifact_store import ArtifactStore
    from Scripts.low_ram_runner import ProcessGroupRunner
    from Scripts.optimizer_executor import CandidateExecutor
    from Scripts.optimizer_versions import observed_versions

    from manager.optimizer_contract import digest as _digest

    ver_settings = {k: v for k, v in settings.items() if k not in ("dataset_root", "store_path", "mode")}
    try:
        versions_ok = _digest(observed_versions(ver_settings)) == request["expected"]["versions_digest"]
    except Exception:
        versions_ok = False
    if not versions_ok:
        print(json.dumps({"blocked_reason": "versions_mismatch"}))
        return

    images, offsets = _verify_stage(request)

    class VerifiedExecutor(CandidateExecutor):
        def _image(self, name, checksum):
            from contextlib import contextmanager

            from Scripts.workflow_api import normalized_image

            @contextmanager
            def _ctx():
                offset, length = offsets[name]
                images.seek(offset)
                with normalized_image(BytesIO(images.read(length))) as image:
                    yield image

            return _ctx()

    from io import BytesIO

    store = ArtifactStore(Path(settings["dataset_root"]), Path(settings["store_path"]))
    limits_cfg = request.get("limits") or {}
    executor = VerifiedExecutor(
        store,
        wd_models=settings["wd_models"],
        yolo_models=settings.get("yolo_models") or {},
        sam_models=None,
        device="cpu",
        schedule="staged_cpu",
    )
    profiles = request["profiles"]
    frames = request["frames"]
    if operation == "estimate":
        planned = executor.plan_series(profiles, frames, mode="reuse")
        by_stage = planned.get("estimated_calls") or {}
        summary = {
            "estimated_calls_total": sum(int(v) for v in by_stage.values() if type(v) is int),
            "estimated_by_stage": {str(k): int(v) for k, v in by_stage.items() if type(v) is int},
            "deferred_regions": int(planned.get("deferred_regions") or 0),
            "profiles_ready": {
                name: bool(row.get("ready")) for name, row in (planned.get("profiles") or {}).items()
            },
        }
        print(json.dumps(summary))
        return
    if operation not in ("warmup", "check"):
        print(json.dumps({"blocked_reason": "unknown_worker_operation"}))
        return

    # Re-verify revocation immediately before execution, then guard every
    # real group (including WD crops expanded after geometry) inside the
    # shared series: reserve-before-run per group via the internal
    # group_runner seam wrapping the stock ProcessGroupRunner.
    _verify_stage(request)
    from Scripts.low_ram_monitor import LowRamLimits

    inner = ProcessGroupRunner(
        store,
        limits=LowRamLimits(
            reserve_mib=int(limits_cfg.get("reserve_mib", 768)),
            tree_limit_mib=int(limits_cfg.get("tree_limit_mib", 4608)),
        ),
    )
    deadline = time.monotonic() + float(request.get("timeout_s") or limits_cfg.get("max_wall_seconds", 1800))
    guard = GroupBudgetGuard(
        inner.run,
        max_model_calls=int(limits_cfg.get("max_model_calls", 200)),
        max_regions_total=int(limits_cfg.get("max_regions_total", 512)),
        deadline_monotonic=deadline,
        verify_fn=lambda: _verify_stage(request),
    )
    try:
        series = executor.run_series(
            profiles, frames, mode="reuse" if operation == "warmup" else "reuse_only",
            low_ram={"group_runner": guard},
        )
        summary = _summarize_series(series)
    except WarmupBlocked as exc:
        print(json.dumps({
            "blocked_reason": exc.reason,
            "guard": guard.counters(),
            "inner_report": exc.inner_report or guard.last_inner_report,
        }))
        return
    summary["guard"] = guard.counters()
    print(json.dumps(summary))


def _summarize_series(series):
    costs = series.get("costs")
    if not isinstance(costs, dict) or set(costs.get("model_calls") or {}) != _REQUIRED_COUNTERS:
        raise WarmupBlocked("executor_summary_invalid")
    calls = costs["model_calls"]
    if any(type(v) is not int or v < 0 for v in calls.values()):
        raise WarmupBlocked("executor_summary_invalid")
    total_seconds = costs.get("total_seconds")
    if isinstance(total_seconds, bool) or not isinstance(total_seconds, (int, float)) or not math.isfinite(float(total_seconds)) or float(total_seconds) < 0:
        raise WarmupBlocked("executor_summary_invalid")
    results = series.get("results")
    if not isinstance(results, dict) or not results:
        raise WarmupBlocked("executor_summary_invalid")
    per_profile = {}
    for letter, result in results.items():
        if not isinstance(result, dict) or not isinstance(result.get("frames"), dict):
            raise WarmupBlocked("executor_summary_invalid")
        if not isinstance(result.get("issues"), list):
            raise WarmupBlocked("executor_summary_invalid")
        frames = result["frames"]
        complete_ids = sorted(
            name for name, row in frames.items()
            if isinstance(row, dict) and row.get("complete") is True
        )
        evidence_ids = sorted(
            name for name, row in frames.items()
            if isinstance(row, dict) and row.get("evidence_ref")
        )
        evidence_keys = sorted(
            {
                str(row["evidence_ref"])
                for row in frames.values()
                if isinstance(row, dict) and row.get("evidence_ref")
            }
        )
        sources = sorted(
            {
                str(src)
                for row in frames.values()
                if isinstance(row, dict) and isinstance(row.get("regions"), dict)
                for src in row["regions"].keys()
            }
        )
        issue_stages = sorted(
            {
                str(i.get("stage"))
                for i in (result.get("issues") or [])
                if isinstance(i, dict) and isinstance(i.get("stage"), str)
            }
        )
        per_profile[letter] = {
            "complete": result.get("complete") is True,
            "frames_complete": len(complete_ids),
            "complete_frame_ids": complete_ids,
            "evidence_refs": len(evidence_ids),
            "evidence_frame_ids": evidence_ids,
            "evidence_keys": evidence_keys,
            "sources_present": sources,
            "issue_stages": issue_stages,
        }
    return {
        "per_profile": per_profile,
        "model_calls_total": sum(calls.values()),
        "total_seconds": float(total_seconds),
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--worker-one" in argv:
        _worker_one()
        return 0
    parser = argparse.ArgumentParser(description="Dot research warmup (4.1.3-4.1.4)")
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--baseline-profile", required=True)
    parser.add_argument("--bounds", required=True)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--limits", default=None)
    parser.add_argument("--journal", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--confirm-plan-digest", default=None)
    parser.add_argument("--continue-digest", default=None,
                        help="one-time continuation token for an interrupted warmup")
    args = parser.parse_args(argv)
    baseline = json.loads(Path(args.baseline_profile).read_text(encoding="utf-8"))
    bounds = json.loads(Path(args.bounds).read_text(encoding="utf-8"))
    settings = json.loads(Path(args.settings).read_text(encoding="utf-8"))
    limits = WarmupLimits()
    if args.limits:
        limits = WarmupLimits(**json.loads(Path(args.limits).read_text(encoding="utf-8")))
    journal_path = args.journal or str(Path(args.catalog) / "dot-research-warmup.jsonl")

    def versions_fn(ver_settings):
        from Scripts.optimizer_versions import observed_versions

        return observed_versions(ver_settings)

    holder = {}

    # Worker-side limits for a continuation already exclude the prior
    # attempt's reserved calls/seconds; the parent plan digest still
    # binds the ORIGINAL limits, so the digest cannot be laundered.
    worker_limits = limits
    if args.continue_digest:
        worker_limits = WarmupLimits(
            max_wall_seconds=limits.max_wall_seconds - _CONTINUATION_PRIOR_SECONDS,
            max_compute_seconds=limits.max_compute_seconds - _CONTINUATION_PRIOR_SECONDS,
            max_model_calls=limits.max_model_calls - _CONTINUATION_PRIOR_RESERVED_CALLS,
            max_regions_total=limits.max_regions_total,
            reserve_mib=limits.reserve_mib,
            tree_limit_mib=limits.tree_limit_mib,
        )

    def factory(profiles, frames, operation, timeout_s=None):
        prod = _production_executor_factory(
            settings, worker_limits, catalog_path=args.catalog, split_id=args.split,
            snapshot_digest=holder["snapshot_digest"], versions_digest=holder["versions_digest"],
        )
        return prod(profiles, frames, operation, timeout_s=timeout_s)

    def loader_with_holder():
        snap = _default_snapshot_loader(args.catalog, args.split)
        holder["snapshot_digest"] = snapshot_digest(snap)
        ver_settings = {k: v for k, v in settings.items() if k not in ("dataset_root", "store_path", "mode")}
        holder["versions_digest"] = digest(versions_fn(ver_settings))
        return snap

    report = run_warmup(
        catalog_path=args.catalog,
        split_id=args.split,
        baseline_profile=baseline,
        bounds=bounds,
        worker_settings=settings,
        limits=limits,
        confirm_digest=args.confirm_plan_digest,
        continuation_digest=args.continue_digest,
        check_only=args.check_only,
        dry_run=args.dry_run,
        executor_factory=factory,
        snapshot_loader=loader_with_holder,
        versions_fn=versions_fn,
        journal_path=journal_path,
    )
    print(json.dumps(report.to_dict(), sort_keys=True))
    return 0 if report.status in ("dry_run", "warmed", "ready_24") else 2


if __name__ == "__main__":
    raise SystemExit(main())

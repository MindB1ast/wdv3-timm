"""Local background coordinator for Dot optimizer research cycles (3.1-3.4).

A separate Python process with NO operator token: it calls the existing
Manager optimizer services in-process (re-checking run_access before each
action), talks to Dot only through the text bridge sender adapter
(kind=research), and journals every intent/reservation before external
actions. Stop/revoke commands are honoured before every action and a
late Dot response after stop/revoke is discarded, never executed.
Offline tests inject fake sender/services; production defaults use the
real OptimizerAccess queues and the LowRamMonitor preflight.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path

from . import optimizer_data as data
from . import optimizer_store as store_module
from .dot_research_protocol import DecisionPolicy, ProtocolError, parse_response
from .dot_research_sender import DotResearchSender, SenderError, SenderUnavailable
from .dot_research_snapshots import SnapshotAccessError, build_cycle_snapshot, build_dot_snapshot
from .dot_research_store import DotResearchStore, StoreError
from .optimizer_contract import apply_changes, canonical, digest


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ManagerServices:
    """Production adapter over OptimizerAccess queues (re-checks access)."""

    def __init__(self, access):
        self.access = access

    def _bound(self, grant_name, run_id):
        with self.access.catalog.open() as db:
            db.execute("BEGIN")
            _name, ctx = self.access.run_access(db, grant_name, run_id, "queue", search=True)
            run = store_module.run(db, run_id)
            snapshot = data.search_snapshot(db, ctx.split_id)
            baseline = store_module.profile(db, run["profile_id"])["profile"]
            return ctx, run, snapshot, baseline

    def attempt_seconds(self, grant_name) -> float:
        return float(self.access.queues[grant_name].worker.attempt_seconds)

    def check_cache(self, grant_name, run_id, changes_list, cycle_ref=None, *, deadline_at=None) -> dict:
        """Strict pre-launch cache check via the standard projection.

        ``_plan_in_worker`` returns a LIST of per-profile summaries; the
        projection shape-checks them. ok=True only when every candidate is
        ready with zero estimated calls and zero gaps/errors/deferred.
        """
        from .dot_research_snapshots import plan_cache_projection
        from .optimizer_api import CachePlanTimeout
        from .optimizer_contract import profile_digest

        unavailable = {"ok": False, "reason": "cache_unavailable", "entries": []}
        try:
            _ctx, _run, _snapshot, baseline = self._bound(grant_name, run_id)
            profiles = [apply_changes(baseline, changes) for changes in changes_list]
            expected = [profile_digest(p) for p in profiles]
            entries = plan_cache_projection(
                self.access, grant_name, run_id, cycle_ref or run_id, profiles, deadline_at=deadline_at
            )
        except CachePlanTimeout:
            return {"ok": False, "reason": "cache_timeout", "entries": []}
        except Exception:
            return unavailable
        if ([entry["profile_digest"] for entry in entries] != expected
                or any(entry["invalid_inputs"] or entry["missing_resources"] for entry in entries)):
            return unavailable
        if any(not entry["ready"] or entry["estimated_calls"] or entry["deferred_regions"]
               for entry in entries):
            return {"ok": False, "reason": "cache_missing", "entries": list(entries)}
        return {"ok": True, "entries": list(entries)}

    def series_verified(self, grant_name, run_id, expected_changes, expected_digests) -> bool:
        """Full confirmation via hash-verified receipts (``_worker_result``).

        Every expected position must have: enqueued changes equal to the
        expected candidate, attempt completed, exactly one hash-verified
        receipt whose profile digest matches, all frames complete, and a
        present model_calls counter that is exactly zero. A missing
        counter is NOT zero; a damaged/incomplete receipt fails.
        """
        from . import optimizer_memory as memory
        from .optimizer_contract import canonical as _canonical
        from .optimizer_contract import profile_digest

        _ctx, run, _snapshot, baseline = self._bound(grant_name, run_id)
        status = self.access.queues[grant_name].status(run_id)
        items = status.get("items") or []
        if status.get("next_position") is not None or len(items) != len(expected_changes):
            return False
        service = memory.OptimizerMemory(self.access.catalog)
        with self.access.catalog.open() as db:
            db.execute("BEGIN")
            self.access.run_access(db, grant_name, run_id, "queue", search=True)
            rows = db.execute(
                "SELECT position,changes,state,attempt FROM optimizer_queue_items "
                "WHERE run=? ORDER BY position", (run_id,),
            ).fetchall()
            if len(rows) != len(expected_changes):
                return False
            frames_by_id = {
                frame["id"]: ref
                for frame, ref in data._eligible_frames(db, _ctx.split_id, "search")
            }
            for row, expected_change, expected_digest in zip(
                rows, expected_changes, expected_digests
            ):
                if json.loads(row["changes"]) != expected_change:
                    return False
                if profile_digest(apply_changes(baseline, json.loads(row["changes"]))) != expected_digest:
                    return False
                try:
                    attempt, meta, complete = memory._worker_result(
                        db, run, row["attempt"], frames_by_id, service._read_queue_receipt
                    )
                except Exception:
                    return False
                if attempt.get("status") != "completed":
                    return False
                if meta["profile_digest"] != expected_digest:
                    return False
                if set(complete.keys()) != set(frames_by_id.keys()):
                    return False
                summary = attempt.get("result") or {}
                calls = summary.get("model_calls")
                if not isinstance(calls, dict) or not calls:
                    return False  # missing counter is not zero
                if any(type(v) is not int or v != 0 for v in calls.values()):
                    return False
        return True

    def _collect_profiles(self, grant_name, run_id, snapshot):
        from . import optimizer_memory as memory

        _ctx, run, _snapshot, _baseline = self._bound(grant_name, run_id)
        service = memory.OptimizerMemory(self.access.catalog)
        profiles: dict[str, dict] = {}
        provenance: dict[str, dict] = {}
        coverage: dict[str, dict] = {}
        with self.access.catalog.open() as db:
            db.execute("BEGIN")
            self.access.run_access(db, grant_name, run_id, "queue", search=True)
            frames_by_id = {
                frame["id"]: ref
                for frame, ref in data._eligible_frames(db, _ctx.split_id, "search")
            }
            dot_ref = getattr(snapshot, "_frame_map", {}) or {}
            rows = db.execute(
                "SELECT attempt FROM optimizer_queue_items WHERE run=? ORDER BY position",
                (run_id,),
            ).fetchall()
            for row in rows:
                try:
                    _attempt, meta, complete = memory._worker_result(
                        db, run, row["attempt"], frames_by_id, service._read_queue_receipt
                    )
                except Exception:
                    continue  # unverified receipt contributes nothing
                digest_value = meta["profile_digest"]
                per_frame: dict[str, dict] = {}
                per_prov: dict[str, dict] = {}
                for frame_name, payload in complete.items():
                    dot_frame = dot_ref.get(frames_by_id.get(frame_name, ""), frame_name)
                    merged = payload.get("merged_tags") or payload
                    per_frame[dot_frame] = {
                        "general": set((merged.get("general") or {})),
                        "character": set((merged.get("character") or {})),
                    }
                    prov = payload.get("provenance") or {}
                    if isinstance(prov, dict):
                        per_prov[dot_frame] = {
                            tag: {"source": (v or {}).get("source")}
                            for tag, v in prov.items() if isinstance(v, dict)
                        }
                profiles[digest_value] = per_frame
                provenance[digest_value] = per_prov
                coverage[digest_value] = {"frames": len(per_frame)}
        return profiles, provenance, coverage

    def verified_deltas(self, grant_name, run_id, baseline_digest, snapshot) -> dict:
        """Safe tag deltas from hash-verified receipts of this run.

        Returns explicit no-pair notes when no verified baseline receipt
        exists; never fabricates a comparison from unverified data.
        """
        from .dot_research_deltas import build_deltas

        profiles, provenance, coverage = self._collect_profiles(grant_name, run_id, snapshot)
        return self._deltas_from_profiles(baseline_digest, profiles, provenance, coverage)

    def verified_deltas_multi(self, pairs, baseline_digest, snapshot) -> dict:
        """Deltas aggregated over several runs of one cycle (previous runs
        of the cycle are visible to the next question)."""
        profiles: dict = {}
        provenance: dict = {}
        coverage: dict = {}
        for grant_name, run_id in pairs:
            p, prov, cov = self._collect_profiles(grant_name, run_id, snapshot)
            profiles.update(p)
            provenance.update(prov)
            coverage.update(cov)
        return self._deltas_from_profiles(baseline_digest, profiles, provenance, coverage)

    @staticmethod
    def _deltas_from_profiles(baseline_digest, profiles, provenance, coverage) -> dict:
        from .dot_research_deltas import build_deltas

        if baseline_digest not in profiles:
            return {
                "pairs": [],
                "note": "no_verified_baseline_pair",
                "coverage_by_profile": coverage,
            }
        summary = build_deltas(
            baseline_digest, profiles,
            provenance_by_profile=provenance, dispute_limit=20,
        )
        entries = []
        for delta in summary.deltas[:20]:
            candidate = next(
                (p for p in delta.sources if p != baseline_digest), baseline_digest
            )
            entries.append({
                "frame": delta.frame, "category": delta.category, "tag": delta.tag,
                "gained": delta.gained,
                "candidate_profile": candidate,
                "sources": list(delta.sources.get(candidate, ())),
                "source_unknown": delta.source_unknown,
                "effect": delta.effect,
                "changed_source": delta.changed_source,
            })
        return {
            "pairs": entries,
            "baseline_profile": baseline_digest,
            "gained_count": summary.gained_count,
            "lost_count": summary.lost_count,
            "unknown_source_count": summary.unknown_source_count,
            "denominators": summary.denominators,
            "incomplete_frames": list(summary.incomplete_frames),
        }

    def remember_pairs(self, grant_name, run_id, baseline_digest, expected_digests) -> dict:
        """Record verified baseline-vs-candidate trials via the standard
        OptimizerAccess._remember -> memory.record_trial path (the same
        trials the 3.5 review queue reads). No fabricated bindings: pairs
        are recorded only when a verified baseline attempt exists in-run.
        """
        from .optimizer_contract import profile_digest

        _ctx, run, _snapshot, baseline = self._bound(grant_name, run_id)
        with self.access.catalog.open() as db:
            db.execute("BEGIN")
            self.access.run_access(db, grant_name, run_id, "memory", search=True)
            rows = db.execute(
                "SELECT position,attempt FROM optimizer_queue_items WHERE run=? ORDER BY position",
                (run_id,),
            ).fetchall()
            digests = []
            for row in rows:
                changes = json.loads(db.execute(
                    "SELECT changes FROM optimizer_queue_items WHERE run=? AND position=?",
                    (run_id, row["position"]),
                ).fetchone()[0])
                digests.append(profile_digest(apply_changes(baseline, changes)))
        baseline_positions = [i for i, d in enumerate(digests) if d == baseline_digest]
        if not baseline_positions:
            return {"remembered": 0, "note": "no_verified_baseline_pair"}
        remembered = 0
        for pos, dig in enumerate(digests):
            if dig == baseline_digest or dig not in expected_digests:
                continue
            self.access._remember(grant_name, run_id, baseline_positions[0], pos)
            remembered += 1
        return {"remembered": remembered}

    def enqueue(self, grant_name, run_id, changes_list):
        self._bound(grant_name, run_id)
        return self.access.queues[grant_name].enqueue(run_id, changes_list)

    def advance(self, grant_name, run_id):
        self._bound(grant_name, run_id)
        return self.access.queues[grant_name].advance(run_id)

    def status(self, grant_name, run_id):
        self._bound(grant_name, run_id)
        return self.access.queues[grant_name].status(run_id)

    def stop_series(self, grant_name, run_id):
        self._bound(grant_name, run_id)
        return self.access.queues[grant_name].stop(run_id)


def default_memory_check(limits: dict):
    """LowRamMonitor preflight; unavailable telemetry -> not ok (pause)."""
    from Scripts.low_ram_monitor import LowRamLimits, LowRamMonitor

    monitor = LowRamMonitor(
        LowRamLimits(reserve_mib=limits["reserve_mib"],
                     tree_limit_mib=limits["tree_private_mib"])
    )
    return monitor.preflight()


class DotResearchCoordinator:
    def __init__(self, catalog, access, journal: DotResearchStore, sender, *,
                 services=None, memory_check=None, poll_seconds: float = 20.0,
                 sleep=asyncio.sleep):
        self.catalog = catalog
        self.access = access
        self.journal = journal
        self.sender = sender
        self.services = services or ManagerServices(access)
        self.memory_check = memory_check or default_memory_check
        self.poll_seconds = poll_seconds
        self.sleep = sleep
        self._owner = None
        self._generation = None

    # -- helpers --
    def _cycle(self, cycle_id):
        cycle = self.journal.get_cycle(cycle_id)
        if cycle is None:
            raise StoreError("not_found", "цикл исследования не найден")
        return cycle

    def _transition(self, cycle_id, to_state, reason="state_changed"):
        cycle = self._cycle(cycle_id)
        if cycle["state"] == to_state:
            return cycle
        return self.journal.transition(
            cycle_id, self._owner, self._generation, to_state, reason=reason
        )

    def _pause(self, cycle_id, reason):
        cycle = self._cycle(cycle_id)
        if cycle["state"] in ("stopped", "finished", "paused"):
            return cycle
        try:
            return self.journal.transition(
                cycle_id, self._owner, self._generation, "paused", reason=reason
            )
        except StoreError:
            return self._cycle(cycle_id)

    def _verified_task(self, cycle_id, intent_seq, task_id) -> bool:
        """A task_id is usable only if THIS cycle's journal intent owns it.

        One sender/recipient may serve several cycles; never poll or
        cancel a task that another cycle submitted.
        """
        for intent in self.journal.intents(cycle_id, limit=1000):
            if intent["seq"] == intent_seq and intent["kind"] == "submit_question":
                return intent.get("task_ref") == task_id
        return False

    async def _process_stop_commands(self, cycle_id) -> bool:
        """Honor a pending operator stop: cancel own question, stop own
        series, then confirm. Returns True when the loop must end."""
        cycle = self._cycle(cycle_id)
        if cycle["state"] == "stopped" or cycle["state"] == "finished":
            return True
        pending_stop = [
            c for c in self.journal.pending_commands(cycle_id) if c["action"] == "stop"
        ]
        if not pending_stop:
            return cycle["state"] == "paused" and cycle["stop_reason"] == "stop_requested"
        if cycle["state"] != "paused":
            return False
        # Cancel own question (never a foreign task) and stop own series.
        # Any failure here leaves the cycle paused (unconfirmed), never a
        # false terminal confirmation.
        intents = self.journal.intents(cycle_id, limit=500)
        task_ref = next(
            (i["task_ref"] for i in reversed(intents)
             if i["kind"] == "submit_question" and i["task_ref"]),
            None,
        )
        failed = False
        status = None
        if task_ref:
            try:
                status = (await self.sender.status(task_ref)).get("state")
            except Exception:
                failed = True
            if status in ("queued", "claimed"):
                try:
                    await self.sender.cancel(task_ref)
                except Exception:
                    failed = True
        enqueued_runs = []
        for intent in intents:
            if intent["kind"] == "enqueue_series" and intent.get("run_ref"):
                if intent["run_ref"] not in enqueued_runs:
                    enqueued_runs.append(intent["run_ref"])
        perm_by_run = {p["run_id"]: p for p in cycle["permissions"]}
        for run_id in enqueued_runs:
            perm = perm_by_run.get(run_id)
            if perm:
                try:
                    self.services.stop_series(perm["grant_name"], run_id)
                except Exception:
                    failed = True
        if failed:
            return True  # stay paused, unconfirmed
        try:
            self.journal.confirm_stop(cycle_id, self._owner, self._generation)
        except StoreError:
            pass
        return True

    async def _advance_cooperative(self, cycle_id, grant_name, run_id, limits):
        """Run the synchronous queue advance in a worker thread while this
        coroutine keeps observing operator stop/revoke, generation changes,
        the cycle deadline and memory. Returns ("done", outcome),
        ("stopped", None) or ("paused", reason)."""
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(
            None, self.services.advance, grant_name, run_id
        )
        wall_remaining = max(
            0.0, self._cycle(cycle_id)["deadline_at"] - time.time()
        )
        deadline = time.monotonic() + min(
            wall_remaining, float(limits["max_total_seconds"])
        )
        while not future.done():
            if await self._process_stop_commands(cycle_id):
                return ("stopped", None)
            fresh = self._cycle(cycle_id)
            if fresh["state"] in ("stopped", "finished") or fresh["generation"] != self._generation:
                return ("stopped", None)
            if time.monotonic() > deadline:
                try:
                    self.services.stop_series(grant_name, run_id)
                except Exception:
                    pass
                return ("paused", "deadline")
            memory = self.memory_check(limits)
            if not memory or not memory.get("ok"):
                try:
                    self.services.stop_series(grant_name, run_id)
                except Exception:
                    pass
                return ("paused", "memory_unavailable")
            await self.sleep(self.poll_seconds)
        try:
            return ("done", future.result())
        except Exception:
            return ("error", None)

    def _run_context(self, perm):
        with self.catalog.open() as db:
            db.execute("BEGIN")
            _name, _ctx = self.access.run_access(
                db, perm["grant_name"], perm["run_id"], "queue", search=True
            )
            run = store_module.run(db, perm["run_id"])
            baseline = store_module.profile(db, run["profile_id"])["profile"]
            return run, baseline

    def _previous_deltas(self, cycle, _perm, snapshot) -> dict:
        """Verified deltas over ALL executed runs of this cycle."""
        executed = set(self._executed_runs(cycle["id"]))
        pairs = [
            (p["grant_name"], p["run_id"])
            for p in cycle["permissions"] if p["run_id"] in executed
        ]
        try:
            if hasattr(self.services, "verified_deltas_multi"):
                return self.services.verified_deltas_multi(
                    pairs, cycle["policy"]["baseline_digest"], snapshot
                )
            if pairs:
                grant_name, run_id = pairs[-1]
                return self.services.verified_deltas(
                    grant_name, run_id, cycle["policy"]["baseline_digest"], snapshot
                )
        except Exception:
            pass
        return {"pairs": [], "note": "no_verified_baseline_pair"}

    def _executed_runs(self, cycle_id) -> list[str]:
        runs = []
        for intent in self.journal.intents(cycle_id, limit=1000):
            if intent["kind"] == "enqueue_series" and intent.get("run_ref"):
                if intent["run_ref"] not in runs:
                    runs.append(intent["run_ref"])
        return runs

    # -- main loop --
    async def run_cycle(self, cycle_id: str, owner: str = "coordinator-1") -> dict:
        cycle = self._cycle(cycle_id)
        if cycle["state"] == "prepared":
            with self.catalog.open() as db:
                started = db.execute(
                    "SELECT 1 FROM dot_research_commands WHERE cycle_id=? AND action='start' AND status='applied'",
                    (cycle_id,),
                ).fetchone()
            if not started:
                return cycle  # launch only via the operator start command
        if cycle["state"] == "paused" and cycle["stop_reason"] == "stop_requested":
            acquired = self.journal.acquire(cycle_id, owner)
            self._owner, self._generation = owner, acquired["generation"]
            await self._process_stop_commands(cycle_id)
            return self._cycle(cycle_id)
        if cycle["state"] == "paused":
            return cycle  # operator resume (with reconciliation) required first
        acquired = self.journal.acquire(cycle_id, owner)
        self._owner, self._generation = owner, acquired["generation"]
        sender_target = getattr(self.sender, "target_subject", None)
        if sender_target is not None and sender_target != acquired["recipient"]:
            return self._pause(cycle_id, "reconciliation_needed")
        paused = self._reconcile_on_start(cycle_id)
        if paused is not None:
            return paused
        try:
            return await self._loop(cycle_id)
        except StoreError as exc:
            # fencing lost / terminal changed underneath us: stop quietly
            if exc.reason == "deadline":
                return self._pause(cycle_id, "deadline")
            return self._cycle(cycle_id)

    def _reconcile_on_start(self, cycle_id):
        """Restart reconciliation: an enqueue/advance intent without a
        fully verified series pauses the cycle; no blind re-enqueue."""
        cycle = self._cycle(cycle_id)
        perm_by_run = {p["run_id"]: p for p in cycle["permissions"]}
        for run_id in self._executed_runs(cycle_id):
            perm = perm_by_run.get(run_id)
            if perm is None:
                return self._pause(cycle_id, "reconciliation_needed")
            try:
                status = self.services.status(perm["grant_name"], run_id)
            except Exception:
                return self._pause(cycle_id, "reconciliation_needed")
            items = status.get("items") or []
            if any(i.get("attempt_status") in ("running", "unknown")
                   or i.get("state") in ("pending", "running") for i in items):
                return self._pause(cycle_id, "reconciliation_needed")
            if not items or status.get("next_position") is not None:
                return self._pause(cycle_id, "reconciliation_needed")
        return None

    def _make_sent_text(self, cycle, snapshot, turn, inspect_page=None,
                        run_bounds=None, baseline=None, previous=None):
        """Self-contained anonymized text for one Dot turn: full minimal
        valid payload schemas per action, allowed operations/bounds,
        detector thresholds, inspect refs/kinds and verified deltas."""
        limits = cycle["policy"]["limits"]
        usage = cycle["usage"]
        remaining = {
            "turns": limits["max_dot_turns"] - usage["turns"],
            "series": limits["max_series"] - usage["series"],
            "variants": limits["max_variants"] - usage["variants"],
            "compute_seconds": limits["max_compute_seconds"] - usage["compute_seconds"],
            "payload_bytes": limits["max_payload_bytes_total"] - usage["payload_bytes"],
        }
        inspect_refs, control_refs, _known = snapshot.protocol_refs()
        by_run: dict[str, dict] = {}
        for pos in getattr(snapshot, "positions", ()) or ():
            entry = by_run.setdefault(
                pos.get("run_ref") or "unknown",
                {"total": 0, "ready": 0, "complete": 0, "missing": 0},
            )
            entry["total"] += 1
            entry["ready"] += 1 if pos.get("ready") else 0
            entry["complete"] += pos.get("complete") or 0
            entry["missing"] += pos.get("missing") or 0
        # Exact allowed change forms (keys validated by optimizer_contract):
        # one minimal valid example per operation allowed by bounds.
        bounds = run_bounds or {}
        ranges = bounds.get("ranges", {}) or {}
        detector0 = (bounds.get("detectors") or [None])[0]
        field0 = (bounds.get("fields") or [None])[0]
        class0 = (bounds.get("classes") or [0])[0]

        def _range_min(name, default):
            spec = ranges.get(name) or {}
            return spec.get("min", default)

        candidate_change_forms = {}
        for op_name in bounds.get("operations", []) or []:
            if op_name == "set_full_threshold":
                candidate_change_forms[op_name] = {
                    "op": op_name, "category": "general",
                    "value": _range_min("threshold", 0.15),
                }
            elif op_name == "set_region_threshold":
                candidate_change_forms[op_name] = {
                    "op": op_name, "detector": detector0, "category": "general",
                    "value": _range_min("threshold", 0.15),
                }
            elif op_name == "set_rule_tags":
                candidate_change_forms[op_name] = {
                    "op": op_name, "detector": detector0, "field": field0, "value": [],
                }
            elif op_name == "set_padding":
                candidate_change_forms[op_name] = {
                    "op": op_name, "detector": detector0, "view": "wd_view",
                    "unit": "px", "value": _range_min("padding_px", 0),
                }
            elif op_name == "set_view_mode":
                candidate_change_forms[op_name] = {
                    "op": op_name, "detector": detector0, "mode": "bbox",
                }
            elif op_name == "set_confidence":
                candidate_change_forms[op_name] = {
                    "op": op_name, "detector": detector0,
                    "value": _range_min("confidence", 0.3),
                }
            elif op_name == "set_classes":
                candidate_change_forms[op_name] = {
                    "op": op_name, "detector": detector0, "value": [class0],
                }
            elif op_name == "set_sam_query":
                candidate_change_forms[op_name] = {
                    "op": op_name, "detector": detector0, "prompt": "<string>",
                }
            elif op_name == "set_enabled":
                candidate_change_forms[op_name] = {
                    "op": op_name, "detector": detector0, "enabled": True,
                }
        detectors = []
        if baseline:
            for det in baseline.get("detectors", []):
                rules = det.get("rules", {})
                detectors.append({
                    "name": det.get("name"), "kind": det.get("kind"),
                    "enabled": det.get("enabled"),
                    "region_gen_threshold": rules.get("region_gen_threshold"),
                    "region_char_threshold": rules.get("region_char_threshold"),
                    "confidence": det.get("confidence"),
                    "allowed_tags": rules.get("allowed_tags") or [],
                    "only_from_source": rules.get("only_from_source") or [],
                })
        sent = {
            "instruction": (
                "Ответь одним JSON-объектом ровно по response_contract: конверт "
                "плюс ровно один вложенный payload по action. Вызови report для "
                "этого task_id с полученным lease_token и вставь этот JSON в "
                "result. Не меняй подписку, не проси файлы, команды или доступ к Manager."
            ),
            "goal": cycle["policy"].get("goal", ""),
            "cycle_ref": cycle["id"],
            "turn": turn,
            "allowed_actions": ["inspect", "propose", "finish"],
            "controls": sorted(control_refs),
            "inspect_refs": dict(sorted(inspect_refs.items())),
            "bounds": run_bounds or {},
            "baseline": {
                "full": (baseline or {}).get("full", {}),
                "detectors": detectors,
            },
            "limits": limits,
            "remaining": remaining,
            "response_contract": {
                "schema_version": 1,
                "cycle_ref": cycle["id"],
                "turn": turn,
                "snapshot_digest": "<digest из поля digest этого текста>",
                "action": "<inspect|propose|finish>",
                "reason": "<string>",
                "payload_key_by_action": {
                    "inspect": "inspect", "propose": "propose", "finish": "finish",
                },
                "payloads": {
                    "inspect": {
                        "ref": "<ключ из inspect_refs>", "kind": "<значение inspect_refs>",
                        "page": 1, "limit": 20,
                    },
                    "propose": {
                        "hypothesis": "<string>",
                        "control_ref": "<ключ из controls>",
                        "expected_effect": "<string>",
                        "candidates": [
                            {"name": "<string>", "changes": [
                                next(iter(candidate_change_forms.values()), {})]}
                        ],
                    },
                    "finish": {
                        "conclusion": "<string>",
                        "grounds": [{"ref": "<ключ из inspect_refs или controls>", "note": "<string>"}],
                        "unknowns": ["<string>"],
                    },
                },
                "candidate_change_forms": candidate_change_forms,
            },
            "previous": {
                **(previous or {"pairs": [], "note": "no_verified_baseline_pair"}),
                "coverage_by_run": by_run,
            },
            "snapshot": snapshot.to_dict(),
        }
        if inspect_page is not None:
            sent["inspect"] = inspect_page
        # Digest covers the entire payload except the digest field itself.
        # Restart safety comes from the durably stored question bytes, not
        # from rebuilding a stable-looking text.
        digest_value = _sha_text(canonical(sent))
        return canonical({**sent, "digest": digest_value}), digest_value

    async def _loop(self, cycle_id: str) -> dict:
        permissions = self._cycle(cycle_id)["permissions"]
        executed_runs = self._executed_runs(cycle_id)
        perm_index = next(
            (i for i, p in enumerate(permissions) if p["run_id"] not in executed_runs),
            len(permissions),
        )
        exhausted_after_series = False
        final_summary_sent = False
        baseline_bounds = None
        baseline = None
        previous = None
        pending_inspect_text: str | None = None
        pending_digest: str | None = None
        snapshot = None

        while True:
            if await self._process_stop_commands(cycle_id):
                return self._cycle(cycle_id)
            cycle = self._cycle(cycle_id)
            if cycle["state"] in ("stopped", "finished"):
                return cycle
            if cycle["state"] == "paused":
                return cycle
            limits = cycle["policy"]["limits"]
            if cycle["usage"]["turns"] >= limits["max_dot_turns"]:
                return self._pause(cycle_id, "budget_exhausted")

            # Durable question reuse: a pending submit intent carries the
            # EXACT bytes already sent; never rebuild them after a crash.
            pending_submit = next(
                (i for i in reversed(self.journal.pending_intents(cycle_id))
                 if i["kind"] == "submit_question" and i.get("question_text")),
                None,
            )
            if pending_submit is not None and pending_inspect_text is None:
                stored = json.loads(pending_submit["question_text"])
                text = pending_submit["question_text"]
                turn = stored["turn"]
                expected_digest = stored["digest"]
                perm = permissions[min(perm_index, len(permissions) - 1)]
                snapshot = build_cycle_snapshot(
                    self.access,
                    [(p["grant_name"], p["run_id"]) for p in permissions],
                    cycle_id,
                )
                _run, baseline = self._run_context(perm)
                intent = pending_submit
            elif pending_inspect_text is None:
                if perm_index >= len(permissions):
                    if final_summary_sent:
                        return self._pause(cycle_id, "no_new_action")
                    # one final summary turn on the last permission's snapshot
                    final_summary_sent = True
                    perm = permissions[-1]
                else:
                    perm = permissions[perm_index]
                snapshot = build_cycle_snapshot(
                    self.access,
                    [(p["grant_name"], p["run_id"]) for p in permissions],
                    cycle_id,
                )
                # Restart after a crash between intent and submit response:
                # reuse the pending turn (same text/key -> bridge dedup),
                # never mint a new turn for the same question.
                submit_intents = [
                    i for i in self.journal.intents(cycle_id, limit=1000)
                    if i["kind"] == "submit_question"
                ]
                if submit_intents and not submit_intents[-1].get("task_ref"):
                    turn = len(submit_intents)
                else:
                    turn = cycle["usage"]["turns"] + 1
                _run, baseline = self._run_context(perm)
                baseline_bounds = _run["bounds"]
                previous = self._previous_deltas(cycle, perm, snapshot)
                text, expected_digest = self._make_sent_text(
                    cycle, snapshot, turn,
                    run_bounds=_run["bounds"], baseline=baseline, previous=previous,
                )
            else:
                perm = permissions[min(perm_index, len(permissions) - 1)]
                submit_intents = [
                    i for i in self.journal.intents(cycle_id, limit=1000)
                    if i["kind"] == "submit_question"
                ]
                turn = (
                    len(submit_intents)
                    if submit_intents and not submit_intents[-1].get("task_ref")
                    else cycle["usage"]["turns"] + 1
                )
                inspect_page = json.loads(pending_inspect_text)["inspect"]
                text, expected_digest = self._make_sent_text(
                    cycle, snapshot, turn, inspect_page=inspect_page,
                    run_bounds=baseline_bounds, baseline=baseline, previous=previous,
                )
                pending_inspect_text = None

            payload_digest = _sha_text(text)
            intent = self.journal.record_intent(
                cycle_id, self._owner, self._generation,
                "submit_question", payload_digest, question_text=text,
            )
            try:
                self.journal.reserve(
                    cycle_id, self._owner, self._generation,
                    permission_id=perm["permission_id"], turns=1,
                    payload_bytes=len(text.encode("utf-8")),
                    idempotency_key=f"submit-{turn}",
                )
            except StoreError as exc:
                if exc.reason == "budget_exhausted":
                    return self._pause(cycle_id, "budget_exhausted")
                raise
            pending_inspect_text = None
            if self._cycle(cycle_id)["state"] != "awaiting_dot":
                self._transition(cycle_id, "awaiting_dot")
            task_id = intent.get("task_ref")
            if not task_id:
                try:
                    data = await self.sender.submit(
                        text,
                        idempotency_key=f"{cycle_id}:{turn}",
                        kind="research",
                        target_subject=cycle["recipient"],
                    )
                except Exception:
                    return self._pause(cycle_id, "sender_unavailable")
                task_id = data["task_id"]
                self.journal.attach_intent_ref(
                    cycle_id, intent["seq"], task_ref=task_id,
                    generation=self._generation,
                )
            if not self._verified_task(cycle_id, intent["seq"], task_id):
                return self._pause(cycle_id, "reconciliation_needed")

            # poll for report; lease expiry -> pause, never resubmit
            seen_claimed = False
            wall_remaining = max(0.0, cycle["deadline_at"] - time.time())
            poll_deadline = time.monotonic() + min(
                wall_remaining, float(limits["max_total_seconds"])
            )
            while True:
                if time.monotonic() > poll_deadline:
                    return self._pause(cycle_id, "deadline")
                if await self._process_stop_commands(cycle_id):
                    return self._cycle(cycle_id)
                if not self._verified_task(cycle_id, intent["seq"], task_id):
                    return self._pause(cycle_id, "reconciliation_needed")
                try:
                    status = await self.sender.status(task_id)
                except Exception:
                    return self._pause(cycle_id, "sender_unavailable")
                state = status.get("state")
                if state == "reported":
                    break
                if state == "claimed":
                    seen_claimed = True
                elif state == "queued" and seen_claimed:
                    self.journal.settle_intent(
                        cycle_id, intent["seq"], resolution="lease_expired"
                    )
                    return self._pause(cycle_id, "lease_expired")
                elif state in ("cancelled", "expired"):
                    self.journal.settle_intent(
                        cycle_id, intent["seq"], resolution="cancelled", status="failed"
                    )
                    return self._pause(cycle_id, "reconciliation_needed")
                await self.sleep(self.poll_seconds)

            # late-response guard: stop/revoke after report discards it
            if await self._process_stop_commands(cycle_id):
                return self._cycle(cycle_id)
            fresh = self._cycle(cycle_id)
            if fresh["state"] in ("stopped", "finished", "paused"):
                return fresh
            if not self._verified_task(cycle_id, intent["seq"], task_id):
                return self._pause(cycle_id, "reconciliation_needed")
            try:
                result_data = await self.sender.result(task_id)
            except Exception:
                return self._pause(cycle_id, "sender_unavailable")
            result_text = result_data.get("result") or ""
            try:
                self.journal.reserve(
                    cycle_id, self._owner, self._generation,
                    payload_bytes=len(result_text.encode("utf-8")),
                    idempotency_key=f"turn-{turn}-response",
                )
            except StoreError as exc:
                if exc.reason == "budget_exhausted":
                    return self._pause(cycle_id, "budget_exhausted")
                raise
            if await self._process_stop_commands(cycle_id):
                return self._cycle(cycle_id)
            fresh = self._cycle(cycle_id)
            if fresh["state"] in ("stopped", "finished", "paused"):
                return fresh
            self._transition(cycle_id, "checking")

            _run, baseline = self._run_context(perm)
            inspect_refs, control_refs, known_refs = snapshot.protocol_refs()
            policy = DecisionPolicy(
                cycle_ref=cycle_id,
                bounds=_run["bounds"],
                baseline_profile=baseline,
                inspect_refs=inspect_refs,
                control_refs=control_refs,
                known_refs=known_refs,
                max_response_bytes=limits["max_payload_bytes_per_turn"],
                max_candidates=limits["max_variants"],
            )
            try:
                response = parse_response(
                    result_text, policy=policy,
                    expected_turn=turn, expected_snapshot_digest=expected_digest,
                )
            except ProtocolError:
                self.journal.settle_intent(
                    cycle_id, intent["seq"], resolution="invalid_response", status="failed"
                )
                return self._pause(cycle_id, "invalid_response")
            self.journal.settle_intent(cycle_id, intent["seq"], resolution="reported")
            # Private structured journal of validated decisions (operator-only).
            self.journal.record_decision(
                cycle_id, self._owner, self._generation, turn=turn,
                action=response.action, payload=response.payload,
                snapshot_digest=expected_digest,
            )

            if response.action == "finish":
                return self._transition(cycle_id, "finished", reason="completed")
            if response.action == "inspect":
                payload = response.payload
                self.journal.record_intent(
                    cycle_id, self._owner, self._generation, "inspect",
                    digest({"inspect": payload, "turn": turn}),
                )
                try:
                    page = snapshot.inspect(payload["ref"], payload["page"], payload["limit"])
                except SnapshotAccessError:
                    return self._pause(cycle_id, "invalid_response")
                pending_digest = expected_digest
                pending_inspect_text = canonical(
                    {"inspect": page, "snapshot_digest": expected_digest, "turn": turn + 1}
                )
                continue

            # propose
            new_candidates = []
            for candidate, cand_digest in zip(
                response.payload["candidates"], response.candidate_digests
            ):
                # Dedup by resulting profile + inputs: profile digest already
                # binds baseline/candidate; policy pins make inputs equal
                # across permissions, so the run id is not part of the marker.
                marker = digest({"candidate": cand_digest})
                if not self.journal.has_intent(cycle_id, "enqueue_series", marker):
                    new_candidates.append((candidate, cand_digest, marker))
            if exhausted_after_series or not new_candidates:
                return self._transition(cycle_id, "finished", reason="no_new_action")

            memory = self.memory_check(limits)
            if not memory or not memory.get("ok"):
                return self._pause(cycle_id, "memory_unavailable")
            cache = self.services.check_cache(
                perm["grant_name"], perm["run_id"],
                [c["changes"] for c, _d, _m in new_candidates],
                cycle_id, deadline_at=cycle["deadline_at"],
            )
            if not cache or cache.get("ok") is not True:
                reason = cache.get("reason") if cache else None
                if reason not in ("cache_missing", "cache_timeout"):
                    reason = "cache_unavailable"
                return self._pause(cycle_id, reason)

            if time.time() >= cycle["deadline_at"]:
                return self._pause(cycle_id, "deadline")
            compute = self.services.attempt_seconds(perm["grant_name"]) * len(new_candidates)
            try:
                self.journal.reserve(
                    cycle_id, self._owner, self._generation,
                    permission_id=perm["permission_id"],
                    series=1, variants=len(new_candidates), compute_seconds=compute,
                    idempotency_key=f"turn-{turn}-series",
                )
            except StoreError as exc:
                if exc.reason == "budget_exhausted":
                    return self._pause(cycle_id, "budget_exhausted")
                raise
            enqueue_seqs = []
            for _candidate, _dig, marker in new_candidates:
                recorded = self.journal.record_intent(
                    cycle_id, self._owner, self._generation,
                    "enqueue_series", marker,
                    run_ref=perm["run_id"], permission_id=perm["permission_id"],
                )
                enqueue_seqs.append(recorded["seq"])
            if await self._process_stop_commands(cycle_id):
                return self._cycle(cycle_id)
            self._transition(cycle_id, "series")
            # Restart-safe enqueue: if the series already exists in the real
            # queue (crash after enqueue), do not enqueue it a second time.
            already_enqueued = False
            try:
                existing_status = self.services.status(perm["grant_name"], perm["run_id"])
                already_enqueued = bool(existing_status.get("items"))
            except Exception:
                already_enqueued = False
            if not already_enqueued:
                try:
                    self.services.enqueue(
                        perm["grant_name"], perm["run_id"],
                        [c["changes"] for c, _d, _m in new_candidates],
                    )
                except Exception:
                    return self._pause(cycle_id, "reconciliation_needed")
            advance_intent = self.journal.record_intent(
                cycle_id, self._owner, self._generation, "advance_series",
                digest({"candidates": list(response.candidate_digests), "run": perm["run_id"]}),
                run_ref=perm["run_id"], permission_id=perm["permission_id"],
            )
            if await self._process_stop_commands(cycle_id):
                return self._cycle(cycle_id)
            kind, outcome = await self._advance_cooperative(
                cycle_id, perm["grant_name"], perm["run_id"], limits
            )
            if kind == "error":
                return self._pause(cycle_id, "reconciliation_needed")
            if kind == "stopped":
                return self._cycle(cycle_id)
            if kind == "paused":
                return self._pause(cycle_id, outcome or "reconciliation_needed")
            if await self._process_stop_commands(cycle_id):
                return self._cycle(cycle_id)
            # Strict confirmation: every expected position completed with a
            # verified receipt, profiles match, zero model calls. Budget /
            # unavailable / failed / empty outcomes are NOT success.
            self._transition(cycle_id, "reconciling")
            reason = outcome.get("reason") if isinstance(outcome, dict) else None
            try:
                verified = self.services.series_verified(
                    perm["grant_name"], perm["run_id"],
                    [c["changes"] for c, _d, _m in new_candidates],
                    [d for _c, d, _m in new_candidates],
                )
            except Exception:
                verified = False
            if reason not in (None, "complete") or not verified:
                return self._pause(cycle_id, "reconciliation_needed")
            # Verified pairs enter the standard trial/review-queue path.
            try:
                self.services.remember_pairs(
                    perm["grant_name"], perm["run_id"],
                    cycle["policy"]["baseline_digest"],
                    [d for _c, d, _m in new_candidates],
                )
            except Exception:
                return self._pause(cycle_id, "reconciliation_needed")
            for seq in enqueue_seqs:
                self.journal.settle_intent(cycle_id, seq, resolution="series_verified")
            self.journal.settle_intent(
                cycle_id, advance_intent["seq"], resolution="series_verified"
            )
            perm_index += 1
            exhausted_after_series = perm_index >= len(permissions)
            self._transition(cycle_id, "awaiting_dot")
            # loop continues: next permission snapshot, or one final summary
            # turn on the last permission when exhausted_after_series.


def immediate_memory_check(limits):
    return default_memory_check(limits)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dot optimizer research coordinator")
    parser.add_argument("--data", required=True, help="Manager data directory")
    parser.add_argument("--cycle-id", required=True)
    parser.add_argument("--owner", default="coordinator-1")
    parser.add_argument("--poll-seconds", type=float, default=20.0)
    parser.add_argument("--sender-python", default="")
    parser.add_argument("--bridge-db", default="")
    parser.add_argument("--allow-project-materials", action="store_true")
    args = parser.parse_args()

    from .catalog import Catalog
    from .optimizer_api import OptimizerAccess

    catalog = Catalog(Path(args.data))
    access = OptimizerAccess(catalog)
    if access.config is None:
        raise SystemExit("optimizer access is not configured")
    journal = DotResearchStore(catalog)
    cycle = journal.get_cycle(args.cycle_id)
    if cycle is None:
        raise SystemExit("cycle not found")
    if not args.bridge_db:
        raise SystemExit("--bridge-db is required")
    sender = DotResearchSender(
        db_path=args.bridge_db,
        target_subject=cycle["recipient"],
        sender_python=args.sender_python or __import__("sys").executable,
        repo_root=str(Path(__file__).resolve().parents[1]),
        allow_project_materials=bool(args.allow_project_materials),
    )
    coordinator = DotResearchCoordinator(
        catalog, access, journal, sender, poll_seconds=args.poll_seconds
    )
    result = asyncio.run(coordinator.run_cycle(args.cycle_id, owner=args.owner))
    print(json.dumps({"id": result["id"], "state": result["state"],
                      "generation": result["generation"], "usage": result["usage"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()

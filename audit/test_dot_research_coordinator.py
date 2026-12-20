import asyncio
import json
import subprocess
import time
import unittest
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from audit.test_dot_research_policy import NOW, Fixture
from manager.catalog import Catalog
from manager.dot_research_coordinator import DotResearchCoordinator, ManagerServices
from manager.dot_research_sender import SenderUnavailable
from manager.dot_research_snapshots import CONTROL_REF
from manager.dot_research_store import DotResearchStore

TARGET = "google-oauth2|114407921700974120301"
ZERO = dict(wd_full=0, wd_crop=0, yolo_geometry=0, sam_geometry=0)


def envelope(digest_value, turn, action, payload, cycle_id="cycle-1"):
    return {
        "schema_version": 1, "cycle_ref": cycle_id, "turn": turn,
        "snapshot_digest": digest_value, "action": action, "reason": "ok",
        action: payload,
    }


def propose(value):
    def build(digest_value, turn):
        return envelope(digest_value, turn, "propose", {
            "hypothesis": "threshold probe",
            "control_ref": CONTROL_REF,
            "expected_effect": "more matches",
            "candidates": [{"name": f"c{value}", "changes": [
                {"op": "set_full_threshold", "category": "general", "value": value}]}],
        })
    return build


def finish(digest_value, turn):
    return envelope(digest_value, turn, "finish", {
        "conclusion": "done", "grounds": [{"ref": CONTROL_REF, "note": ""}], "unknowns": [],
    })


class FakeSender:
    """Scripted sender: response factories consume (digest, turn) per submit."""

    target_subject = TARGET

    def __init__(self, responses):
        self.responses = list(responses)
        self.tasks = {}
        self.by_key = {}
        self.submit_calls = []
        self.cancel_calls = []
        self.fail_first_submit_after_create = False
        self.on_status = None
        self.on_result = None

    async def submit(self, text, *, idempotency_key, kind, target_subject=None):
        self.submit_calls.append(idempotency_key)
        self.texts = getattr(self, "texts", [])
        self.texts.append(text)
        if idempotency_key in self.by_key:
            return {"task_id": self.by_key[idempotency_key]}
        payload = json.loads(text)
        digest_value = payload.get("digest") or payload["snapshot"]["snapshot_digest"]
        turn = payload.get("turn", 1)
        factory = self.responses.pop(0)
        result_text = json.dumps(factory(digest_value, turn), ensure_ascii=False)
        task_id = f"task-{len(self.tasks) + 1}"
        self.by_key[idempotency_key] = task_id
        self.tasks[task_id] = {"state": "claimed", "result": result_text}
        if self.fail_first_submit_after_create:
            self.fail_first_submit_after_create = False
            raise SenderUnavailable("response lost after create")
        return {"task_id": task_id}

    async def status(self, task_id):
        if self.on_status:
            self.on_status()
        task = self.tasks[task_id]
        calls = task.get("status_calls", 0) + 1
        task["status_calls"] = calls
        if getattr(self, "expire_after_claim", False) and calls >= 2:
            task["state"] = "queued"
        elif calls >= 2:
            task["state"] = "reported"
        return {"task_id": task_id, "state": task["state"],
                "target_principal": TARGET}

    async def result(self, task_id):
        if self.on_result:
            self.on_result()
        return {"task_id": task_id, "state": "reported",
                "result": self.tasks[task_id]["result"], "target_principal": TARGET}

    async def cancel(self, task_id):
        self.cancel_calls.append(task_id)
        self.tasks[task_id]["state"] = "cancelled"
        return {"task_id": task_id, "state": "cancelled", "target_principal": TARGET}


class ContractSender(FakeSender):
    """Simulator that builds responses ONLY from the generated contract:
    payload key names, payload shapes, refs and change forms are read
    from the sent text, never hardcoded."""

    def __init__(self, actions):
        super().__init__([])
        self.actions = list(actions)

    async def submit(self, text, *, idempotency_key, kind, target_subject=None):
        self.submit_calls.append(idempotency_key)
        self.texts = getattr(self, "texts", [])
        self.texts.append(text)
        if idempotency_key in self.by_key:
            return {"task_id": self.by_key[idempotency_key]}
        payload = json.loads(text)
        contract = payload["response_contract"]
        action = self.actions.pop(0)
        key = contract["payload_key_by_action"][action]
        import copy as _copy

        filled = _copy.deepcopy(contract["payloads"][action])
        if action == "inspect":
            ref = next(iter(payload["inspect_refs"]))
            filled["ref"] = ref
            filled["kind"] = payload["inspect_refs"][ref]
        elif action == "propose":
            filled["control_ref"] = payload["controls"][0]
            filled["candidates"] = [{
                "name": "cand",
                "changes": [contract["candidate_change_forms"]["set_full_threshold"]],
            }]
        elif action == "finish":
            filled["grounds"] = [{"ref": payload["controls"][0], "note": ""}]
        env = {
            "schema_version": 1, "cycle_ref": payload["cycle_ref"],
            "turn": payload["turn"], "snapshot_digest": payload["digest"],
            "action": action, "reason": "ok", key: filled,
        }
        task_id = f"task-{len(self.tasks) + 1}"
        self.by_key[idempotency_key] = task_id
        self.tasks[task_id] = {"state": "claimed", "result": json.dumps(env, ensure_ascii=False)}
        return {"task_id": task_id}


class FakeServices:
    def __init__(self, baseline=None):
        self.enqueued = []
        self.advanced = []
        self.stopped = []
        self.advance_reason = "complete"
        self.advance_error = None
        self.baseline = baseline
        self.remembered_calls = []

    def attempt_seconds(self, grant_name):
        return 10.0

    def check_cache(self, grant_name, run_id, changes_list, cycle_ref=None, *, deadline_at=None):
        return {"ok": True}

    def enqueue(self, grant_name, run_id, changes_list):
        self.enqueued.append((grant_name, run_id, list(changes_list)))
        return {"run": run_id}

    def _items(self, run_id):
        from manager.optimizer_contract import apply_changes, profile_digest

        items = []
        for grant, run, changes_list in self.enqueued:
            if run != run_id:
                continue
            for pos, changes in enumerate(changes_list):
                summary = {
                    "schema": "optimizer-queue-v1", "complete": True, "reason": None,
                    "model_calls": {"wd_inference": 0, "yolo_inference": 0, "sam_inference": 0},
                    "profile_digest": profile_digest(apply_changes(self.baseline, changes)),
                }
                items.append({"position": pos, "state": "done",
                              "attempt_status": "completed", "summary": summary})
        return items

    def advance(self, grant_name, run_id):
        self.advanced.append(run_id)
        if self.advance_error is not None:
            raise self.advance_error
        return {"reason": self.advance_reason, "items": self._items(run_id)}

    def series_verified(self, grant_name, run_id, expected_changes, expected_digests):
        from manager.optimizer_contract import apply_changes, profile_digest

        recorded = [c for _g, r, c in self.enqueued if r == run_id]
        if not recorded or recorded[0] != list(expected_changes):
            return False
        if run_id not in self.advanced:
            return False
        items = self._items(run_id)
        if len(items) != len(expected_changes):
            return False
        for i, item in enumerate(items):
            summary = item["summary"]
            calls = summary.get("model_calls")
            if not isinstance(calls, dict) or not calls:
                return False  # missing counter is not zero
            if any(type(v) is not int or v != 0 for v in calls.values()):
                return False
            if summary["profile_digest"] != expected_digests[i]:
                return False
            if profile_digest(apply_changes(self.baseline, expected_changes[i])) != expected_digests[i]:
                return False
        return True

    def verified_deltas(self, grant_name, run_id, baseline_digest, snapshot):
        return getattr(self, "deltas_payload", None) or {
            "pairs": [], "note": "no_verified_baseline_pair"
        }

    def remember_pairs(self, grant_name, run_id, baseline_digest, expected_digests):
        self.remembered_calls.append((grant_name, run_id, list(expected_digests)))
        return {"remembered": len(expected_digests)}

    def verified_deltas_multi(self, pairs, baseline_digest, snapshot):
        return getattr(self, "deltas_payload", None) or {
            "pairs": [], "note": "no_verified_baseline_pair"
        }

    def status(self, grant_name, run_id):
        recorded = [c for _g, r, c in self.enqueued if r == run_id]
        if not recorded:
            raise ValueError("no series")
        if run_id in self.advanced and self.advance_error is not None:
            return {"reason": "needs_reconciliation",
                    "items": [{"state": "running", "attempt_status": "unknown"}]}
        return {"reason": "complete", "items": self._items(run_id)}

    def stop_series(self, grant_name, run_id):
        self.stopped.append(run_id)
        return {"run": run_id}


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.work = TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.fx = Fixture(Path(self.work.name))
        self.journal = DotResearchStore(self.fx.catalog)

    def create_cycle(self, cycle_id="cycle-1", **policy_over):
        policy = replace(self.fx.policy(), deadline_at=time.time() + 1800, **policy_over)
        created = self.journal.create_cycle(
            policy, owner="operator", cycle_id=cycle_id,
            access=self.fx.access, now=time.time(),
        )
        command = self.journal.enqueue_operator_command(cycle_id, "start", now=time.time())
        self.journal.apply_operator_command(command["id"], now=time.time())
        return created

    def coordinator(self, sender, services=None, memory=None):
        return DotResearchCoordinator(
            self.fx.catalog, self.fx.access, self.journal, sender,
            services=services or FakeServices(baseline=self.fx.baseline["profile"]),
            memory_check=memory or (lambda limits: {"ok": True}),
            poll_seconds=0, sleep=lambda s: asyncio.sleep(0),
        )

    def run_cycle(self, sender, services=None, memory=None):
        coord = self.coordinator(sender, services, memory)
        return asyncio.run(coord.run_cycle("cycle-1", owner="coord-1"))

    # 3.1 -----------------------------------------------------------------
    def test_two_series_then_finish_without_opencode(self):
        self.create_cycle()
        services = FakeServices(baseline=self.fx.baseline["profile"])
        sender = FakeSender([propose(0.5), propose(0.6), finish])
        result = self.run_cycle(sender, services)
        self.assertEqual(result["state"], "finished")
        self.assertEqual([r for _g, r, _c in services.enqueued], self.fx.runs)
        self.assertEqual(len(services.advanced), 2)
        loaded = DotResearchStore(self.fx.catalog).get_cycle("cycle-1")
        self.assertEqual(loaded["usage"]["series"], 2)
        self.assertEqual(loaded["usage"]["turns"], 3)

    def test_duplicate_proposal_finishes_without_second_series(self):
        self.create_cycle()
        services = FakeServices(baseline=self.fx.baseline["profile"])
        sender = FakeSender([propose(0.5), propose(0.5), finish])
        result = self.run_cycle(sender, services)
        self.assertEqual(result["state"], "finished")
        self.assertEqual(len(services.enqueued), 1)  # duplicate not relaunched

    # 3.2 -----------------------------------------------------------------
    def test_memory_unavailable_pauses_before_enqueue(self):
        self.create_cycle()
        services = FakeServices(baseline=self.fx.baseline["profile"])
        sender = FakeSender([propose(0.5)])
        result = self.run_cycle(sender, services, memory=lambda limits: None)
        self.assertEqual(result["state"], "paused")
        self.assertEqual(services.enqueued, [])

    def _assert_cache_pause(self, planned, reason):
        self.create_cycle()
        services = ManagerServices(self.fx.access)
        with patch("manager.optimizer_api.subprocess.run", side_effect=[planned]) as worker, \
                patch.object(services, "enqueue") as enqueue:
            result = self.run_cycle(FakeSender([propose(0.5)]), services)
        worker.assert_called_once()
        self.assertEqual(worker.call_args.args[0][-1], "--plan")
        self.assertEqual(worker.call_args.kwargs["stderr"], subprocess.DEVNULL)
        self.assertEqual(worker.call_args.kwargs["timeout"], 27)
        enqueue.assert_not_called()
        self.assertEqual(result["state"], "paused")
        self.assertEqual(result["usage"]["series"], 0)
        events = DotResearchStore(self.fx.catalog).events("cycle-1")
        self.assertEqual(events[0]["reason"], reason)
        self.assertNotIn("private-worker-detail", json.dumps(events))
        from manager.dot_research_api import _summary
        restarted = DotResearchStore(self.fx.catalog)
        self.assertEqual(_summary(restarted.get_cycle("cycle-1"))["stop_reason"], reason)
        cmd = restarted.enqueue_operator_command("cycle-1", "resume")
        self.assertEqual(restarted.apply_operator_command(cmd["id"])["status"], "applied")
        self.assertIsNone(_summary(restarted.get_cycle("cycle-1"))["stop_reason"])

    def _expired_cache(self, timed_out):
        self.create_cycle()
        services = ManagerServices(self.fx.access)
        deadline = self.journal.get_cycle("cycle-1")["deadline_at"]
        now = [deadline - 5]

        def late(*args, **kwargs):
            self.assertEqual(kwargs["timeout"], 5)
            now[0] = deadline + 1
            if timed_out:
                raise subprocess.TimeoutExpired("worker", 5)
            summary = dict(ready=True, estimated_calls=ZERO, deferred_regions=0,
                           invalid_inputs=0, missing_resources=0)
            return subprocess.CompletedProcess([], 0, json.dumps([summary]))

        with patch("time.time", side_effect=lambda: now[0]), \
                patch("manager.optimizer_api.subprocess.run", side_effect=late) as worker, \
                patch.object(services, "enqueue") as enqueue:
            result = self.run_cycle(FakeSender([propose(.5)]), services)
        worker.assert_called_once()
        enqueue.assert_not_called()
        restarted = DotResearchStore(self.fx.catalog)
        self.assertEqual(result["state"], "stopped")
        saved = restarted.get_cycle("cycle-1")
        self.assertEqual((saved["stop_reason"], saved["deadline_at"], saved["usage"]["series"]),
                         ("deadline", deadline, 0))
        self.assertTrue(any(e["kind"] == "check_expired" and e["reason"] ==
                            ("cache_timeout" if timed_out else "deadline")
                            for e in restarted.events("cycle-1")))
        self.assertFalse(any(i["kind"] == "enqueue_series" for i in restarted.intents("cycle-1")))

    def test_expired_cache_timeout(self):
        self._expired_cache(True)

    def test_expired_cache_late_success(self):
        self._expired_cache(False)

    def test_contradictory_ready_deferred_is_unavailable(self):
        entry = dict(ready=True, estimated_calls=ZERO, deferred_regions=1, invalid_inputs=0, missing_resources=0)
        self._assert_cache_pause(subprocess.CompletedProcess([], 0, json.dumps([entry])), "cache_unavailable")

    def test_reuse_only_never_plans_inference_even_on_miss(self):
        entry = dict(ready=False, estimated_calls=dict(ZERO, wd_full=1), deferred_regions=0,
                     invalid_inputs=0, missing_resources=0)
        self._assert_cache_pause(subprocess.CompletedProcess([], 0, json.dumps([entry])), "cache_unavailable")

    def test_cache_missing_pauses_without_enqueue(self):
        summary = dict(ready=False, estimated_calls=ZERO, deferred_regions=0,
                       invalid_inputs=0, missing_resources=0)
        self._assert_cache_pause(subprocess.CompletedProcess([], 0, json.dumps([summary])), "cache_missing")

    def test_plan_watchdog_timeout(self):
        self._assert_cache_pause(subprocess.CalledProcessError(
            124, "worker", stderr=b"private-worker-detail"), "cache_timeout")

    def test_plan_parent_timeout(self):
        self._assert_cache_pause(subprocess.TimeoutExpired(
            "worker", 27, stderr=b"private-worker-detail"), "cache_timeout")

    def test_plan_crash_is_not_cache_miss(self):
        self._assert_cache_pause(subprocess.CalledProcessError(
            1, "worker", stderr=b"private-worker-detail"), "cache_unavailable")

    def test_incomplete_plan_is_not_ready(self):
        result = subprocess.CompletedProcess([], 0, b'[{"ready":true}]')
        self._assert_cache_pause(result, "cache_unavailable")

    def test_invalid_inputs_are_not_cache_misses(self):
        summary = dict(ready=False, estimated_calls=ZERO, deferred_regions=0,
                       invalid_inputs=1, missing_resources=0)
        self._assert_cache_pause(subprocess.CompletedProcess([], 0, json.dumps([summary])), "cache_unavailable")

    def test_budget_exhaustion_preserved_after_restart(self):
        from manager.dot_research_policy import ResearchLimits

        self.create_cycle(
            limits=replace(ResearchLimits.pilot(), max_dot_turns=1, max_series=1),
            permissions=(self.fx.permission("perm-0", 0),),
        )
        sender = FakeSender([propose(0.5), propose(0.6)])
        result = self.run_cycle(sender, FakeServices(baseline=self.fx.baseline["profile"]))
        self.assertEqual(result["state"], "paused")
        reopened = DotResearchStore(Catalog(self.fx.root / "manager"))
        self.assertEqual(reopened.get_cycle("cycle-1")["usage"]["turns"], 1)

    # 3.3 -----------------------------------------------------------------
    def test_submit_crash_reconciles_without_duplicate_task(self):
        self.create_cycle()
        sender = FakeSender([propose(0.5), finish])
        sender.fail_first_submit_after_create = True
        first = self.run_cycle(sender, FakeServices(baseline=self.fx.baseline["profile"]))
        self.assertEqual(first["state"], "paused")
        self.assertEqual(len(sender.tasks), 1)
        # operator resume after reconciliation (pause -> prepared by store)
        self.journal.transition(
            "cycle-1", "coord-1", first["generation"], "prepared", now=NOW + 100
        )
        second = self.run_cycle(sender, FakeServices(baseline=self.fx.baseline["profile"]))
        self.assertEqual(second["state"], "finished")
        # first turn resubmitted under the SAME idempotency key (no duplicate
        # bridge task for turn 1); task-2 is the legitimate next turn
        self.assertEqual(sender.submit_calls[:2], ["cycle-1:1", "cycle-1:1"])
        self.assertEqual(sender.by_key["cycle-1:1"], "task-1")
        self.assertEqual(len(sender.tasks), 2)

    def test_advance_crash_pauses_and_restart_does_not_repeat(self):
        self.create_cycle()
        services = FakeServices(baseline=self.fx.baseline["profile"])
        services.advance_error = RuntimeError("worker died")
        sender = FakeSender([propose(0.5)])
        first = self.run_cycle(sender, services)
        self.assertEqual(first["state"], "paused")
        self.assertEqual(len(services.enqueued), 1)
        self.assertEqual(len(services.advanced), 1)
        again = self.run_cycle(sender, services)  # paused requires operator resume first
        self.assertEqual(again["state"], "paused")
        self.assertEqual(len(services.enqueued), 1)
        self.assertEqual(len(services.advanced), 1)

    def test_lease_expiry_pauses_without_resubmit(self):
        self.create_cycle()
        sender = FakeSender([propose(0.5)])
        sender.expire_after_claim = True
        services = FakeServices(baseline=self.fx.baseline["profile"])
        result = self.run_cycle(sender, services)
        self.assertEqual(result["state"], "paused")
        self.assertEqual(len(sender.submit_calls), 1)  # no resubmit after expiry
        self.assertEqual(services.enqueued, [])

    def test_full_path_real_manager_services_two_grants(self):
        """Сквозной путь: настоящий OptimizerAccess (2 гранта/2 run),
        настоящий ManagerServices + snapshot/DecisionPolicy; подменены
        только граница вычислений (worker.launch, _plan_in_worker) и
        сетевой клиент Dot (FakeSender читает лишь отправленный текст)."""
        import json as _json

        from Scripts.artifact_store import atomic_write
        from manager.optimizer_contract import canonical, digest as contract_digest

        # raw cycle without the helper's auto-start, to prove the gate
        from dataclasses import replace as _replace

        policy = _replace(self.fx.policy(), deadline_at=time.time() + 1800)
        self.journal.create_cycle(
            policy, owner="operator", cycle_id="cycle-1",
            access=self.fx.access, now=time.time(),
        )
        def propose_two(digest_value, turn):
            return envelope(digest_value, turn, "propose", {
                "hypothesis": "threshold probe",
                "control_ref": CONTROL_REF,
                "expected_effect": "more matches",
                "candidates": [
                    {"name": "base", "changes": [
                        {"op": "set_full_threshold", "category": "general", "value": 0.35}]},
                    {"name": "cand", "changes": [
                        {"op": "set_full_threshold", "category": "general", "value": 0.5}]},
                ],
            })

        sender = FakeSender([propose_two, propose(0.6), finish])
        not_started = self.run_cycle(sender)
        self.assertEqual(not_started["state"], "prepared")
        self.assertEqual(sender.submit_calls, [])
        command = self.journal.enqueue_operator_command("cycle-1", "start")
        self.journal.apply_operator_command(command["id"])

        def fake_plan(grant_name, access_ctx, run, snapshot, profiles, *, deadline_at=None):
            return [
                {"ready": True, "estimated_calls": ZERO,
                 "deferred_regions": 0, "invalid_inputs": 0, "missing_resources": 0}
                for _ in profiles
            ]

        self.fx.access._plan_in_worker = fake_plan

        def fake_launch(directory):
            request = _json.loads((directory / "request.json").read_bytes())
            threshold = request["profile"]["full"]["gen_threshold"]
            tags = {"1girl": 0.99}
            if 0.35 < threshold <= 0.5:
                tags["bow"] = 0.8
            frames = {
                frame["id"]: {
                    "complete": True,
                    "merged_tags": {"general": tags, "character": {}},
                    "provenance": {
                        tag: {"source": "full", "model_score": score}
                        for tag, score in tags.items()
                    },
                }
                for frame in request["frames"]
            }
            from manager.optimizer_contract import profile_digest

            receipt = {
                "schema_version": 1, "attempt": request["attempt"],
                "request_digest": contract_digest(request), "seconds": 0.25,
                "cost": 0, "complete": True, "reason": None,
                "report": {
                    "plan": {"profile_digest": profile_digest(request["profile"])},
                    "run_id": request["attempt"],
                    "frames": frames,
                    "issues": [], "costs": {"model_calls": {
                        "wd_inference": 0, "yolo_inference": 0, "sam_inference": 0,
                        "wd_load": 0, "yolo_load": 0}, "geometry_attempts": {}}},
            }
            atomic_write(directory / "receipt.json", canonical(receipt).encode("utf-8"))
            return 0

        for queue in self.fx.access.queues.values():
            queue.worker.launch = fake_launch

        coord = DotResearchCoordinator(
            self.fx.catalog, self.fx.access, self.journal, sender,
            services=None,  # real ManagerServices
            memory_check=lambda limits: {"ok": True},
            poll_seconds=0, sleep=lambda s: asyncio.sleep(0),
        )
        result = asyncio.run(coord.run_cycle("cycle-1", owner="coord-1"))
        self.assertEqual(result["state"], "finished", result)
        self.assertEqual(result["usage"]["series"], 2)
        with self.fx.catalog.open() as db:
            for run_id, expected_count in zip(self.fx.runs, (2, 1)):
                states = [r[0] for r in db.execute(
                    "SELECT state FROM optimizer_queue_items WHERE run=? ORDER BY position",
                    (run_id,),
                ).fetchall()]
                self.assertEqual(states, ["completed"] * expected_count, (run_id, states))
                results = db.execute(
                    """SELECT a.result FROM optimizer_attempts a
                       JOIN optimizer_run_attempts l ON l.attempt=a.id WHERE l.run=?""",
                    (run_id,),
                ).fetchall()
                self.assertTrue(results)
                for (raw,) in results:
                    calls = json.loads(raw).get("model_calls") or {}
                    self.assertTrue(all(v == 0 for v in calls.values()), calls)
        # third sent text carries the verified bow delta from the real receipt
        third = json.loads(sender.texts[2])
        gained = [p for p in third["previous"]["pairs"] if p["tag"] == "bow" and p["gained"]]
        self.assertTrue(gained, third["previous"])
        # verified pair inside run-0 was recorded via the standard trial path
        with self.fx.catalog.open() as db:
            trials = db.execute(
                "SELECT COUNT(*) FROM optimizer_memory_trials WHERE run=?", (self.fx.runs[0],)
            ).fetchone()[0]
        self.assertEqual(trials, 1)
        # tampered receipt fails strict verification (hash-checked)
        from manager.dot_research_coordinator import ManagerServices

        services = ManagerServices(self.fx.access)
        pair_changes = [
            [{"op": "set_full_threshold", "category": "general", "value": 0.35}],
            [{"op": "set_full_threshold", "category": "general", "value": 0.5}],
        ]
        from manager.optimizer_contract import apply_changes, profile_digest

        digests = [
            profile_digest(apply_changes(self.fx.baseline["profile"], one))
            for one in pair_changes
        ]
        self.assertTrue(services.series_verified("grant-0", self.fx.runs[0], pair_changes, digests))
        with self.fx.catalog.open() as db:
            receipt_path = db.execute(
                "SELECT path FROM optimizer_artifacts WHERE kind='optimizer_receipt' LIMIT 1"
            ).fetchone()[0]
        Path(receipt_path).write_bytes(Path(receipt_path).read_bytes() + b"tamper")
        self.assertFalse(services.series_verified("grant-0", self.fx.runs[0], pair_changes, digests))

    def test_contract_examples_from_sent_text_pass_real_validator(self):
        self.create_cycle()
        sender = ContractSender(["inspect", "propose", "finish"])
        result = self.run_cycle(
            sender, FakeServices(baseline=self.fx.baseline["profile"])
        )
        self.assertEqual(result["state"], "finished", result)
        # decisions journal holds both validated responses for the operator
        decisions = self.journal.decisions("cycle-1")
        self.assertEqual([d["action"] for d in reversed(decisions)], ["inspect", "propose", "finish"])

    # 3.4 -----------------------------------------------------------------
    def test_stop_before_send_never_submits(self):
        self.create_cycle()
        command = self.journal.enqueue_operator_command("cycle-1", "stop", now=NOW + 1)
        self.journal.apply_operator_command(command["id"], now=NOW + 2)
        sender = FakeSender([propose(0.5)])
        result = self.run_cycle(sender, FakeServices(baseline=self.fx.baseline["profile"]))
        self.assertEqual(result["state"], "stopped")
        self.assertEqual(sender.submit_calls, [])

    def test_revoke_during_awaiting_blocks_late_response(self):
        self.create_cycle()
        services = FakeServices(baseline=self.fx.baseline["profile"])
        sender = FakeSender([propose(0.5)])
        journal = self.journal

        def revoke_now():
            cmd = journal.enqueue_operator_command("cycle-1", "revoke", now=NOW + 5)
            journal.apply_operator_command(cmd["id"], now=NOW + 6)

        sender.on_status = revoke_now
        result = self.run_cycle(sender, services)
        self.assertEqual(result["state"], "stopped")
        self.assertEqual(services.enqueued, [])  # late response discarded

    def test_stop_only_stops_own_series(self):
        self.create_cycle()
        services = FakeServices(baseline=self.fx.baseline["profile"])
        sender = FakeSender([propose(0.5), finish])
        journal = self.journal

        def stop_after_enqueue():
            if services.enqueued and not getattr(stop_after_enqueue, "done", False):
                stop_after_enqueue.done = True
                cmd = journal.enqueue_operator_command("cycle-1", "stop", now=NOW + 5)
                journal.apply_operator_command(cmd["id"], now=NOW + 6)

        # stop is applied by the test right after the first advance returns
        real_advance = services.advance

        def advance_then_stop(grant, run_id):
            out = real_advance(grant, run_id)
            stop_after_enqueue()
            return out

        services.advance = advance_then_stop
        result = self.run_cycle(sender, services)
        self.assertEqual(result["state"], "stopped")
        self.assertEqual(services.stopped, [self.fx.runs[0]])  # own series only


if __name__ == "__main__":
    unittest.main(verbosity=2)

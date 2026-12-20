import copy
import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audit.dot_research_warmup import (
    GroupBudgetGuard,
    WarmupBlocked,
    WarmupLimits,
    _expected_continuation_digest,
    _extract_worker_summary,
    _journal_lock,
    _project_inner_report,
    _sanitize_inner_projection,
    _verify_stage,
    run_warmup,
)
from audit.test_dot_research_pilot import baseline_profile as pilot_baseline, bounds as pilot_bounds

HASH_A = "a" * 64
FRAMES = [
    {"id": "f1.png", "image_sha256": "1" * 64, "label_status": "none"},
    {"id": "f2.png", "image_sha256": "2" * 64, "label_status": "none"},
    {"id": "f3.png", "image_sha256": "3" * 64, "label_status": "none"},
    {"id": "f4.png", "image_sha256": "4" * 64, "label_status": "none"},
]
IDS = [f["id"] for f in FRAMES]
LETTERS = ("A", "B", "C", "D", "E", "F")


def warmup_baseline():
    profile = pilot_baseline()
    profile["tagger"] = {
        "model": "caformer_b36",
        "weights_sha256": HASH_A,
        "labels_sha256": HASH_A,
        "preprocess": {"input_size": 448},
    }
    for det in profile["detectors"]:
        det["model_path"] = "person_yolov8s-seg.pt" if det["name"] == "person" else "face_yolov9c.pt"
        det["model_sha256"] = HASH_A
    return profile


def warmup_bounds():
    b = pilot_bounds()
    b["detectors"] = ["person", "face"]
    return b


def _row(complete, complete_ids, evidence_ids, evidence_keys, sources):
    return {
        "complete": complete,
        "frames_complete": len(complete_ids),
        "complete_frame_ids": list(complete_ids),
        "evidence_refs": len(evidence_ids),
        "evidence_frame_ids": list(evidence_ids),
        "evidence_keys": list(evidence_keys),
        "sources_present": list(sources),
        "issue_stages": [],
    }


class FakeBatchFactory:
    def __init__(self, behavior=None):
        self.calls = []
        self.timeouts = []
        self.behavior = behavior or {}

    def __call__(self, profiles, frames, operation, timeout_s=None):
        self.calls.append(operation)
        self.timeouts.append(timeout_s)
        ids = [f["id"] for f in frames]
        if operation == "estimate":
            total = 9999 if self.behavior.get("estimate") == "spike_calls" else 42
            return {
                "estimated_calls_total": total,
                "estimated_by_stage": {"wd_inference": 24, "yolo_inference": 18},
                "deferred_regions": 8,
                "profiles_ready": {letter: False for letter in profiles},
            }
        per_profile = {}
        for letter in profiles:
            if self.behavior.get(operation) == "fail_at_c" and letter >= "C":
                per_profile[letter] = _row(False, [], [], [], ["person"] if letter != "D" else ["face"])
            elif self.behavior.get(operation) == "missing_cell" and letter == "A":
                per_profile[letter] = _row(False, ids[:3], ids[:3], [f"ev-{letter}"], ["person", "face"])
            else:
                sources = ["face"] if letter == "D" else ["person", "face"]
                per_profile[letter] = _row(True, ids, ids, [f"ev-{letter}-0", f"ev-{letter}-1"], sources)
        if self.behavior.get(operation) == "missing_costs":
            return {"per_profile": per_profile, "total_seconds": 1.0}
        if self.behavior.get(operation) == "empty_costs":
            return {
                "per_profile": per_profile, "model_calls_total": 0, "total_seconds": 1.0,
                "guard": {"reserved_calls": 0, "reserved_crops": 0, "loaders": [], "groups_checked": 0},
            }
        calls = 0 if operation == "check" else 42
        if self.behavior.get(operation) == "check_calls":
            calls = 3
        return {
            "per_profile": per_profile,
            "model_calls_total": calls,
            "total_seconds": 10.0 if operation == "warmup" else 0.5,
            "guard": {"reserved_calls": 42, "reserved_crops": 8, "loaders": ["wd", "yolo"], "groups_checked": 3},
            "telemetry": {"samples": 10, "min_available_bytes": 2**30, "peak_private_bytes": 123,
                          "status": "completed", "stop_reason": None},
        }


class WarmupTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.wd = root / "wd"
        self.wd.mkdir()
        (self.wd / "model.safetensors").write_bytes(b"weights")
        (self.wd / "selected_tags.csv").write_text("name,category\nbow,0\n")
        self.person = root / "person_yolov8s-seg.pt"
        self.face = root / "face_yolov9c.pt"
        self.person.write_bytes(b"person")
        self.face.write_bytes(b"face")
        self.settings = {
            "wd_models": {"caformer_b36": str(self.wd)},
            "yolo_models": {"person_yolov8s-seg.pt": str(self.person), "face_yolov9c.pt": str(self.face)},
            "dataset_root": str(root),
            "store_path": str(root / "store"),
        }
        self.snapshot = {"schema_version": 1, "frames": copy.deepcopy(FRAMES)}
        self.journal = root / "journal.jsonl"

    def digest_ok(self, path):
        return HASH_A

    def run_warmup(self, factory, **over):
        kw = dict(
            catalog_path="unused",
            split_id="split-new",
            baseline_profile=warmup_baseline(),
            bounds=warmup_bounds(),
            worker_settings=self.settings,
            executor_factory=factory,
            memory_preflight=lambda: True,
            digest_fn=self.digest_ok,
            versions_fn=lambda settings: {"fixture": 1},
            snapshot_loader=lambda: copy.deepcopy(self.snapshot),
            journal_path=self.journal,
        )
        kw.update(over)
        return run_warmup(**kw)

    def dry_digest(self, factory=None):
        report = self.run_warmup(factory or FakeBatchFactory(), dry_run=True)
        self.assertEqual(report.status, "dry_run", report)
        return report.plan_digest

    def test_dry_run_digest_stable_and_estimates(self):
        factory = FakeBatchFactory()
        report = self.run_warmup(factory, dry_run=True)
        self.assertEqual(report.status, "dry_run")
        self.assertEqual(report.plan_digest, self.dry_digest())
        self.assertEqual(factory.calls, ["estimate"])
        self.assertTrue(report.pins_verified)

    def test_confirmation_required_before_any_execution(self):
        factory = FakeBatchFactory()
        report = self.run_warmup(factory)
        self.assertEqual(report.status, "blocked")
        self.assertIn("confirmation_missing", report.reasons)
        self.assertEqual(factory.calls, [])
        report2 = self.run_warmup(factory, confirm_digest="0" * 64)
        self.assertEqual(report2.status, "blocked")
        self.assertEqual(factory.calls, [])

    def test_journal_required_and_locked(self):
        factory = FakeBatchFactory()
        report = self.run_warmup(factory, journal_path=None, confirm_digest="x")
        self.assertEqual(report.status, "blocked")
        self.assertIn("journal_required", report.reasons)
        self.assertEqual(factory.calls, [])
        with _journal_lock(self.journal):
            locked = self.run_warmup(factory, confirm_digest="x")
        self.assertEqual(locked.status, "blocked")
        self.assertIn("journal_locked", locked.reasons)
        self.assertEqual(factory.calls, [])

    def test_memory_below_reserve_blocks(self):
        factory = FakeBatchFactory()
        report = self.run_warmup(
            factory, confirm_digest=self.dry_digest(),
            memory_preflight=lambda: (_ for _ in ()).throw(RuntimeError("reserve")),
        )
        self.assertEqual(report.status, "blocked")
        self.assertEqual(factory.calls, [])

    def test_frames_not_four_blocked(self):
        factory = FakeBatchFactory()
        snap3 = {"schema_version": 1, "frames": FRAMES[:3]}
        report = self.run_warmup(factory, snapshot_loader=lambda: copy.deepcopy(snap3), confirm_digest="x")
        self.assertEqual(report.status, "blocked")
        self.assertIn("frames_not_four_unique", report.reasons)
        dup = {"schema_version": 1, "frames": FRAMES[:3] + [FRAMES[0]]}
        report2 = self.run_warmup(factory, snapshot_loader=lambda: copy.deepcopy(dup), confirm_digest="x")
        self.assertIn("frames_not_four_unique", report2.reasons)

    def test_pin_mismatch_blocks(self):
        def bad_digest(path):
            return "0" * 64 if "face" in str(path) else HASH_A

        report = self.run_warmup(FakeBatchFactory(), digest_fn=bad_digest, confirm_digest="x")
        self.assertEqual(report.status, "blocked")
        self.assertTrue(any(r.startswith("detector_pin") for r in report.reasons))

    def test_estimate_spike_blocks_before_warmup(self):
        factory = FakeBatchFactory(behavior={"estimate": "spike_calls"})
        report = self.run_warmup(factory, confirm_digest=self.dry_digest())
        self.assertEqual(report.status, "blocked")
        self.assertIn("estimate_exceeds_limits", report.reasons)
        self.assertEqual(factory.calls, ["estimate"])  # warmup never started

    def test_warmup_incomplete_no_retry_and_uncertain_next_run(self):
        digest = self.dry_digest()
        factory = FakeBatchFactory(behavior={"warmup": "fail_at_c"})
        report = self.run_warmup(factory, confirm_digest=digest)
        self.assertEqual(report.status, "incomplete")
        self.assertEqual(report.profiles_completed, ("A", "B"))
        self.assertEqual(factory.calls, ["estimate", "warmup"])  # one batch, no retry
        factory2 = FakeBatchFactory()
        report2 = self.run_warmup(factory2, confirm_digest=digest)
        self.assertEqual(report2.status, "blocked")
        self.assertIn("uncertain_previous_run", report2.reasons)
        self.assertEqual(factory2.calls, [])

    def test_warmup_success_then_resume_skips_execution(self):
        factory = FakeBatchFactory()
        digest = self.dry_digest()
        report = self.run_warmup(factory, confirm_digest=digest)
        self.assertEqual(report.status, "warmed", report)
        self.assertEqual(report.cells_present, 24)
        self.assertEqual(report.model_calls_total, 42)
        self.assertEqual(len(report.evidence_new), 12)
        self.assertIsNotNone(report.telemetry)
        factory2 = FakeBatchFactory()
        report2 = self.run_warmup(factory2, confirm_digest=digest)
        self.assertEqual(report2.status, "warmed")
        self.assertEqual(factory2.calls, [])  # resumed from journal, not re-run
        self.assertEqual(len(report2.evidence_reused), 12)

    def test_check_only_ready_24_and_timeout_plumbing(self):
        factory = FakeBatchFactory()
        report = self.run_warmup(factory, confirm_digest=self.dry_digest(), check_only=True)
        self.assertEqual(report.status, "ready_24", report)
        self.assertEqual(report.cells_present, 24)
        self.assertEqual(factory.calls, ["check"])
        self.assertTrue(all(0 < t <= 1200 for t in factory.timeouts))

    def test_check_missing_cell_blocks(self):
        factory = FakeBatchFactory(behavior={"check": "missing_cell"})
        report = self.run_warmup(factory, confirm_digest=self.dry_digest(), check_only=True)
        self.assertEqual(report.status, "incomplete")
        self.assertIn("reuse_not_ready:A", report.reasons)

    def test_check_nonzero_calls_blocked(self):
        factory = FakeBatchFactory(behavior={"check": "check_calls"})
        report = self.run_warmup(factory, confirm_digest=self.dry_digest(), check_only=True)
        self.assertEqual(report.status, "blocked")
        self.assertIn("reuse_model_calls_nonzero", report.reasons)

    def test_missing_costs_rejected_not_zero_filled(self):
        factory = FakeBatchFactory(behavior={"warmup": "missing_costs"})
        report = self.run_warmup(factory, confirm_digest=self.dry_digest())
        self.assertEqual(report.status, "incomplete")
        self.assertIn("executor_summary_invalid", report.reasons)

    def test_limits_validation_guardrails(self):
        with self.assertRaises(WarmupBlocked):
            WarmupLimits(reserve_mib=100)
        with self.assertRaises(WarmupBlocked):
            WarmupLimits(tree_limit_mib=99999)
        with self.assertRaises(WarmupBlocked):
            WarmupLimits(max_model_calls=True)
        with self.assertRaises(WarmupBlocked):
            WarmupLimits(max_wall_seconds=float("inf"))


class GroupGuardTest(unittest.TestCase):
    @staticmethod
    def _report(calls=None, actions=None, **over):
        counters = {"wd_load": 0, "wd_inference": 0, "yolo_load": 0, "yolo_inference": 0, "sam_inference": 0}
        counters.update(calls or {})
        report = {"ok": True, "complete": True, "status": "completed",
                  "counters": counters, "actions": actions or []}
        report.update(over)
        return report

    @staticmethod
    def _req(group_id="g1", key="k1"):
        return {
            "group": {"group_id": group_id, "loader": "yolo", "model_key": "yolo-model", "keys": [key]},
            "actions": [{"computation_key": key, "stage": "yolo_geometry", "status": "missing"}],
        }

    def _guard(self, inner, *, max_calls=100, max_crops=3, verified=None):
        return GroupBudgetGuard(
            inner, max_model_calls=max_calls, max_regions_total=max_crops,
            deadline_monotonic=1e18, verify_fn=lambda: verified.append(1) if verified is not None else None,
        )

    def test_deferred_expansion_over_crop_limit_never_reaches_wd(self):
        calls = []

        def inner(request):
            calls.append(request["group"]["loader"])
            return self._report()

        verified = []
        guard = self._guard(inner, verified=verified)
        geo = {
            "group": {"group_id": "g1", "loader": "yolo_geometry", "model_key": "yolo-model", "keys": ["k-geo"]},
            "actions": [{"computation_key": "k-geo", "stage": "yolo_geometry", "status": "missing"}],
        }
        guard(geo)
        self.assertEqual(calls, ["yolo_geometry"])
        wd = {
            "group": {"group_id": "g2", "loader": "wd", "model_key": "wd-model", "keys": [f"crop-{i}" for i in range(5)]},
            "actions": [
                {"computation_key": f"crop-{i}", "stage": "wd_crop", "status": "missing"} for i in range(5)
            ],
        }
        with self.assertRaises(WarmupBlocked):
            guard(wd)
        self.assertEqual(calls, ["yolo_geometry"])  # WD never launched
        counters = guard.counters()
        self.assertEqual(counters["reserved_calls"], 2)  # geometry load + action recorded
        self.assertEqual(counters["actual_calls"], 0)
        self.assertEqual(counters["reserved_crops"], 0)  # denied group reserved nothing
        self.assertEqual(len(verified), 1)  # verify ran for the admitted group only

    def test_load_reserved_per_group_not_per_loader_name(self):
        # loader="yolo" is shared by person+face model_keys, but each group
        # is a fresh subprocess: the load is paid per non-empty group.
        calls = []

        def inner(request):
            calls.append(request["group"]["model_key"])
            return self._report()

        guard = self._guard(inner, max_calls=3)
        g1 = {
            "group": {"group_id": "g1", "loader": "yolo", "model_key": "person-model", "keys": ["k1"]},
            "actions": [{"computation_key": "k1", "stage": "yolo_geometry", "status": "missing"}],
        }
        g2 = {
            "group": {"group_id": "g2", "loader": "yolo", "model_key": "face-model", "keys": ["k2"]},
            "actions": [{"computation_key": "k2", "stage": "yolo_geometry", "status": "missing"}],
        }
        guard(g1)  # 1 action + 1 load = 2 reserved
        with self.assertRaises(WarmupBlocked):
            guard(g2)  # +1 action +1 load = 4 > 3
        self.assertEqual(calls, ["person-model"])  # second group never launched

    def test_sam_unexpected_status_and_keys_mismatch_rejected_prelaunch(self):
        calls = []

        def inner(request):
            calls.append(1)
            return self._report()

        guard = self._guard(inner)
        base_group = {"group_id": "g", "loader": "wd", "model_key": "wd-model", "keys": ["k1"]}
        bad_requests = [
            {"group": base_group, "actions": [{"computation_key": "k1", "stage": "sam_geometry", "status": "missing"}]},
            {"group": base_group, "actions": [{"computation_key": "k1", "stage": "wd_crop", "status": "running"}]},
            {"group": base_group, "actions": [{"computation_key": "other", "stage": "wd_crop", "status": "missing"}]},
            {"group": {**base_group, "keys": ["k1", "k2"]},
             "actions": [{"computation_key": "k1", "stage": "wd_crop", "status": "missing"}]},
            {"group": base_group, "actions": [{"stage": "wd_crop", "status": "missing"}]},  # missing key field
        ]
        for req in bad_requests:
            with self.assertRaises(WarmupBlocked):
                guard(req)
        self.assertEqual(calls, [])

    def test_actual_counters_exceeded_stops_after_group(self):
        calls = []

        def inner(request):
            calls.append(1)
            return self._report(calls={"wd_inference": 99})

        guard = self._guard(inner)
        req = {
            "group": {"group_id": "g1", "loader": "wd", "model_key": "wd-model", "keys": ["k1"]},
            "actions": [{"computation_key": "k1", "stage": "wd_full", "status": "missing"}],
        }
        with self.assertRaises(WarmupBlocked) as ctx:
            guard(req)
        self.assertEqual(ctx.exception.reason, "group_counters_exceeded")
        self.assertEqual(calls, [1])  # group ran, actuals recorded, series stops here
        self.assertEqual(ctx.exception.guard["actual_calls"], 99)

    def test_missing_counters_rejected_after_group(self):
        guard = self._guard(lambda req: {"ok": True})
        req = {
            "group": {"group_id": "g1", "loader": "wd", "model_key": "wd-model", "keys": ["k1"]},
            "actions": [{"computation_key": "k1", "stage": "wd_full", "status": "missing"}],
        }
        with self.assertRaises(WarmupBlocked) as ctx:
            guard(req)
        self.assertEqual(ctx.exception.reason, "group_counters_invalid")
        self.assertEqual(ctx.exception.inner_report["outcome"], "unknown")

    def test_refused_launch_stopped_missing_distinguished(self):
        # Real ProcessGroupRunner shapes (Scripts/low_ram_runner.py):
        # counters={} accompanies status/stop_reason/failure/monitor.
        shapes = [
            ({"ok": False, "complete": False, "status": "refused", "failure": None,
              "stop_reason": "reserve_low", "counters": {}, "actions": [],
              "diagnosis": r"C:\secret\path token=abc123"},
             "refused", "group_refused", 0),
            ({"ok": False, "complete": False, "status": "failed", "failure": "launch_failed",
              "stop_reason": "launch_failed", "counters": {}, "actions": [],
              "diagnosis": r"cannot start C:\secret\worker token=abc123"},
             "launch_failed", "group_launch_failed", 0),
            ({"ok": False, "complete": False, "status": "stopped", "failure": None,
              "stop_reason": "tree_limit", "counters": {"wd_load": 0, "wd_inference": 0,
               "yolo_load": 1, "yolo_inference": 2, "sam_inference": 0},
              "actions": [{"computation_key": "k1", "stage": "yolo_geometry", "status": "computed"}],
              "diagnosis": "tree_limit"},
             "stopped", "group_stopped", 3),
            ({"ok": False, "complete": False, "status": "failed",
              "failure": "worker_result_missing", "stop_reason": None, "counters": {},
              "actions": [], "diagnosis": r"worker result missing: boom C:\secret token=abc123"},
             "worker_result_missing", "group_worker_result_missing", 0),
            ({"ok": False, "complete": False, "status": "failed", "failure": "worker_failed",
              "stop_reason": None, "counters": {"wd_load": 0, "wd_inference": 0,
               "yolo_load": 1, "yolo_inference": 1, "sam_inference": 0}, "actions": []},
             "unknown", "group_unknown_outcome", 2),
        ]
        for raw, outcome, reason, confirmed in shapes:
            with self.subTest(outcome=outcome):
                guard = self._guard(lambda req, raw=raw: raw)
                # first a completed group so partial costs accumulate
                ok_guard_req = self._req("g0", "k0")
                guard._inner = lambda req, raw=raw: (
                    self._report(calls={"yolo_load": 1, "yolo_inference": 1}) if req is ok_guard_req else raw
                )
                guard(ok_guard_req)
                with self.assertRaises(WarmupBlocked) as ctx:
                    guard(self._req("g1", "k1"))
                exc = ctx.exception
                self.assertEqual(exc.reason, reason)
                self.assertEqual(exc.inner_report["outcome"], outcome)
                self.assertEqual(exc.inner_report["failure"], _project_inner_report(raw)["failure"])
                self.assertEqual(exc.guard["actual_calls"], 2 + confirmed)
                self.assertEqual(exc.guard["confirmed_actual_calls"], 2 + confirmed)
                serialized = json.dumps({"guard": exc.guard, "inner_report": exc.inner_report})
                self.assertNotIn("secret", serialized)
                self.assertNotIn("token=abc123", serialized)
                self.assertNotIn("diagnosis", serialized)

    def test_guard_deadline_blocks_before_inner(self):
        calls = []
        guard = GroupBudgetGuard(
            lambda req: calls.append(1), max_model_calls=10, max_regions_total=10,
            deadline_monotonic=0.0, verify_fn=lambda: None,
        )
        req = {
            "group": {"group_id": "g1", "loader": "wd", "model_key": "wd-model", "keys": ["k1"]},
            "actions": [{"computation_key": "k1", "stage": "wd_full", "status": "missing"}],
        }
        with self.assertRaises(WarmupBlocked):
            guard(req)
        self.assertEqual(calls, [])



class WorkerVerifyPathsTest(unittest.TestCase):
    """The worker verification really opens the selected dataset files."""

    def _job(self, root):
        from manager.optimizer_contract import snapshot_digest

        snap = {"schema_version": 1, "frames": FRAMES}
        return {
            "frames": [{"id": f["id"], "image_sha256": f["image_sha256"]} for f in FRAMES[:1]],
            "settings": {"dataset_root": str(root), "store_path": str(root / "store")},
            "expected": {
                "snapshot_digest": snapshot_digest({**snap, "frames": FRAMES[:1]}),
                "split_id": "split-new",
                "catalog_path": "unused",
            },
        }

    def test_missing_file_and_wrong_bytes_rejected(self):
        from unittest.mock import patch

        from manager import optimizer_data as data

        def fake_verify_pixels(snapshot, load_image):
            for f in snapshot["frames"]:
                load_image(f["id"])
            return snapshot

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = self._job(root)
            with (
                patch.object(data, "search_snapshot", return_value={"schema_version": 1, "frames": FRAMES[:1]}),
                patch.object(data, "assert_search_open", return_value=None),
                patch.object(data, "verify_pixels", side_effect=fake_verify_pixels),
                patch("manager.catalog.Catalog") as catalog_cls,
            ):
                from contextlib import contextmanager

                @contextmanager
                def _open(write=False):
                    yield object()

                catalog_cls.return_value.open = _open
                with self.assertRaises(Exception):
                    _verify_stage(job)  # file does not exist yet
                (root / "f1.png").write_bytes(b"not the pinned bytes")
                with self.assertRaises(Exception):
                    _verify_stage(job)  # hash mismatch


class ContinuationTest(unittest.TestCase):
    def setUp(self):
        self.warmup = WarmupTest()
        self.warmup.setUp()
        self.addCleanup(self.warmup.tmp.cleanup)

    def _journal_events(self):
        return [json.loads(line) for line in self.warmup.journal.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _interrupted(self):
        digest = self.warmup.dry_digest()
        factory = FakeBatchFactory(behavior={"warmup": "fail_at_c"})
        report = self.warmup.run_warmup(factory, confirm_digest=digest)
        self.assertEqual(report.status, "incomplete")
        events = self._journal_events()
        last = [e for e in events if e.get("event") == "warmup_interrupted"][-1]
        token, _sha = _expected_continuation_digest(
            digest, self.warmup.journal, [], last.get("reason"))
        return digest, token

    def test_continuation_success_deducts_prior_reservation(self):
        digest, token = self._interrupted()
        factory = FakeBatchFactory()
        report = self.warmup.run_warmup(factory, confirm_digest=digest, continuation_digest=token)
        self.assertEqual(report.status, "warmed", report)
        self.assertEqual(report.model_calls_total, 10 + 42)  # prior reservation deducted
        self.assertGreaterEqual(report.compute_seconds_total, 39.0)
        events = self._journal_events()
        kinds = [e.get("event") for e in events]
        self.assertIn("continuation_authorized", kinds)
        auth_at = kinds.index("continuation_authorized")
        self.assertEqual(kinds[auth_at + 1], "warmup_started")  # appended before execution
        auth = events[auth_at]
        self.assertEqual(auth["prior_reserved_calls"], 10)
        self.assertEqual(auth["prior_seconds"], 39.0)
        self.assertEqual(auth["continuation_digest"], token)

    def test_wrong_token_and_old_confirmation_alone_refused(self):
        digest, _token = self._interrupted()
        factory = FakeBatchFactory()
        report = self.warmup.run_warmup(factory, confirm_digest=digest)
        self.assertEqual(report.reasons, ("uncertain_previous_run",))
        report2 = self.warmup.run_warmup(factory, confirm_digest=digest, continuation_digest="0" * 64)
        self.assertEqual(report2.status, "blocked")
        self.assertEqual(report2.reasons, ("continuation_digest_mismatch",))
        self.assertEqual(factory.calls, [])
        self.assertNotIn("continuation_authorized", [e.get("event") for e in self._journal_events()])

    def test_continuation_reuse_after_interrupted_continuation_refused(self):
        digest, token = self._interrupted()
        factory = FakeBatchFactory(behavior={"warmup": "fail_at_c"})
        report = self.warmup.run_warmup(factory, confirm_digest=digest, continuation_digest=token)
        self.assertEqual(report.status, "incomplete")
        factory2 = FakeBatchFactory()
        report2 = self.warmup.run_warmup(factory2, confirm_digest=digest, continuation_digest=token)
        self.assertEqual(report2.status, "blocked")
        self.assertEqual(report2.reasons, ("continuation_already_used",))
        self.assertEqual(factory2.calls, [])

    def test_continuation_without_interruption_not_applicable(self):
        factory = FakeBatchFactory()
        report = self.warmup.run_warmup(factory, confirm_digest="x", continuation_digest="y")
        self.assertEqual(report.status, "blocked")
        self.assertEqual(report.reasons, ("continuation_not_applicable",))
        self.assertEqual(factory.calls, [])


class WorkerSummaryExtractTest(unittest.TestCase):
    def test_last_json_line_wins_and_no_stderr_propagated(self):
        text = 'noise C:\\secret token=abc123\n{"blocked_reason": "group_stopped", "guard": {"actual_calls": 5}}\n'
        summary = _extract_worker_summary(text)
        self.assertEqual(summary["blocked_reason"], "group_stopped")
        self.assertEqual(summary["guard"]["actual_calls"], 5)
        self.assertIsNone(_extract_worker_summary("Traceback C:\\secret token=abc123\n"))

    def test_projection_excludes_diagnosis_paths_and_pids(self):
        raw = {
            "ok": False, "complete": False, "status": "failed",
            "failure": "worker_result_missing", "counters": {}, "actions": [],
            "pid": 424242, "returncode": 3,
            "diagnosis": r"worker result missing: C:\Users\secret\token.txt",
            "monitor": {"status": "completed", "stop_reason": None, "samples": 7,
                        "pid": 424242, "diagnosis": r"C:\secret",
                        "overall": {"elapsed_seconds": 1.5, "peak_private_bytes": 99},
                        "models": {"some-model": {"loads": 1, "calls": 4}},
                        "phases": [{"name": r"C:\secret\phase"}]},
        }
        proj = _project_inner_report(raw)
        self.assertEqual(proj["outcome"], "worker_result_missing")
        self.assertTrue(proj["pid_present"])
        self.assertEqual(proj["returncode"], 3)
        self.assertEqual(proj["monitor"]["models_loads_total"], 1)
        self.assertEqual(proj["monitor"]["models_calls_total"], 4)
        self.assertEqual(proj["monitor"]["phases_count"], 1)
        serialized = json.dumps(proj)
        self.assertNotIn("secret", serialized)
        self.assertNotIn("424242", serialized)
        self.assertNotIn("diagnosis", serialized)

    def test_summary_to_parent_to_journal_roundtrip(self):
        """Worker summary JSON -> parent sanitize -> WarmupBlocked ->
        run_warmup journal/report, with a real stopped-group shape."""
        inner_raw = {
            "ok": False, "complete": False, "status": "stopped", "failure": None,
            "stop_reason": "tree_limit",
            "counters": {"wd_load": 0, "wd_inference": 0, "yolo_load": 1,
                         "yolo_inference": 4, "sam_inference": 0},
            "actions": [{"computation_key": "k1", "stage": "yolo_geometry", "status": "computed"}],
            "pid": 424242, "returncode": 9,
            "diagnosis": r"stopped C:\secret token=abc123",
            "monitor": {"status": "stopped", "stop_reason": "tree_limit", "samples": 3,
                        "pid": 424242, "diagnosis": r"C:\secret",
                        "overall": {"elapsed_seconds": 2.0, "peak_private_bytes": 123}},
        }
        guard_counters = {"reserved_calls": 10, "actual_calls": 5,
                          "reserved_crops": 0, "actual_crops": 0,
                          "loaders": [], "groups_checked": 2, "groups_executed": 2}
        # worker -> JSON serialization (as printed by _worker_one)
        worker_summary = json.loads(json.dumps({
            "blocked_reason": "group_stopped", "guard": guard_counters,
            "inner_report": _project_inner_report(inner_raw),
        }))
        external_monitor = {"status": "completed", "stop_reason": None, "samples": 11,
                            "pid": 555, "diagnosis": r"C:\secret monitor",
                            "overall": {"elapsed_seconds": 3.0, "peak_private_bytes": 456},
                            "models": {"m": {"loads": 1, "calls": 5}}}

        def factory(profiles, frames, operation, timeout_s=None):
            if operation == "estimate":
                return {"estimated_calls_total": 12,
                        "estimated_by_stage": {"wd_inference": 4, "yolo_geometry": 8},
                        "deferred_regions": 8,
                        "profiles_ready": {letter: False for letter in profiles}}
            # parent side: sanitize summary projection + external monitor
            raise WarmupBlocked(
                worker_summary["blocked_reason"], guard=worker_summary["guard"],
                inner_report=_sanitize_inner_projection(
                    worker_summary["inner_report"], external_monitor=external_monitor),
            )

        warmup = WarmupTest()
        warmup.setUp()
        self.addCleanup(warmup.tmp.cleanup)
        digest = warmup.dry_digest()
        report = warmup.run_warmup(factory, confirm_digest=digest)
        self.assertEqual(report.status, "blocked")
        self.assertEqual(report.reasons, ("group_stopped",))
        self.assertEqual(report.guard["actual_calls"], 5)
        self.assertEqual(report.inner_report["outcome"], "stopped")
        self.assertTrue(report.inner_report["counters_complete"])
        self.assertEqual(report.inner_report["external_monitor"]["samples"], 11)
        self.assertEqual(report.inner_report["external_monitor"]["models_calls_total"], 5)
        journal_text = warmup.journal.read_text(encoding="utf-8")
        self.assertIn('"group_stopped"', journal_text)
        self.assertIn('"confirmed_actual_calls": 5', journal_text)
        self.assertNotIn("secret", journal_text)
        self.assertNotIn("abc123", journal_text)
        self.assertNotIn("424242", journal_text)
        self.assertNotIn("diagnosis", journal_text)
        self.assertNotIn("secret", json.dumps(report.to_dict()))


if __name__ == "__main__":
    unittest.main()

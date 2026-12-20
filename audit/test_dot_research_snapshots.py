import json
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audit.test_dot_research_protocol import raw_bounds, raw_profile
from manager import dot_research_snapshots as snaps
from manager.dot_research_protocol import DecisionPolicy, parse_response
from manager.optimizer_contract import ContractError, snapshot_digest

RUN = "run-fixture-1"
HASH_A = "a" * 64
HASH_B = "b" * 64

SNAPSHOT = {
    "schema_version": 1,
    "name": "fixture",
    "vocabulary_sha256": HASH_B,
    "frames": [
        {"id": "group1/frame01", "image_sha256": HASH_A, "label_status": "verified", "label_sha256": HASH_B},
        {"id": "group2/frame02", "image_sha256": HASH_B, "label_status": "none"},
    ],
}
ELIGIBLE = [
    ({"id": "group1/frame01", "image_sha256": HASH_A}, "internal-ref-1"),
    ({"id": "group2/frame02", "image_sha256": HASH_B}, "internal-ref-2"),
]


class FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class FakeDB:
    def execute(self, sql, params=()):
        if sql.strip().upper().startswith("BEGIN"):
            return FakeCursor([])
        if "optimizer_queue_items" in sql:
            return FakeCursor(
                [
                    {"position": 0, "attempt": "att-1", "state": "completed"},
                    {"position": 1, "attempt": "att-2", "state": "failed"},
                ]
            )
        if "optimizer_run_methods" in sql:
            return FakeCursor([{"digest": "d" * 64}])
        return FakeCursor([])


class FakeCatalog:
    @contextmanager
    def open(self, write=False):
        yield FakeDB()


class FakeAccess:
    def __init__(self, run_id):
        self.split_id = "split-1"
        self.run_id = run_id


class FakeAPI:
    def __init__(self, deny=False):
        self.catalog = FakeCatalog()
        self.grants = {
            "grant-a": {
                "conditions": {"tag_definitions": "r1", "dataset_context": "ctx", "normalization": "v1"},
                "history": ["run-old"],
            }
        }
        self.calls = []
        self.deny = deny

    def run_access(self, db, name, run_id, surface, *, search=False):
        self.calls.append((surface, search, run_id))
        if self.deny:
            from manager import optimizer_data as data

            raise data.AccessDenied("denied")
        return (name or "grant-a", FakeAccess(run_id))

    def _plan_in_worker(self, name, access, run, snapshot, profiles):
        return [
            {
                "ready": False,
                "estimated_calls": dict(wd_full=0, wd_crop=0, yolo_geometry=0, sam_geometry=0),
                "deferred_regions": 1,
                "invalid_inputs": 0,
                "missing_resources": 0,
            }
            for _ in profiles
        ]


def fake_worker_result(db, run, attempt_id, frames, read_artifact):
    if attempt_id == "att-1":
        return {"status": "completed"}, {}, {"group1/frame01": {"merged_tags": {}}}
    raise ContractError("no verified receipt")


def fake_search_trials(db, access, *, conditions, history=(), limit=20):
    return {
        "items": [
            {
                "trial_ref": "internal-trial-1",
                "outcome": "improved",
                "comparable": True,
                "deltas": [
                    {"frame": "internal-ref-1", "tag": "bow", "added": True, "source": "bow_yolo", "effect": "better", "region": "ear", "detector": "bow_yolo"},
                    {"frame": "internal-ref-UNKNOWN", "tag": "ribbon", "added": True, "source": "full", "effect": "better", "region": "", "detector": ""},
                ],
            }
        ],
        "independent_examples": {},
    }


class SnapshotBuildTest(unittest.TestCase):
    def build(self, api=None):
        api = api or FakeAPI()
        with (
            patch.object(snaps.data, "search_snapshot", return_value=SNAPSHOT),
            patch.object(snaps.data, "_eligible_frames", return_value=ELIGIBLE),
            patch.object(snaps.data, "project_memory", return_value={"attempt_counts": {"completed": 1}}),
            patch.object(snaps.store, "run", return_value={"id": RUN, "profile_id": "p1"}),
            patch.object(snaps.store, "profile", return_value={"profile": raw_profile()}),
            patch.object(snaps.memory, "_worker_result", side_effect=fake_worker_result),
            patch.object(snaps.memory, "search_trials", side_effect=fake_search_trials),
        ):
            return snaps.build_dot_snapshot(api, "grant-a", RUN, "cycle-fixture-1"), api

    def test_build_whitelist_and_search_checks(self):
        snap, api = self.build()
        # run_access(search=True) on every surface, including history run.
        self.assertTrue(all(search for _surface, search, _run in api.calls))
        surfaces = {surface for surface, _s, _r in api.calls}
        self.assertEqual(surfaces, {"api", "memory"})
        self.assertIn((  # noqa: E501
            "memory", True, "run-old"), api.calls)
        public = json.dumps(snap.to_dict())
        for leaked in ("internal-ref", "group1/frame01", "group2/frame02", "bow_yolo", "models/yolo", "internal-trial"):
            self.assertNotIn(leaked, public)
        self.assertEqual(snap.snapshot_digest, snapshot_digest(SNAPSHOT))
        self.assertEqual(snap.method_digest, "d" * 64)
        self.assertEqual(len(snap.frames), 2)
        pos0, pos1 = snap.positions
        self.assertTrue(pos0["receipt_verified"])
        self.assertEqual(pos0["receipt"], "partial")  # 1 of 2 frames complete
        self.assertFalse(pos0["ready"])
        self.assertEqual((pos0["complete"], pos0["missing"]), (1, 1))
        self.assertEqual(pos1["receipt"], "unavailable")
        self.assertFalse(pos1["receipt_verified"])
        self.assertIsNone(pos1["complete"])

    def test_inspect_paging(self):
        snap, _api = self.build()
        frame_ref = snap.frames[0]["ref"]
        page = snap.inspect(frame_ref, 1, 10)
        self.assertEqual(page["total"], 1)
        self.assertEqual(page["items"][0]["frame"], frame_ref)
        self.assertEqual(page["items"][0]["source"], "detector")  # detector name generalized
        cov = snap.inspect(snaps.COVERAGE_REF, 1, 1)
        self.assertEqual(cov["total"], 2)
        self.assertEqual(len(cov["items"]), 1)
        with self.assertRaises(snaps.SnapshotAccessError):
            snap.inspect("internal-ref-1", 1, 10)  # internal refs are not Dot refs
        with self.assertRaises(snaps.SnapshotAccessError):
            snap.inspect(frame_ref, 0, 10)

    def test_protocol_integration(self):
        snap, _api = self.build()
        inspect_refs, control_refs, known_refs = snap.protocol_refs()
        pol = DecisionPolicy(
            cycle_ref="cycle-fixture-1",
            bounds=raw_bounds(),
            baseline_profile=raw_profile(),
            inspect_refs=inspect_refs,
            control_refs=control_refs,
            known_refs=known_refs,
        )
        frame_ref = snap.frames[0]["ref"]
        doc = {
            "schema_version": 1,
            "cycle_ref": "cycle-fixture-1",
            "turn": 1,
            "snapshot_digest": snap.snapshot_digest,
            "action": "inspect",
            "reason": "look",
            "inspect": {"ref": frame_ref, "kind": "frame", "page": 1, "limit": 10},
        }
        out = parse_response(json.dumps(doc), policy=pol, expected_turn=1, expected_snapshot_digest=snap.snapshot_digest)
        self.assertEqual(out.action, "inspect")

    def test_frame_without_deltas_inspects_empty(self):
        snap, _api = self.build()
        frame2_ref = snap.frames[1]["ref"]
        page = snap.inspect(frame2_ref, 1, 10)
        self.assertEqual(page["total"], 0)
        self.assertEqual(page["items"], [])

    def test_source_and_tag_paging(self):
        snap, _api = self.build()
        inspect_refs, _c, _k = snap.protocol_refs()
        source_refs = [r for r, k in inspect_refs.items() if k == "source"]
        tag_refs = [r for r, k in inspect_refs.items() if k == "tag"]
        self.assertEqual(len(source_refs), 1)  # bow_yolo generalized to detector
        self.assertEqual(len(tag_refs), 1)
        self.assertEqual(snap.inspect(source_refs[0], 1, 10)["total"], 1)
        self.assertEqual(snap.inspect(tag_refs[0], 1, 10)["total"], 1)
        self.assertEqual(snap.inspect(tag_refs[0], 2, 10)["items"], [])

    def test_planned_projection_separate_from_receipt(self):
        api = FakeAPI()
        with (
            patch.object(snaps.data, "search_snapshot", return_value=SNAPSHOT),
            patch.object(snaps.data, "_eligible_frames", return_value=ELIGIBLE),
            patch.object(snaps.data, "project_memory", return_value={"attempt_counts": {}}),
            patch.object(snaps.store, "run", return_value={"id": RUN, "profile_id": "p1"}),
            patch.object(snaps.store, "profile", return_value={"profile": raw_profile()}),
            patch.object(snaps.memory, "_worker_result", side_effect=fake_worker_result),
            patch.object(snaps.memory, "search_trials", return_value={"items": []}),
        ):
            snap = snaps.build_dot_snapshot(
                api, "grant-a", RUN, "cycle-fixture-1", plan_profiles=[raw_profile()]
            )
        self.assertEqual(len(snap.planned), 1)
        entry = snap.planned[0]
        self.assertFalse(entry["ready"])
        self.assertEqual(entry["estimated_calls"], 0)
        self.assertEqual(entry["deferred_regions"], 1)
        # planned is not receipt coverage: receipt of att-2 stays unavailable
        self.assertEqual(snap.positions[1]["receipt"], "unavailable")
        planned_page = snap.inspect(entry["ref"], 1, 10)
        self.assertEqual(planned_page["total"], 1)

    def test_failed_attempt_receipt_never_ready(self):
        def partial(db, run, attempt_id, frames, read_artifact):
            if attempt_id == "att-2":
                return {"status": "failed"}, {}, {"group1/frame01": {}}
            raise ContractError("no receipt")

        api = FakeAPI()
        with (
            patch.object(snaps.data, "search_snapshot", return_value=SNAPSHOT),
            patch.object(snaps.data, "_eligible_frames", return_value=ELIGIBLE),
            patch.object(snaps.data, "project_memory", return_value={"attempt_counts": {}}),
            patch.object(snaps.store, "run", return_value={"id": RUN, "profile_id": "p1"}),
            patch.object(snaps.store, "profile", return_value={"profile": raw_profile()}),
            patch.object(snaps.memory, "_worker_result", side_effect=partial),
            patch.object(snaps.memory, "search_trials", return_value={"items": []}),
        ):
            snap = snaps.build_dot_snapshot(api, "grant-a", RUN, "cycle-fixture-1")
        failed = snap.positions[1]
        self.assertEqual(failed["receipt"], "partial")
        self.assertTrue(failed["receipt_verified"])
        self.assertFalse(failed["ready"])

    def test_two_runs_one_cycle_unique_refs(self):
        api = FakeAPI()
        with (
            patch.object(snaps.data, "search_snapshot", return_value=SNAPSHOT),
            patch.object(snaps.data, "_eligible_frames", return_value=ELIGIBLE),
            patch.object(snaps.data, "project_memory", return_value={"attempt_counts": {"completed": 1}}),
            patch.object(snaps.store, "run", return_value={"id": RUN, "profile_id": "p1"}),
            patch.object(snaps.store, "profile", return_value={"profile": raw_profile()}),
            patch.object(snaps.memory, "_worker_result", side_effect=fake_worker_result),
            patch.object(snaps.memory, "search_trials", side_effect=fake_search_trials),
        ):
            cycle = snaps.build_cycle_snapshot(
                api, [("grant-a", "run-1"), ("grant-a", "run-2")], "cycle-fixture-1"
            )
        refs = [p["ref"] for p in cycle.positions]
        self.assertEqual(len(refs), 4)
        self.assertEqual(len(set(refs)), 4)  # position 0 differs per run
        self.assertEqual(len({p["run_ref"] for p in cycle.positions}), 2)
        self.assertEqual(len(cycle.frames), 2)  # deduped by pixel identity

    def test_denied_access_fails_closed(self):
        with self.assertRaises(snaps.SnapshotAccessError):
            self.build(FakeAPI(deny=True))


if __name__ == "__main__":
    unittest.main()

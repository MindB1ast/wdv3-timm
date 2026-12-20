import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from Scripts import tag_review
from audit.test_optimizer_data import png
from audit.test_optimizer_store import plan, versions
from manager import journal, optimizer_data as data
from manager.catalog import Catalog
from manager.optimizer_contract import ContractError, canonical
from manager.optimizer_memory import OptimizerMemory
from manager.optimizer_queue import OptimizerQueue
from manager.optimizer_store import OptimizerStore

VOCABULARY = b"name,category\nbow,0\nribbon,0\nhair,0\n"
CONDITIONS = {"tag_definitions": "revision-1", "dataset_context": "portraits", "normalization": "v1"}


class MemoryFixture:
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        self.catalog = Catalog(root / "manager")
        self.memory = OptimizerMemory(self.catalog)
        self.store = OptimizerStore(self.catalog)
        self.dataset = root / "images"
        self.dataset.mkdir()
        pilot = [png(index) for index in range(4)]
        self.enterContext(patch.object(data, "REVEALED_PILOT_IMAGE_SHA256",
                                       frozenset(sha256(raw).hexdigest() for raw in pilot)))
        optimizer_data = data.OptimizerData(self.catalog)
        optimizer_data.register_pilot_pixels(pilot)
        self.frames = []
        for index in range(4):
            name = f"frame{index}.png"
            raw = png(index + 20)
            (self.dataset / name).write_bytes(raw)
            self.frames.append({"id": name, "image_sha256": sha256(raw).hexdigest(), "label_status": "none"})
        self.split = optimizer_data.seal_split(
            {"schema_version": 1, "frames": self.frames,
             "vocabulary_sha256": sha256(VOCABULARY).hexdigest()},
            load_image=lambda name: (self.dataset / name).read_bytes(),
        )
        self.access = data.AccessContext("memory", self.split)
        self.review = data.AccessContext("review", self.split)
        with self.catalog.open(True) as db:
            row = db.execute(
                """SELECT frame_id,image_sha256,ref FROM optimizer_split_frames
                WHERE split=? AND part='search' ORDER BY frame_id LIMIT 1""", (self.split,)
            ).fetchone()
            self.name, checksum, self.ref = row
            db.execute("INSERT INTO roots(id,path,ro) VALUES(1,?,1)", (str(self.dataset),))
            db.execute("INSERT INTO images(id,root,path,digest) VALUES(1,1,?,?)", (self.name, checksum))
            state = json.dumps({"regions": {"ear": {"parent_key": "person-a", "bbox": [0, 0, 2, 2]},
                                            "ear2": {"parent_key": "person-b", "bbox": [2, 0, 4, 2]}}})
            db.execute("INSERT INTO versions(id,image,state) VALUES(1,1,?),(2,1,?)", (state, state))
            db.execute("INSERT INTO snapshots(hash,body) VALUES('method','{}')")
            db.execute("INSERT INTO runs(id,snapshot) VALUES('journal-run','method')")
            db.execute(
                "INSERT INTO facts(id,version,scope,stage,details) VALUES(1,1,'ear','tag','{}')"
            )
            db.execute("INSERT INTO bindings(version,scope,stage,fact) VALUES(1,'ear','tag',1)")
        self.case = dict(image=1, version=1, tag="pointy ears", region="ear")


class FeedbackTest(MemoryFixture, unittest.TestCase):
    def test_journal_model_conflict_and_user_corrections_with_owner(self):
        with self.catalog.open(True) as db:
            journal.record(db, journal.Attempt(
                event="investigation", task="ear", kind="search", question="Which ear?",
                image=1, version=1, region="ear", run="journal-run", agent="assistant",
                agent_version="1", actions=["inspect"], outcome="no_answer", reason="unclear",
            ))
            journal.judge(db, "investigation", journal.Feedback(
                event="confirmed", verdict="confirmed", reason="checked source",
            ), "user", "tester")
        self.memory.link_journal(self.access, self.ref, attempt="investigation", **self.case)
        for name, decision in (("model-A", "yes"), ("model-B", "no")):
            self.memory.import_model(
                self.access, self.ref, event=name, model=name, model_version="v1",
                decision=decision, journal_attempt="investigation", **self.case,
            )
        view = self.memory.feedback_history(self.review, self.ref, **self.case)
        self.assertEqual((view["owner"], view["decision"], view["model_conflict"]),
                         ("person-a", "unknown", True))
        self.assertEqual(view["events"][0]["journal_verdict"], "confirmed")
        with self.catalog.open(True) as db:
            journal.judge(db, "investigation", journal.Feedback(
                event="revised", verdict="pending", reason="reopened",
            ), "user", "tester")
        self.assertEqual(self.memory.feedback_history(
            self.review, self.ref, **self.case
        )["events"][0]["journal_verdict"], "pending")
        cases = self.memory.feedback_cases(self.review, self.ref, image=1, version=1)
        self.assertEqual([(case["region"], case["tag"], case["model_conflict"]) for case in cases],
                         [("ear", "pointy_ears", True)])
        first = self.memory.record_user(
            self.review, self.ref, event="first", decision="yes", author="tester", **self.case,
        )
        self.memory.record_user(
            self.review, self.ref, event="second", decision="unknown", author="tester",
            previous=first, **self.case,
        )
        with self.assertRaises(ContractError):
            self.memory.record_user(
                self.review, self.ref, event="stale", decision="no", author="tester",
                previous=first, **self.case,
            )
        view = self.memory.feedback_history(self.review, self.ref, **self.case)
        self.assertEqual(view["decision"], "unknown")
        self.assertEqual([row["decision"] for row in view["events"][-2:]], ["yes", "unknown"])
        for values in ({"region": "ear2"}, {"version": 2}):
            self.assertEqual(self.memory.feedback_history(
                self.review, self.ref, **(self.case | values)
            )["events"], [])

    def test_import_actual_review_replay_and_unknown(self):
        reference = tag_review.dataset(self.dataset)
        report = tag_review.compare(reference, {self.name: {"tags": ["bow"]}},
                                    {self.name: {"tags": []}})
        export = {
            "schema": 1, "base": report["base"], "comparison": report["comparison"],
            "events": [
                {"id": event, "key": reference["frames"][self.name]["key"],
                 "tag": "bow", "time": "now", "decision": decision, "previous": previous}
                for event, previous, decision in (("one", None, "positive"), ("two", "one", "later"))
            ],
        }
        inputs = dict(image=1, version=1, report=report, feedback=export, author="tester")
        first = self.memory.import_tag_delta(self.review, self.ref, **inputs)
        self.assertEqual(self.memory.import_tag_delta(self.review, self.ref, **inputs), first)
        result = self.memory.feedback_history(self.review, self.ref, image=1, version=1, tag="bow")
        self.assertEqual(result["decision"], "unknown")
        self.assertEqual([item["body"]["observed"]["delta"] for item in result["events"]], ["added"] * 2)
        with self.catalog.open() as db:
            (hidden_ref,) = db.execute("SELECT ref FROM optimizer_split_frames WHERE part='closed' LIMIT 1").fetchone()
        with self.assertRaises(data.AccessDenied):
            self.memory.import_tag_delta(self.review, hidden_ref, **inputs)
        with self.assertRaises(data.AccessDenied):
            self.memory.import_tag_delta(self.access, self.ref, **inputs)


class TrialTest(MemoryFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        # Initialize the production queue schema without launching a worker.
        OptimizerQueue(self.store, object())
        self.access = self.run_for(self.split, versions())
        self.review = data.AccessContext("review", self.split, self.access.run_id)
        self.baseline = self.attempt(0.35, ["ribbon", "hair"])
        self.candidate = self.attempt(0.42, ["bow"])
        for tag in ("ribbon", "hair", "bow"):
            self.memory.record_user(self.review, self.ref, image=1, version=1, tag=tag,
                                    event=tag, author="user", decision="yes")
        self.memory.record_user(self.review, self.ref, image=1, version=1, tag="bow", region="ear",
                                event="ear-bow", author="user", decision="yes")

    def run_for(self, split, versions_value):
        with self.catalog.open() as db:
            snapshot = data.search_snapshot(db, split)
        candidate_plan = plan()
        candidate_plan["snapshot"] = snapshot
        candidate_plan["profile"]["tagger"]["labels_sha256"] = sha256(VOCABULARY).hexdigest()
        candidate_plan["hypothesis"]["targets"] = {"tags": ["bow"], "detectors": ["ribbon_sam"]}
        run = self.store.create_run(candidate_plan, split_id=split, versions=versions_value)
        return data.AccessContext("memory", split, run["id"])

    def attempt(self, threshold, tags, *, state="completed", hidden_frame=None):
        changes = [{"op": "set_full_threshold", "category": "general", "value": threshold}]
        attempt = self.store.reserve_attempt(self.access.run_id, changes)["attempt"]
        token = attempt["id"]
        with self.catalog.open(True) as db:
            db.execute(
                "INSERT OR IGNORE INTO optimizer_series(run,request_digest,worker_digest) VALUES(?,?,?)",
                (self.access.run_id, "fixture", "fixture"),
            )
            db.execute(
                "INSERT INTO optimizer_queue_items(run,position,changes) VALUES(?,?,?)",
                (self.access.run_id, attempt["ordinal"], canonical(changes)),
            )
            db.execute(
                """INSERT INTO optimizer_dispatches(attempt,run,position,request_digest,seconds_limit)
                VALUES(?,?,?,?,?)""", (token, self.access.run_id, attempt["ordinal"], token, 3)
            )
            expected = data.search_snapshot(db, self.split)["frames"]
            frozen = db.execute("SELECT profile_digest FROM optimizer_repeats WHERE attempt=?", (token,)).fetchone()[0]
        payload = {"general": {tag: 0.9 for tag in tags},
                   "provenance": {tag: {"source": "ribbon_sam:0"} for tag in tags}}
        frames = {row["id"]: {"complete": True, "merged_tags": payload,
                              "regions": {"ribbon_sam": [payload | {"bbox": [0, 0, 2, 2]}]}}
                  for row in expected} if state == "completed" else {}
        if hidden_frame is not None:
            frames[hidden_frame] = {"complete": True, "merged_tags": payload}
        receipt = {"schema_version": 1, "attempt": token, "request_digest": token,
                   "complete": state == "completed", "seconds": 2.0, "cost": 0.0,
                   "report": {"run_id": token, "plan": {"profile_digest": frozen}, "frames": frames},
                   "detail": "file:///private/holdout"}
        path = self.catalog.data / "optimizer-queue" / token / "receipt.json"
        raw = canonical(receipt).encode()
        path.parent.mkdir(parents=True)
        path.write_bytes(raw)
        self.store.link_artifact(token, "optimizer_receipt", str(path), sha256(raw).hexdigest(), len(raw))
        self.store.update_attempt(token, state=state, result={"seconds": 2, "cost": 0, "detail": str(path)})
        return token

    def record(self, candidate=None):
        return self.memory.record_trial(
            self.access, self.baseline, candidate or self.candidate,
            frame_versions={self.ref: (1, 1)}, vocabulary_bytes=VOCABULARY,
            conditions=CONDITIONS,
        )

    def test_local_gain_in_regression_costs_and_independent_examples(self):
        trial = self.record()
        self.assertEqual(self.record(), trial)
        second = self.attempt(0.43, ["bow"])
        self.record(second)
        report = self.memory.search(self.access, conditions=CONDITIONS, tag="bow", source="sam",
                                    detector="ribbon_sam", limit=1)
        self.assertEqual(len(report["items"]), 1)
        item = report["items"][0]
        self.assertEqual(item["outcome"], "regressed")
        self.assertEqual(item["costs"], {"baseline": {"seconds": 2, "cost": 0},
                                        "candidate": {"seconds": 2, "cost": 0}})
        self.assertEqual(report["independent_examples"]["better"], 1)
        self.assertEqual({row["tag"] for row in item["deltas"] if row["effect"] == "worse"},
                         {"ribbon", "hair"})
        self.assertIn("region", {row["scope"] for row in item["deltas"] if row["effect"] == "better"})
        for secret in ("person-a", "private/holdout", self.name, self.baseline, self.candidate):
            self.assertNotIn(secret, canonical(report))
        self.assertEqual(self.memory.trial_details(self.review, trial)["candidate"], self.candidate)
        with self.assertRaises(data.AccessDenied):
            self.memory.trial_details(self.access, trial)
        stopped = self.attempt(0.44, [], state="failed")
        self.record(stopped)
        failed = self.memory.search(self.access, conditions=CONDITIONS, tag="bow", source="sam", outcome="failed")
        self.assertEqual(failed["items"][0]["coverage"]["candidate"], 0)
        self.assertEqual(failed["items"][0]["deltas"], [])

    def test_versions_conditions_feedback_and_revoked_history(self):
        trial = self.record()
        changed_models = versions() | {"models": "new-weights"}
        next_run = self.run_for(self.split, changed_models)
        self.assertEqual(self.memory.search(next_run, conditions=CONDITIONS)["items"], [])
        view = self.memory.search(
            next_run, history=[self.access], conditions=CONDITIONS | {"tag_definitions": "revision-2"}
        )
        self.assertEqual(set(view["items"][0]["changed"]), {"models", "tag_definitions"})
        self.assertEqual(view["independent_examples"]["better"], 0)
        case = dict(image=1, version=1, tag="bow")
        head = self.memory.feedback_history(self.review, self.ref, **case)["head"]
        self.memory.record_user(self.review, self.ref, **case, event="corrected", author="user",
                                decision="no", previous=head)
        self.assertIn("feedback", self.memory.search(self.access, conditions=CONDITIONS)["items"][0]["changed"])
        refreshed = self.record()
        self.assertNotEqual(refreshed, trial)
        self.assertEqual(len(self.memory.search(self.access, conditions=CONDITIONS)["items"]), 1)

        fresh = {f"fresh{color}.png": png(color) for color in (35, 36)}
        split = data.OptimizerData(self.catalog).seal_split(
            {"schema_version": 1, "frames": [{"id": name, "image_sha256": sha256(raw).hexdigest(),
                                              "label_status": "none"} for name, raw in fresh.items()]},
            load_image=fresh.__getitem__,
        )
        current = self.run_for(split, changed_models)
        with self.catalog.open() as db:
            marker = data.resolve_frame(db, self.access, self.ref)["pixel_sha256"]
        data.OptimizerData(self.catalog).reveal_identities(
            [("pixel", marker)], source="test", reason="now disclosed",
        )
        self.assertEqual(self.memory.search(current, history=[self.access], conditions=CONDITIONS),
                         {"items": [], "independent_examples": {"better": 0, "worse": 0, "unknown": 0}})
        with self.assertRaises(data.AccessDenied):
            self.memory.trial_details(self.review, trial)

    def test_unmatched_closed_frame_and_corrupt_receipt_are_rejected(self):
        with self.catalog.open() as db:
            hidden = db.execute("SELECT frame_id FROM optimizer_split_frames WHERE part='closed'").fetchone()[0]
        hidden_case = self.attempt(0.45, ["bow"], hidden_frame=hidden)
        with self.assertRaises(data.AccessDenied):
            self.record(hidden_case)
        receipt = self.catalog.data / "optimizer-queue" / self.candidate / "receipt.json"
        receipt.write_bytes(receipt.read_bytes() + b" ")
        with self.assertRaises(ContractError):
            self.record()

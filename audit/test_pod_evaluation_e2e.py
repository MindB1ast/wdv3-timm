"""Synthetic metadata only: real Manager pin/preflight and temporary Journal.

The test owns both catalogs and reads the sealed snapshot inside the fixture's
transaction. This is not a production claim, transfer, inference or evaluation.
"""
import hashlib
import json
import secrets
import tempfile
import time
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

from audit import test_pod_evaluation
from audit.pod_evaluation_fixture import SCHEMA, build_fixture
from manager import optimizer_data as data
from manager.optimizer_contract import digest, profile_digest, snapshot_digest
from wdv3_server import contract, journal


class EvaluationE2ETest(unittest.TestCase):
    def setUp(self):
        self.case = test_pod_evaluation.EvaluationPreflightTest()
        self.addCleanup(self.case.doCleanups)
        self.case.setUp()
        self.case.pin()

    def _closed_entries(self, final):
        case = self.case
        body, = case.db.execute("SELECT body FROM optimizer_snapshots WHERE digest=?",
                                (final["closed_snapshot"],)).fetchone()
        snapshot = json.loads(body)
        self.assertEqual(snapshot_digest(snapshot), final["closed_snapshot"])
        self.assertEqual(snapshot["vocabulary_sha256"], case.campaign.inventory.vocabulary_sha256)
        frames = snapshot["frames"]
        closed = [f for f, _ in data._frames(case.db, case.split, "closed")]
        search = [f for f, _ in data._frames(case.db, case.split, "search")]
        self.assertTrue(frames and search)
        self.assertEqual(frames, data._unique_pixels(closed))
        for field in ("id", "image_sha256", "pixel_sha256"):
            identities = {f[field] for f in frames}
            self.assertEqual(len(identities), len(frames))
            self.assertTrue(identities.isdisjoint(f[field] for f in search))

        originals = {f"{c.post_id}.{c.original.ext}": c.original
                     for c in case.campaign.inventory.candidates}
        # Never reuse the prepare refs (which encode synthetic post IDs).
        entries = tuple(replace(originals[f["id"]], ref=secrets.token_hex(16)) for f in frames)
        self.assertEqual([e.image_sha256 for e in entries], [f["image_sha256"] for f in frames])
        self.assertTrue({e.ref for e in entries}.isdisjoint(o.ref for o in originals.values()))
        return entries

    def _simulate(self, permission, dispatch):
        case = self.case
        pins = case.check(permission=permission)
        self.assertEqual(pins.status, "research_only")
        self.assertIs(pins.eligible, False)
        self.assertEqual(pins.permission_sha256, digest(asdict(permission)))
        self.assertEqual(pins.environment_sha256, case.environment.commitment)
        body, checksum = case.db.execute(
            "SELECT body,digest FROM optimizer_evaluation_finals WHERE split=? AND run=?",
            (case.split, case.run)).fetchone()
        final = json.loads(body)
        self.assertEqual(digest(final), checksum)
        self.assertEqual(checksum, pins.final_sha256)
        self.assertEqual(final["manifest"], pins.manifest_sha256)
        self.assertEqual(final["closed_snapshot"], permission.closed_snapshot_sha256)
        self.assertEqual((final["run"], final["attempt"]), (case.run, case.attempt))

        entries = self._closed_entries(final)
        fixture = build_fixture(
            entries, profiles=final["profiles"], versions=final["versions"],
            vocabulary_sha256=case.campaign.inventory.vocabulary_sha256, pins=asdict(pins),
            session_id=secrets.token_hex(16), generation=1, synthetic=True)
        plan = fixture.plan
        self.assertEqual((plan.role, plan.partition), ("evaluate", "closed"))
        self.assertEqual(plan.inputs, tuple(e.commitment for e in entries))
        self.assertEqual(plan.split_sha256, pins.manifest_sha256)
        self.assertEqual(plan.versions_sha256, digest(final["versions"]))
        profiles = [(name, profile_digest(final["profiles"][name]))
                    for name in ("full", "regional_base", "candidate")]
        self.assertEqual(plan.profiles_sha256, contract.digest(
            dict(schema=SCHEMA, pins=asdict(pins), profiles=profiles)))

        job, encoded = dispatch(fixture)
        envelope = json.loads(encoded)
        result = contract.accept_result(plan, job, envelope, fixture.accept)
        self.assertIs(result["simulated"], True)
        self.assertEqual(result["versions_sha256"], plan.versions_sha256)
        self.assertEqual(result["vocabulary_sha256"], case.campaign.inventory.vocabulary_sha256)
        ordered = b"".join(bytes.fromhex(e.commitment) for e in entries)
        for row, (name, profile) in zip(result["profiles"], profiles, strict=True):
            self.assertEqual((row["name"], row["profile_sha256"], row["count"]),
                             (name, profile, len(entries)))
            prefix = contract.digest([SCHEMA, plan.sha256, name, profile])
            self.assertEqual(row["sequence_sha256"],
                             hashlib.sha256(bytes.fromhex(prefix) + ordered).hexdigest())

        # Keep the valid job and plan envelope, substitute only the candidate stream.
        rows = envelope["result"]["profiles"]
        rows[2]["sequence_sha256"] = rows[0]["sequence_sha256"]
        with self.assertRaises(ValueError):
            contract.accept_result(plan, job, envelope, fixture.accept)

    def _roundtrip(self, fixture):
        plan = fixture.plan
        # Count worker dispatches only; acceptance recomputes commitments locally.
        execute = Mock(wraps=fixture.executor)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "evaluation.sqlite"
            identity = journal.initialize(path, (plan,), fixture.grants)
            queue = journal.Journal(path, identity, (plan,), fixture.grants, execute, fixture.accept)
            key = secrets.token_hex(16)
            request = plan.request(identity)
            with queue.serve():
                job = queue.submit(key, request)["job_id"]
                deadline = time.monotonic() + 10
                status = queue.read(job)
                while status["state"] in ("queued", "running") and time.monotonic() < deadline:
                    time.sleep(0.01)
                    status = queue.read(job)
                self.assertEqual(status, dict(job_id=job, state="completed",
                                              completed=len(plan.inputs), total=len(plan.inputs)))
                encoded = queue.read(job, result=True)
                self.assertEqual(queue.submit(key, request), status)
                self.assertEqual(queue.read(job, result=True), encoded)
            execute.assert_called_once()
            return job, encoded

    def test_permission_before_journal_and_simulated_closed_replay(self):
        dispatch = Mock(wraps=self._roundtrip)
        before = self.case.db.total_changes
        with self.assertRaises(data.AccessDenied):
            self._simulate(None, dispatch)
        dispatch.assert_not_called()
        self._simulate(self.case.permission, dispatch)
        dispatch.assert_called_once()
        self.assertEqual(self.case.db.total_changes, before)
        for table in ("optimizer_evaluation_reports", "optimizer_split_reveals"):
            self.assertEqual(self.case.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)

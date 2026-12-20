"""Synthetic operator preflight, using the real prepare ledger and Manager pin."""
import json
import unittest
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path

from audit import test_pod_seal
from audit.test_optimizer_store import plan, versions
from manager import optimizer_data as data, optimizer_evaluation, optimizer_store as store
from manager import pod_evaluation as evaluation, pod_preparation as prep
from manager.catalog import Catalog
from manager.optimizer_contract import canonical, digest
from wdv3_server.receipts import Environment


class EvaluationPreflightTest(unittest.TestCase):
    def setUp(self):
        # Temporary catalogs, synthetic PNGs and real prepare receipts. The
        # fixture installs client-side decoder traps after preparing the inputs.
        fixture = test_pod_seal.SealTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setup_campaign(160)
        self.db, self.campaign, self.keys = fixture.args
        self.isolation = fixture.isolation
        for i in range(len(fixture.envelopes)):
            fixture.import_one(i)
        self.split = prep.seal_split(*fixture.args, self.isolation,
                                     expected_plan_sha256=digest(prep.plan_split(*fixture.args)))
        request = plan()
        request["snapshot"] = data.search_snapshot(self.db, self.split)
        request["profile"]["tagger"]["labels_sha256"] = self.campaign.inventory.vocabulary_sha256
        self.request = request
        self.run = store.create_run(self.db, request, split_id=self.split, versions=versions())["id"]
        self.access = data.AccessContext("evaluation", self.split, self.run)
        self.changes = [dict(op="set_full_threshold", category="general", value=0.42)]
        self.attempt = store.reserve_attempt(self.db, self.run, self.changes)["attempt"]["id"]
        self.environment = Environment("operator", "pod3 ssh-ed25519 ZGVm", 8189,
                                       "c" * 32, digest("volume C"))
        record = data._split(self.db, self.split)
        self.permission = evaluation.ClosedTransferPermission(
            self.split, self.run, record["manifest_digest"], record["closed_snapshot"],
            digest("not pinned"), self.environment.commitment, True)

    def pin(self):
        store.update_attempt(self.db, self.attempt, state="completed")
        self.pin_completed()

    def pin_completed(self):
        optimizer_evaluation._pin(self.db, self.access, self.attempt)
        final, = self.db.execute("SELECT digest FROM optimizer_evaluation_finals WHERE split=?",
                                 (self.split,)).fetchone()
        self.permission = replace(self.permission, final_sha256=final)

    def check(self, *, db=None, **changes):
        if db is None:
            db = self.db
            self.assertTrue(db.in_transaction)
        options = dict(access=self.access, campaign=self.campaign, keys=self.keys,
                       isolation=self.isolation, environment=self.environment,
                       permission=self.permission)
        before = db.total_changes
        transaction = db.in_transaction
        db.execute("PRAGMA query_only=ON")
        try:
            return evaluation.preflight(db, **(options | changes))
        finally:
            db.execute("PRAGMA query_only=OFF")
            self.assertEqual(db.in_transaction, transaction)
            self.assertEqual(db.total_changes, before)
            self.assertIsNone(db.execute("SELECT 1 FROM optimizer_evaluation_reports").fetchone())
            self.assertIsNone(db.execute("SELECT 1 FROM optimizer_split_reveals").fetchone())

    def refused(self, **changes):
        with self.assertRaisesRegex(data.AccessDenied, "^Pod evaluation preflight unavailable$"):
            self.check(**changes)

    def test_real_pin_read_only_repeat_and_existing_locks(self):
        self.refused()
        with self.assertRaises(data.AccessDenied):
            optimizer_evaluation._pin(self.db, self.access, self.attempt)
        self.pin()
        pins = self.check()
        self.assertEqual(pins, self.check())
        self.assertEqual((pins.status, pins.eligible), ("research_only", False))
        self.assertEqual(asdict(pins), dict(
            manifest_sha256=self.permission.manifest_sha256,
            final_sha256=self.permission.final_sha256,
            environment_sha256=self.environment.commitment,
            permission_sha256=digest(asdict(self.permission))))
        with self.assertRaises(FrozenInstanceError):
            pins.final_sha256 = "other"
        with self.assertRaises(data.AccessDenied):
            data.assert_search_open(self.db, self.split)
        with self.assertRaises(data.AccessDenied):
            data._claim_closed_snapshot(self.db, self.access, load_image=self.fail)
        self.assertEqual(self.check(), pins)

    def test_operator_and_explicit_permission(self):
        self.pin()
        for surface in (*data.SEARCH_SURFACES, "analysis", "review"):
            self.refused(access=replace(self.access, surface=surface))
        self.refused(access=replace(self.access, run_id="foreign"))
        self.refused(access=replace(self.access, split_id="0" * 32))
        for value in (None, asdict(self.permission), False, self.check()):
            self.refused(permission=value)
        for name in asdict(self.permission):
            with self.subTest(field=name):
                value = 1 if name == "allow_closed_transfer" else digest("other")
                self.refused(permission=replace(self.permission, **{name: value}))
        self.refused(permission=replace(self.permission, allow_closed_transfer=False))
        self.check()

    def test_final_body_and_digest_checked_against_completed_attempt(self):
        self.pin()
        pins = self.check()
        body, original = self.db.execute(
            "SELECT body,digest FROM optimizer_evaluation_finals WHERE split=?", (self.split,)
        ).fetchone()
        altered = json.loads(body)
        altered["profiles"]["candidate"]["full"]["gen_threshold"] = 0.61
        for case, raw, checksum in (
            ("body", canonical(altered), original),
            ("digest", body, digest("wrong final")),
            ("rehashed candidate", canonical(altered), digest(altered)),
        ):
            with self.subTest(case=case):
                self.db.execute("SAVEPOINT damage")
                try:
                    self.db.execute("DROP TRIGGER optimizer_evaluation_finals_no_update")
                    updated = self.db.execute(
                        "UPDATE optimizer_evaluation_finals SET body=?,digest=? WHERE split=?",
                        (raw, checksum, self.split))
                    self.assertEqual(updated.rowcount, 1)
                    # Match the damaged digest so permission equality alone cannot reject it.
                    self.refused(permission=replace(self.permission, final_sha256=checksum))
                finally:
                    self.db.execute("ROLLBACK TO damage")
                    self.db.execute("RELEASE damage")
        self.assertEqual(self.check(), pins)

    def test_existing_report_without_reveal(self):
        self.pin()
        self.check()
        report = canonical(dict(status="research_only", eligible=False, final=self.permission.final_sha256))
        self.db.execute("INSERT INTO optimizer_evaluation_reports(split,body) VALUES(?,?)",
                        (self.split, report))
        before = self.db.total_changes
        with self.assertRaises(data.AccessDenied):
            evaluation.preflight(self.db, self.access, self.campaign, self.keys,
                                 isolation=self.isolation, environment=self.environment,
                                 permission=self.permission)
        self.assertEqual(self.db.total_changes, before)
        self.assertIsNone(self.db.execute("SELECT 1 FROM optimizer_split_reveals").fetchone())
        self.assertEqual(self.db.execute("SELECT body FROM optimizer_evaluation_reports WHERE split=?",
                                         (self.split,)).fetchone()[0], report)

    def test_reused_attempt_requires_the_original_cross_run_link(self):
        store.update_attempt(self.db, self.attempt, state="completed")
        other = store.reserve_attempt(self.db, self.run, [dict(self.changes[0], value=0.53)])
        other_id = other["attempt"]["id"]
        self.assertNotEqual(other_id, self.attempt)
        store.update_attempt(self.db, other_id, state="completed")
        second = store.create_run(self.db, self.request, split_id=self.split, versions=versions())["id"]
        reused = store.reserve_attempt(self.db, second, self.changes)
        self.assertTrue(reused["reused"])
        self.assertEqual(reused["attempt"]["id"], self.attempt)
        self.assertEqual(self.db.execute(
            "SELECT reused FROM optimizer_run_attempts WHERE run=? AND attempt=?",
            (second, self.attempt)).fetchone()[0], 1)
        self.access = replace(self.access, run_id=second)
        self.permission = replace(self.permission, run_id=second)
        self.pin_completed()
        pins = self.check()
        for case, sql, args in (
            ("false ownership", "UPDATE optimizer_run_attempts SET reused=0 WHERE run=? AND attempt=?",
             (second, self.attempt)),
            ("different completed attempt", "UPDATE optimizer_run_attempts SET attempt=? WHERE run=? AND attempt=?",
             (other_id, second, self.attempt)),
        ):
            with self.subTest(case=case):
                self.db.execute("SAVEPOINT link")
                try:
                    self.assertEqual(self.db.execute(sql, args).rowcount, 1)
                    self.refused()
                finally:
                    self.db.execute("ROLLBACK TO link")
                    self.db.execute("RELEASE link")
        self.assertEqual(self.check(), pins)

    def test_catalog_reader_requires_explicit_begin(self):
        self.pin()
        pins = self.check()
        # Reopen only the temporary catalog created by SealTest.
        path = Path(self.db.execute("PRAGMA database_list").fetchone()["file"])
        self.db.commit()
        with Catalog(path.parent).open() as reader:
            self.assertFalse(reader.in_transaction)
            self.refused(db=reader)
            reader.execute("BEGIN")
            self.assertEqual(self.check(db=reader), pins)
            self.assertTrue(reader.in_transaction)
            reader.rollback()
            self.refused(db=reader)

    def test_destination_independence_even_with_matching_permission(self):
        self.pin()
        for other in (self.isolation.search, *self.isolation.prepare):
            for change in (dict(boot_id=other.boot_id), dict(volume_id=other.volume_id),
                           dict(host_pin=other.host_pin, ssh_user="different"),
                           dict(host_pin="alias " + other.host_pin.split(" ", 1)[1])):
                env = replace(self.environment, **change)
                self.refused(environment=env, permission=replace(
                    self.permission, environment_sha256=env.commitment))
        self.refused(isolation=replace(self.isolation, isolated=False))
        self.refused(keys=self.keys[::-1])
        self.check()

    def test_catalog_drift_is_rejected_without_consuming_claim(self):
        self.pin()
        for trigger, sql in (
            (None, "UPDATE optimizer_attempts SET status='running'"),
            (None, "UPDATE optimizer_repeats SET state='failed'"),
            (None, "UPDATE optimizer_repeats SET versions='{}'"),
            (None, "UPDATE optimizer_repeats SET profile_digest=lower(hex(zeroblob(32)))"),
            (None, "DELETE FROM optimizer_run_attempts"),
            ("optimizer_snapshots_no_update",
             "UPDATE optimizer_snapshots SET body='{}' WHERE digest IN (SELECT closed_snapshot FROM optimizer_splits)"),
            ("optimizer_split_frames_no_update",
             "UPDATE optimizer_split_frames SET group_key='wrong' WHERE part='closed'"),
            ("optimizer_split_frames_no_update",
             "UPDATE optimizer_split_frames SET label_sha256=NULL WHERE part='closed'"),
            ("optimizer_split_frames_no_delete",
             "DELETE FROM optimizer_split_frames WHERE part='closed'"),
            ("pod_preparation_batches_UPDATE", "UPDATE pod_preparation_batches SET receipt='{}'"),
            ("pod_preparation_seal_UPDATE", "UPDATE pod_preparation_seal SET body='{}'"),
        ):
            with self.subTest(sql=sql):
                self.db.execute("SAVEPOINT damage")
                try:
                    if trigger:
                        self.db.execute(f"DROP TRIGGER {trigger}")
                    self.assertGreater(self.db.execute(sql).rowcount, 0)
                    self.refused()
                finally:
                    self.db.execute("ROLLBACK TO damage")
                    self.db.execute("RELEASE damage")
        self.check()
        frame, _ = data._frames(self.db, self.split, "closed")[0]
        data.reveal_identities(self.db, {("pixel", frame["pixel_sha256"])},
                               source="fixture", reason="independent exposure")
        self.refused()

    def test_already_consumed(self):
        self.pin()
        self.db.execute("INSERT INTO optimizer_split_reveals(split,source,reason) VALUES(?,?,?)",
                        (self.split, "fixture", "prior reveal"))
        before = self.db.total_changes
        with self.assertRaises(data.AccessDenied):
            evaluation.preflight(self.db, self.access, self.campaign, self.keys,
                                 isolation=self.isolation, environment=self.environment,
                                 permission=self.permission)
        self.assertEqual(self.db.total_changes, before)

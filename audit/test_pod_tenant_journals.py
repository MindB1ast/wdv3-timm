"""Offline operator fixture; no tenant process or model execution."""
from contextlib import closing
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from audit import pod_tenant_journals as staging
from wdv3_server import journal, tenant_series
from wdv3_server.contract import PROTOCOL, Plan, digest
from wdv3_server.manifest import LIMITS, Original, check_manifest, schedule


def fixture(index):
    entries = (Original(f"{index:032x}", digest(index), 10, "png", 1, 1),)
    plan = Plan(PROTOCOL, f"{index+10:032x}", 1, "tag", "ordinary", None,
                (entries[0].commitment,), schedule(entries), digest("profiles"),
                LIMITS, digest("versions"), digest("vocabulary"))
    check_manifest(plan, entries)
    return plan


class TenantJournalsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve() / "operator"
        self.plans = (fixture(1), fixture(2))
        self.path = self.root / self.plans[0].sha256 / "jobs.sqlite"

    def test_portable_and_pristine(self):
        result = staging.prepare(self.root, self.plans)
        self.assertEqual(len(set(result.journal_ids)), 2)
        sha = hashlib.sha256(result.manifest).hexdigest()
        self.assertEqual(sha, result.manifest_sha256)
        copy = shutil.copytree(self.root, self.root.with_name("tenant"))
        self.assertEqual(staging.verify(copy, self.plans, expected_manifest_sha256=sha), result)
        manifest = json.loads(result.manifest)
        self.assertEqual(set(manifest), {"schema", "slots", "files"})
        self.assertEqual(len(manifest["files"]), 4)
        for i, plan in enumerate(self.plans):
            grants = dict(protocol=PROTOCOL, session_id=plan.session_id, generation=1,
                          role="tag", plans=[plan.sha256])
            jid = result.journal_ids[i]
            self.assertEqual(manifest["slots"][i], dict(plan_sha256=plan.sha256,
                             journal_id=jid, grants_sha256=digest(grants)))
            path = copy / plan.sha256 / "jobs.sqlite"
            pins = tenant_series._pristine(copy, path, dict(journal_id=jid, grants=grants))
            self.assertEqual(len(pins), 2)
            for file in (path, journal.binding_path(path)):
                data = file.read_bytes()
                self.assertEqual(manifest["files"][f"{plan.sha256}/{file.name}"],
                                 dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        with self.assertRaises(ValueError):
            staging.verify(copy, self.plans[::-1], expected_manifest_sha256=sha)
        with self.assertRaises(ValueError):
            staging.verify(copy, self.plans, expected_manifest_sha256=digest("wrong"))

    def test_reject_changed_generation(self):
        result = staging.prepare(self.root, self.plans)
        first, second = self.plans
        changed = replace(first, generation=first.generation + 1)
        with self.assertRaises(ValueError):
            staging.verify(self.root, (changed, second), expected_manifest_sha256=result.manifest_sha256)

    def test_fresh_preparation_rejects_previous_sha(self):
        original = staging.prepare(self.root, self.plans)
        other = self.root.with_name("fresh")
        fresh = staging.prepare(other, self.plans)
        self.assertTrue(set(original.journal_ids).isdisjoint(fresh.journal_ids))
        self.assertEqual(staging.verify(other, self.plans, expected_manifest_sha256=fresh.manifest_sha256),
                         fresh)
        with self.assertRaises(ValueError):
            staging.verify(other, self.plans, expected_manifest_sha256=original.manifest_sha256)

    @unittest.skipUnless(os.name == "posix", "POSIX permissions required")
    def test_reject_nonprivate_permissions(self):
        result = staging.prepare(self.root, self.plans)
        for path, mode in ((self.root, 0o750), (self.path.parent, 0o705),
                           (self.path, 0o640), (journal.binding_path(self.path), 0o604)):
            with self.subTest(path=path):
                original = path.stat().st_mode & 0o777
                path.chmod(mode)
                try:
                    with self.assertRaises(ValueError):
                        staging.verify(self.root, self.plans, expected_manifest_sha256=result.manifest_sha256)
                finally:
                    path.chmod(original)

    def test_reject_before_creation(self):
        first, second = self.plans
        for plans in ((), (first, first), (first, replace(second, session_id=first.session_id,
                                                           generation=2)),
                      (first, replace(second, inputs=first.inputs)),
                      (first, replace(second, versions_sha256=digest("other"))),
                      (replace(first, role="prepare", partition="unassigned"),)):
            with self.assertRaises(ValueError):
                staging.prepare(self.root, plans)
            self.assertFalse(self.root.exists())

    def test_collision_reserves_partial_tree(self):
        with patch.object(journal.secrets, "token_hex", return_value="a" * 32):
            with self.assertRaises(ValueError):
                staging.prepare(self.root, self.plans)
        original = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            staging.prepare(self.root, self.plans)
        self.assertEqual(self.path.read_bytes(), original)

    def test_foreign_files_links_and_swapped_witness(self):
        result = staging.prepare(self.root, self.plans)

        def reject():
            with self.assertRaises(ValueError):
                staging.verify(self.root, self.plans, expected_manifest_sha256=result.manifest_sha256)

        for extra in (self.root / "foreign", self.path.with_suffix(".sqlite-wal")):
            extra.touch()
            reject()
            extra.unlink()
        link = self.root.parent / "alias"
        link.hardlink_to(self.path)
        reject()
        link.unlink()
        witness = journal.binding_path(self.path)
        shutil.copyfile(self.root / self.plans[1].sha256 / witness.name, witness)
        reject()

    def test_used_or_modified_state_never_reset(self):
        for index, (bindings, statement) in enumerate((
                (False, "INSERT INTO jobs VALUES ('j','k','p','queued',0,1,NULL)"),
                (True, "INSERT INTO bindings VALUES ('j','k','p',1)"),
                (True, "UPDATE identity SET grants='wrong'"),
                (False, "PRAGMA user_version=1"))):
            root = self.root.with_name(str(index))
            result = staging.prepare(root, self.plans)
            path = root / self.plans[0].sha256 / "jobs.sqlite"
            file = journal.binding_path(path) if bindings else path
            with closing(sqlite3.connect(file)) as db, db:
                db.execute(statement)
            changed = file.read_bytes()
            with self.assertRaises(ValueError):
                staging.verify(root, self.plans, expected_manifest_sha256=result.manifest_sha256)
            with self.assertRaises(FileExistsError):
                staging.prepare(root, self.plans)
            self.assertEqual(file.read_bytes(), changed)

import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

from manager import migrations
from manager.catalog import Catalog
from manager.optimizer_contract import (
    ContractError,
    apply_changes,
    plan_digest,
    profile_digest,
    repeat_key,
    snapshot_digest,
    validate_profile,
    validate_snapshot,
)
from manager.optimizer_store import OptimizerStore, changed_inputs

HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64

OLD_SCHEMA = """
BEGIN;
CREATE TABLE roots(id INTEGER PRIMARY KEY,path TEXT UNIQUE,ro INTEGER,issues TEXT DEFAULT '[]');
CREATE TABLE images(id INTEGER PRIMARY KEY,root INTEGER REFERENCES roots);
CREATE TABLE versions(id INTEGER PRIMARY KEY);
CREATE TABLE tags(version INTEGER,tag TEXT);
CREATE TABLE writes(id INTEGER PRIMARY KEY);
CREATE TABLE methods(id INTEGER PRIMARY KEY);
CREATE TABLE facts(id INTEGER PRIMARY KEY);
CREATE TABLE bindings(version INTEGER,scope TEXT,stage TEXT,fact INTEGER,
 PRIMARY KEY(version,scope,stage));
CREATE TABLE snapshots(hash TEXT PRIMARY KEY);
CREATE TABLE investigations(task TEXT PRIMARY KEY);
CREATE TABLE attempts(id TEXT PRIMARY KEY);
CREATE TABLE judgements(event TEXT PRIMARY KEY);
INSERT INTO roots(path,ro) VALUES('original-root',1);
PRAGMA user_version=3;
COMMIT;
"""

OPTIMIZER_TABLES = {
    "optimizer_profiles",
    "optimizer_snapshots",
    "optimizer_runs",
    "optimizer_attempts",
    "optimizer_repeats",
    "optimizer_run_attempts",
    "optimizer_artifacts",
}


def profile(threshold=0.35):
    return {
        "schema_version": 1,
        "name": "base",
        "tagger": {
            "model": "wd-eva02-large-tagger-v3",
            "weights_sha256": HASH_A,
            "labels_sha256": HASH_B,
        },
        "full": {"gen_threshold": threshold, "char_threshold": 0.75},
        "detectors": [
            {
                "name": "bow_yolo",
                "kind": "yolo",
                "model_path": "models/yolo/bow.pt",
                "model_sha256": HASH_A,
                "confidence": 0.25,
                "classes": [0],
                "rules": {"remove_tags_from_region": ["wide shot"]},
            },
            {
                "name": "ribbon_sam",
                "kind": "sam",
                "prompt": "ribbon",
                "confidence": 0.5,
                "mask_threshold": 0.5,
                "min_mask_area_px": 1,
                "max_regions": 16,
            },
        ],
    }


def snapshot(label_hash=HASH_B):
    return {
        "schema_version": 1,
        "name": "fixture",
        "frames": [
            {
                "id": "group1/frame01",
                "image_sha256": HASH_A,
                "label_status": "verified",
                "label_sha256": label_hash,
            },
            {
                "id": "group2/frame02",
                "image_sha256": HASH_B,
                "label_status": "none",
            },
        ],
    }


def bounds():
    return {
        "schema_version": 1,
        "operations": [
            "set_full_threshold",
            "set_region_threshold",
            "set_rule_tags",
            "set_padding",
            "set_view_mode",
            "set_confidence",
            "set_classes",
            "set_sam_query",
            "set_enabled",
        ],
        "detectors": ["bow_yolo", "ribbon_sam"],
        "fields": ["remove_tags_from_region", "add_tags_to_region"],
        "classes": [0, 1],
        "ranges": {
            "threshold": {"min": 0.05, "max": 0.95},
            "confidence": {"min": 0.05, "max": 0.95},
            "mask_threshold": {"min": 0.1, "max": 0.9},
            "padding_px": {"min": 0, "max": 64},
            "padding_fraction": {"min": 0, "max": 0.25},
            "padding_percent": {"min": 0, "max": 50},
            "min_mask_area_px": {"min": 1, "max": 1000},
            "max_regions": {"min": 1, "max": 32},
        },
    }


def metric():
    return {
        "schema_version": 1,
        "metric": "F1-score",
        "direction": "maximize",
        "epsilon": 1e-8,
        "policy_version": "complete-labels-epsilon-v1",
        "min_coverage": 1.0,
        "min_samples": 2,
        "min_improvement": 0.01,
        "allowed_regressions": {"F1-score": 0.0},
    }


def budget():
    return {
        "schema_version": 1,
        "max_candidates": 8,
        "max_attempts": 12,
        "max_seconds": 600,
        "max_cost": 0.0,
    }


def hypothesis():
    return {
        "schema_version": 1,
        "problem": "Пропуски бантов",
        "change": "Снизить региональный порог",
        "targets": {"detectors": ["bow_yolo"], "tags": ["bow"]},
        "expected_effect": "Рост Recall",
        "changes": [
            {
                "op": "set_region_threshold",
                "detector": "bow_yolo",
                "category": "general",
                "value": 0.3,
            }
        ],
    }


def plan(threshold=0.35, label_hash=HASH_B):
    return {
        "schema_version": 1,
        "profile": profile(threshold),
        "snapshot": snapshot(label_hash),
        "hypothesis": hypothesis(),
        "bounds": bounds(),
        "metric": metric(),
        "budget": budget(),
    }


def versions():
    return {
        "models": {"wd": HASH_A, "bow_yolo": HASH_A},
        "rules": HASH_B,
        "code": "git:abc123",
        "metric_policy": "complete-labels-epsilon-v1",
    }


def tables(path):
    with closing(sqlite3.connect(path)) as db:
        return {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }


def version(path):
    with closing(sqlite3.connect(path)) as db:
        return db.execute("PRAGMA user_version").fetchone()[0]


def old_catalog(path):
    with closing(sqlite3.connect(path)) as db:
        db.executescript(OLD_SCHEMA)


class MigrationTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.fixture = self.root / "fixture"
        self.fixture.mkdir()
        old_catalog(self.fixture / "catalog.sqlite3")

    def copy_old(self, name):
        data = self.root / name
        data.mkdir()
        copyfile(self.fixture / "catalog.sqlite3", data / "catalog.sqlite3")
        return data

    def test_migrates_copy_of_old_database_with_backup(self):
        fixture_bytes = (self.fixture / "catalog.sqlite3").read_bytes()
        data = self.copy_old("work")
        self.assertEqual(version(data / "catalog.sqlite3"), 3)
        self.assertFalse(OPTIMIZER_TABLES & tables(data / "catalog.sqlite3"))
        self.assertEqual(migrations.inspect(data / "catalog.sqlite3"), 3)

        migrations.preflight(data)

        upgraded = data / "catalog.sqlite3"
        self.assertEqual(migrations.inspect(upgraded), 8)
        self.assertEqual(version(upgraded), 8)
        self.assertTrue(OPTIMIZER_TABLES <= tables(upgraded))
        with closing(sqlite3.connect(upgraded)) as db:
            self.assertEqual(
                db.execute("SELECT path,ro FROM roots").fetchall(),
                [("original-root", 1)],
            )
        self.assertFalse((data / ".migration").exists())

        backups = list((data / "backups").iterdir())
        self.assertEqual(len(backups), 1)
        backup = backups[0] / "catalog.sqlite3"
        self.assertTrue(backup.is_file())
        self.assertEqual(version(backup), 3)
        self.assertFalse(OPTIMIZER_TABLES & tables(backup))
        with closing(sqlite3.connect(backup)) as db:
            self.assertEqual(
                db.execute("SELECT path FROM roots").fetchall(),
                [("original-root",)],
            )

        # The isolated fixture itself is never modified.
        self.assertEqual(
            (self.fixture / "catalog.sqlite3").read_bytes(), fixture_bytes
        )
        migrations.preflight(data)
        self.assertEqual(len(list((data / "backups").iterdir())), 1)

    def test_interrupted_migration_restores_backup(self):
        data = self.copy_old("interrupted")

        def fail(db):
            raise RuntimeError("interrupted")

        steps = {
            "catalog.sqlite3": (*migrations.STEPS["catalog.sqlite3"], fail),
            "knowledge.sqlite3": (),
        }
        with patch.dict(migrations.STEPS, steps):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                migrations.preflight(data)

        restored = data / "catalog.sqlite3"
        self.assertEqual(version(restored), 3)
        self.assertFalse(OPTIMIZER_TABLES & tables(restored))
        with closing(sqlite3.connect(restored)) as db:
            self.assertEqual(
                db.execute("SELECT path FROM roots").fetchall(),
                [("original-root",)],
            )
        self.assertFalse((data / ".migration").exists())
        self.assertTrue(list((data / "backups").iterdir()))

        migrations.preflight(data)
        self.assertEqual(version(restored), 8)
        self.assertTrue(OPTIMIZER_TABLES <= tables(restored))

    def test_upgrades_optimizer_v4_without_losing_snapshots(self):
        data = self.copy_old("optimizer-v4")
        db_path = data / "catalog.sqlite3"
        with closing(sqlite3.connect(db_path)) as db, db:
            migrations.optimizer(db)
            db.execute("INSERT INTO optimizer_snapshots(digest,body) VALUES(?,'{}')", (HASH_A,))
            db.execute("PRAGMA user_version=4")
        migrations.preflight(data)
        self.assertEqual(migrations.inspect(db_path), 8)
        with closing(sqlite3.connect(db_path)) as db:
            self.assertEqual(db.execute("SELECT digest FROM optimizer_snapshots").fetchall(), [(HASH_A,)])
        self.assertEqual(version(next((data / "backups").iterdir()) / "catalog.sqlite3"), 4)

    def test_upgrades_optimizer_v5_through_v7_with_sealed_rows(self):
        for starting in (5, 6, 7):
            with self.subTest(starting=starting):
                data = self.copy_old(f"optimizer-v{starting}")
                db_path = data / "catalog.sqlite3"
                with closing(sqlite3.connect(db_path)) as db, db:
                    migrations.optimizer(db)
                    migrations.optimizer_data(db)
                    if starting >= 6:
                        migrations.optimizer_evaluation(db)
                    if starting >= 7:
                        migrations.optimizer_memory(db)
                    db.execute("INSERT INTO optimizer_snapshots(digest,body) VALUES(?,'{}')", (HASH_A,))
                    db.execute(
                        """INSERT INTO optimizer_splits(id,source_digest,closed_snapshot,manifest_digest,body,author)
                        VALUES('split',?,?,?,'{}','fixture')""",
                        (HASH_B, HASH_A, HASH_C),
                    )
                    db.execute(f"PRAGMA user_version={starting}")
                migrations.preflight(data)
                self.assertEqual(migrations.inspect(db_path), 8)
                with closing(sqlite3.connect(db_path)) as db:
                    self.assertEqual(db.execute("SELECT id FROM optimizer_splits").fetchall(), [("split",)])
                backup = next((data / "backups").iterdir()) / "catalog.sqlite3"
                self.assertEqual(version(backup), starting)


class StoreTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.data = self.root / "manager"
        self.data.mkdir()
        migrations.preflight(self.data)
        self.cat = Catalog(self.data)
        self.store = OptimizerStore(self.cat)

    def test_profiles_snapshots_runs(self):
        base = plan()
        saved = self.store.save_profile(base["profile"], author="tester")
        self.assertTrue(saved["created"])
        self.assertEqual(saved["version"], 1)
        self.assertIsNone(saved["parent"])
        self.assertEqual(saved["digest"], profile_digest(base["profile"]))
        duplicate = self.store.save_profile(base["profile"])
        self.assertFalse(duplicate["created"])
        self.assertEqual(duplicate["id"], saved["id"])

        changed = plan(threshold=0.4)
        second = self.store.save_profile(changed["profile"], author="tester")
        self.assertTrue(second["created"])
        self.assertEqual(second["version"], 2)
        self.assertEqual(second["parent"], saved["id"])
        self.assertEqual(
            self.store.profile(name="base", version=1)["profile"]["full"]["gen_threshold"],
            0.35,
        )
        self.assertEqual(
            self.store.profile(name="base")["profile"]["full"]["gen_threshold"], 0.4
        )
        self.assertEqual(self.store.profile(saved["id"])["version"], 1)
        self.assertEqual(len(self.store.profiles("base")), 2)
        with self.assertRaisesRegex(ValueError, "не найдена"):
            self.store.profile(name="missing")
        invalid = profile()
        invalid["full"].pop("gen_threshold")
        with self.assertRaises(ContractError):
            self.store.save_profile(invalid)
        self.assertEqual(len(self.store.profiles("base")), 2)

        snap = self.store.save_snapshot(base["snapshot"])
        self.assertTrue(snap["created"])
        self.assertEqual(snap["digest"], snapshot_digest(base["snapshot"]))
        self.assertEqual(snap["frames"], 2)
        again = self.store.save_snapshot(base["snapshot"])
        self.assertFalse(again["created"])
        self.assertEqual(again["digest"], snap["digest"])
        self.assertEqual(
            self.store.snapshot(snap["digest"])["snapshot"],
            validate_snapshot(base["snapshot"]),
        )

        run = self.store.create_run(
            base, run_id="run-1", author="tester", versions=versions()
        )
        self.assertEqual(run["id"], "run-1")
        self.assertEqual(run["profile_id"], saved["id"])
        self.assertEqual(run["snapshot_digest"], snap["digest"])
        self.assertEqual(run["status"], "planned")
        self.assertEqual(run["versions"], versions())
        self.assertRegex(run["plan_digest"], r"^[0-9a-f]{64}$")
        self.assertEqual(run["plan_digest"], plan_digest(plan()))
        fetched = self.store.run("run-1")
        self.assertEqual(fetched["plan_digest"], run["plan_digest"])
        self.assertEqual(
            self.store.profile(run["profile_id"])["profile"],
            validate_profile(base["profile"]),
        )
        self.assertEqual(
            self.store.snapshot(run["snapshot_digest"])["snapshot"],
            validate_snapshot(base["snapshot"]),
        )
        with self.assertRaisesRegex(ValueError, "уже существует"):
            self.store.create_run(base, run_id="run-1", versions=versions())
        invalid_plan = plan()
        invalid_plan["budget"].pop("max_cost")
        with self.assertRaises(ContractError):
            self.store.create_run(invalid_plan, run_id="bad")
        self.assertEqual([item["id"] for item in self.store.runs()], ["run-1"])
        with self.assertRaisesRegex(ValueError, "не найден"):
            self.store.run("bad")
        no_versions = self.store.create_run(base, run_id="run-no-versions")
        self.assertIsNone(no_versions["versions"])
        with self.assertRaisesRegex(ValueError, "версии входов"):
            self.store.reserve_attempt("run-no-versions", hypothesis()["changes"])

    def test_attempts_repeats_and_artifacts(self):
        base = plan()
        self.store.create_run(
            base, run_id="run-1", versions=versions()
        )
        first_change = [
            {
                "op": "set_region_threshold",
                "detector": "bow_yolo",
                "category": "general",
                "value": 0.3,
            }
        ]
        second_change = [
            {
                "op": "set_full_threshold",
                "category": "general",
                "value": 0.4,
            }
        ]
        third_change = [
            {"op": "set_enabled", "detector": "ribbon_sam", "enabled": False}
        ]
        with self.assertRaises(ContractError):
            self.store.reserve_attempt(
                "run-1", [{"op": "set_full_threshold", "category": "general", "value": 2}]
            )
        self.assertEqual(self.store.attempts("run-1"), [])

        reserved = self.store.reserve_attempt("run-1", first_change)
        self.assertFalse(reserved["reused"])
        self.assertEqual(reserved["state"], "reserved")
        self.assertFalse(reserved["requires_reconciliation"])
        self.assertEqual(reserved["attempt"]["ordinal"], 1)
        self.assertRegex(reserved["repeat_key"], r"^[0-9a-f]{64}$")
        attempt_id = reserved["attempt"]["id"]

        duplicate = self.store.reserve_attempt("run-1", first_change)
        self.assertTrue(duplicate["reused"])
        self.assertTrue(duplicate["requires_reconciliation"])
        self.assertEqual(duplicate["attempt"]["id"], attempt_id)

        updated = self.store.update_attempt(
            attempt_id,
            state="completed",
            outcome="success",
            result={"F1-score": 0.81},
        )
        self.assertEqual(updated["status"], "completed")
        self.assertEqual(updated["outcome"], "success")
        self.assertEqual(updated["result"], {"F1-score": 0.81})
        self.assertEqual(self.store.repeat(reserved["repeat_key"])["state"], "completed")
        repeated = self.store.reserve_attempt("run-1", first_change)
        self.assertTrue(repeated["reused"])
        self.assertFalse(repeated["requires_reconciliation"])
        self.assertEqual(repeated["state"], "completed")

        unknown = self.store.reserve_attempt("run-1", second_change)
        self.store.update_attempt(unknown["attempt"]["id"], state="unknown")
        pending = self.store.reserve_attempt("run-1", second_change)
        self.assertTrue(pending["reused"])
        self.assertTrue(pending["requires_reconciliation"])
        self.assertEqual(pending["state"], "unknown")

        failed = self.store.reserve_attempt("run-1", third_change)
        self.store.update_attempt(
            failed["attempt"]["id"], state="failed", outcome="error"
        )
        retried = self.store.reserve_attempt("run-1", third_change)
        self.assertFalse(retried["reused"])
        self.assertNotEqual(retried["attempt"]["id"], failed["attempt"]["id"])
        self.assertEqual(retried["repeat_key"], failed["repeat_key"])
        self.assertEqual(retried["attempt"]["ordinal"], 4)
        history = self.store.repeat_history(retried["repeat_key"])
        self.assertEqual(
            [(item["attempt"]["id"], item["state"]) for item in history],
            [
                (retried["attempt"]["id"], "reserved"),
                (failed["attempt"]["id"], "failed"),
            ],
        )
        with self.assertRaisesRegex(ValueError, "состояние"):
            self.store.update_attempt(retried["attempt"]["id"], state="magic")

        # A second run reuses a completed attempt and records the link.
        self.store.create_run(base, run_id="run-2", versions=versions())
        reused = self.store.reserve_attempt("run-2", first_change)
        self.assertTrue(reused["reused"])
        self.assertEqual(reused["attempt"]["id"], attempt_id)
        self.assertEqual(reused["run"], "run-2")
        self.assertIn(
            attempt_id, [item["id"] for item in self.store.attempts("run-2")]
        )

        artifact = self.store.link_artifact(
            attempt_id, "report", "artifacts/report.json", HASH_C, size=123
        )
        self.assertTrue(artifact["created"])
        self.assertEqual(artifact["sha256"], HASH_C)
        self.assertEqual(artifact["size"], 123)
        same = self.store.link_artifact(
            attempt_id, "report", "artifacts/report.json", HASH_C, size=123
        )
        self.assertFalse(same["created"])
        with self.assertRaisesRegex(ValueError, "другим хешем"):
            self.store.link_artifact(
                attempt_id, "report", "artifacts/report.json", HASH_B, size=123
            )
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.store.link_artifact(attempt_id, "other", "x.png", "bad")
        with self.assertRaisesRegex(ValueError, "Попытка не найдена"):
            self.store.link_artifact("missing", "report", "x", HASH_C)
        self.assertEqual(len(self.store.artifacts(attempt_id)), 1)

    def test_repeat_keys_distinguish_changed_inputs(self):
        base = plan()
        current_versions = versions()
        self.store.create_run(base, run_id="run-1", versions=current_versions)
        changes = [
            {
                "op": "set_region_threshold",
                "detector": "bow_yolo",
                "category": "general",
                "value": 0.3,
            }
        ]
        reserved = self.store.reserve_attempt("run-1", changes)
        key = reserved["repeat_key"]
        candidate = apply_changes(base["profile"], changes)
        self.assertEqual(
            key, repeat_key(candidate, base["snapshot"], current_versions)
        )

        other_changes = [
            {
                "op": "set_full_threshold",
                "category": "general",
                "value": 0.4,
            }
        ]
        other = self.store.reserve_attempt("run-1", other_changes)
        other_candidate = apply_changes(base["profile"], other_changes)
        self.assertEqual(
            self.store.compare_repeats(key, other["repeat_key"]),
            {"same": False, "changed": ["profile"]},
        )
        self.assertEqual(
            self.store.compare_repeats(key, key), {"same": True, "changed": []}
        )
        related = self.store.related_repeats(
            candidate, base["snapshot"], current_versions
        )
        self.assertEqual(related["repeat_key"], key)
        self.assertEqual(
            [(item["repeat_key"], item["changed"], item["comparable"]) for item in related["items"]],
            [(other["repeat_key"], ["profile"], False)],
        )

        same = self.store.related_repeats(
            candidate, base["snapshot"], current_versions
        )
        self.assertEqual(same["repeat_key"], key)
        self.assertEqual(
            [item for item in same["items"] if item["repeat_key"] == key], []
        )

        scenarios = [
            (
                "profile",
                apply_changes(plan(threshold=0.4)["profile"], changes),
                base["snapshot"],
                current_versions,
            ),
            ("snapshot", candidate, snapshot(HASH_A), current_versions),
            (
                "models",
                candidate,
                base["snapshot"],
                {**current_versions, "models": {"wd": HASH_B}},
            ),
            (
                "rules",
                candidate,
                base["snapshot"],
                {**current_versions, "rules": "changed"},
            ),
            (
                "code",
                candidate,
                base["snapshot"],
                {**current_versions, "code": "git:changed"},
            ),
            (
                "metric_policy",
                candidate,
                base["snapshot"],
                {**current_versions, "metric_policy": "other-policy"},
            ),
        ]
        for field, prof, snap, vers in scenarios:
            with self.subTest(changed=field):
                related = self.store.related_repeats(prof, snap, vers)
                self.assertNotEqual(related["repeat_key"], key)
                item = next(
                    item for item in related["items"] if item["repeat_key"] == key
                )
                self.assertIn(field, item["changed"])
                self.assertFalse(item["comparable"])
                self.assertFalse(item["exact"])
        self.assertNotEqual(other_candidate, candidate)
        self.assertEqual(
            changed_inputs(
                {"profile": "a", "snapshot": "b", "models": 1, "rules": 1, "code": 1, "metric_policy": 1},
                {"profile": "a", "snapshot": "b", "models": 2, "rules": 1, "code": 1, "metric_policy": 1},
            ),
            ["models"],
        )


if __name__ == "__main__":
    unittest.main()

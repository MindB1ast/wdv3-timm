"""Synthetic-only handoff tests; local disposable SQLite, no service or model."""
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from manager import optimizer_data as data
from manager.catalog import Catalog
from manager.optimizer_contract import canonical, digest, profile_digest
from manager.optimizer_evaluation import OptimizerEvaluator
from manager.optimizer_store import OptimizerStore
from manager.pod_evaluation import _check_final

from . import cohort_search_replay as replay_adapter, danbooru_cohort_scorer as scorer
from ._cohort_replay_fixture import definitions
from .cohort_visual_package import SourcePins, issue_report, prepare_package
from .remote_package import split_pin
from .test_cohort_visual_report import image, pin
from .test_dot_research_pilot import baseline_profile, bounds
from .test_optimizer_store import plan, versions


class VisualPackage(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.packages, self.reports = root / "packages", root / "reports"
        self.packages.mkdir()
        self.reports.mkdir()
        self.catalog = Catalog(root / "synthetic")
        store = data.OptimizerData(self.catalog)
        pilot = [image(i) for i in range(4)]
        self.enterContext(patch.object(data, "REVEALED_PILOT_IMAGE_SHA256",
                                      frozenset(map(pin, pilot))))
        store.register_pilot_pixels(pilot)
        vocabulary = b"name,category\nbow,0\nribbon,0\n"
        colors = {f"private/{i}.png": i for i in (40, 100, 160, 220)}
        originals = {k: image(c) for k, c in colors.items()}
        refs = {k: ["bow", f"other_{c}"] for k, c in colors.items()}
        frames = [dict(id=k, image_sha256=pin(raw), label_status="unverified",
                       label_sha256=scorer.label_sha256(refs[k])) for k, raw in originals.items()]
        split = store.seal_split(dict(schema_version=1, vocabulary_sha256=pin(vocabulary),
                                      frames=frames), load_image=originals.__getitem__)
        self.store = OptimizerStore(self.catalog)
        proposal = plan()
        replay_profile = baseline_profile()
        replay_profile["tagger"]["labels_sha256"] = pin(vocabulary)
        with self.catalog.open() as db:
            db.execute("BEGIN")
            proposal["snapshot"] = data.search_snapshot(db, split)
            seal = split_pin(db, split)
            groups = dict(db.execute("SELECT frame_id,group_key FROM optimizer_split_frames "
                                     "WHERE split=? AND part='search'", (split,)))
        self.replay_base = dict(split=split, snapshot_sha256=digest(proposal["snapshot"]),
                                baseline_profile=replay_profile, bounds=bounds())
        self.configs = root / "synthetic-configs"
        self.configs.mkdir()
        self.enterContext(patch.object(replay_adapter, "DEFINITIONS", definitions(self.configs)))
        approved = replay_adapter.profiles(self.replay_base, self.configs)["A"]
        # Manager's regional base deliberately differs from the normalized A.
        proposal["profile"] = dict(approved, full=dict(approved["full"], gen_threshold=.35),
                                   detectors=[dict(d, enabled=True) for d in approved["detectors"]])
        self.regional = profile_digest(proposal["profile"])
        proposal["bounds"] = bounds()
        proposal["hypothesis"]["targets"]["detectors"] = ["person"]
        proposal["hypothesis"]["changes"][0]["detector"] = "person"
        run = self.store.create_run(proposal, split_id=split, versions=versions())
        self.access = data.AccessContext("evaluation", split, run["id"])
        a_changes = replay_adapter.read(self.configs / "candidates.json")["A"]
        a_attempt = self.store.reserve_attempt(run["id"], a_changes)["attempt"]["id"]
        self.store.update_attempt(a_attempt, state="completed")
        attempt = self.complete(.42)
        with self.catalog.open() as db:
            candidate, = db.execute("SELECT profile_digest FROM optimizer_repeats WHERE attempt=?",
                                    (attempt,)).fetchone()
        profiles = {"A": profile_digest(approved), "P01": candidate}
        search = proposal["snapshot"]["frames"]
        keys = [f["id"] for f in search]
        self.closed = min(colors.keys() - set(keys))
        self.key = keys[0]
        manifest = dict(schema="cohort-score-v1", part="search", profiles=profiles, control_groups=2,
                        search_sha256=run["snapshot_digest"], vocabulary_sha256=pin(vocabulary),
                        frames={f["id"]: dict(group=groups[f["id"]], size="small",
                                              image_sha256=f["image_sha256"],
                                              label_sha256=f["label_sha256"]) for f in search})
        flags = dict(mode="reuse_only", complete=True, model_calls=dict.fromkeys(scorer.CALLS, 0))
        replay = dict(**flags, part="search", manifest_sha256=digest(manifest), results={})
        for name, profile in profiles.items():
            tags = ["bow", "ribbon"] if name == "A" else ["bow"]
            cells = {k: dict(complete=True, image_sha256=pin(originals[k]),
                             merged_tags=dict(general=tags)) for k in keys}
            replay["results"][name] = dict(**flags, profile_sha256=profile, cost_us=0, frames=cells)
        previews = {k: image(colors[k], (40, 30), "JPEG") for k in keys}
        records = {f["id"]: dict(part="search", image_sha256=f["image_sha256"],
                                 pixel_sha256=f["pixel_sha256"], preview_sha256=pin(previews[f["id"]]))
                   for f in search}
        self.sources = SourcePins(
            split=split, run_id=run["id"], attempt=attempt, plan_sha256=run["plan_digest"],
            a_attempt=a_attempt, a_sha256=profiles["A"], final_sha256=candidate, control_groups=2,
            versions_sha256=digest(run["versions"]),
            journal_sha256=pin(b"synthetic-journal"), split_sha256=seal,
            search_sha256=run["snapshot_digest"], manifest_sha256=digest(manifest),
            run_sha256=digest(replay), previews_sha256=digest(records),
            evidence_sha256=None, measurements_sha256=None, final="P01", synthetic=True)
        self.log = []
        self.inputs = dict(manifest=manifest, labels={k: dict(general=refs[k]) for k in keys},
                           vocabulary=vocabulary, run=replay, preview_records=records,
                           previews=previews, evidence={}, measurements=[])
        # All image loading needed to construct the synthetic split is now over.
        self.enterContext(patch.object(data, "image_identity", side_effect=AssertionError))
        self.enterContext(patch.object(data, "_claim_closed_snapshot", side_effect=AssertionError))

    def complete(self, value):
        changes = [dict(op="set_full_threshold", category="general", value=value)]
        row = self.store.reserve_attempt(self.access.run_id, changes)
        attempt = row["attempt"]["id"]
        self.store.update_attempt(attempt, state="completed")
        return attempt

    def append(self, record):
        self.log.append(record)
        return True

    def prepare(self, **overrides):
        options = dict(catalog=self.catalog, access=self.access, sources=self.sources,
                       replay_base=self.replay_base, replay_configs=self.configs,
                       record_prepared=self.append, **self.inputs)
        return prepare_package(self.packages, **(options | overrides))

    def issue(self, **overrides):
        options = dict(catalog=self.catalog, access=self.access,
                       sources=self.sources, prepared=self.log[0])
        return issue_report(self.packages, self.reports, **(options | overrides))

    def freeze(self, attempt=None):
        return OptimizerEvaluator(self.catalog).pin_final(self.access, attempt or self.sources.attempt)

    def test_prepare_pin_issue_without_trace_or_benchmark(self):
        prepared = self.prepare()
        self.assertNotEqual(self.regional, prepared.a_sha256)
        self.assertEqual(prepared.a_sha256, self.sources.a_sha256)
        self.assertNotEqual(prepared.a_attempt, prepared.attempt)
        self.assertEqual(self.log, [prepared])
        package, = self.packages.iterdir()
        raw = package.read_bytes()
        self.assertEqual(pin(raw), prepared.package_sha256)
        self.assertNotIn(self.closed.encode(), raw)
        self.assertNotIn(prepared.package_sha256.encode(), raw)
        self.assertFalse(package.stat().st_mode & stat.S_IWUSR)
        with self.assertRaises(ValueError):
            self.issue()
        self.assertFalse(list(self.reports.iterdir()))
        self.assertEqual(self.freeze(), prepared.final_sha256)
        with self.assertRaises(ValueError):
            self.prepare()
        html = self.issue().read_text(encoding="utf-8")
        self.assertIn("СИНТЕТИКА", html)
        self.assertIn("Нет трассировки", html)
        self.assertIn("в квитанции нет записи", html)
        self.assertNotIn("private/", html)
        self.assertEqual(package.read_bytes(), raw)
        with self.catalog.open() as db:
            self.assertFalse(db.execute("SELECT 1 FROM optimizer_split_reveals").fetchone())

    def test_final_a_requires_the_approved_attempt(self):
        self.sources = replace(self.sources, final="A", final_sha256=self.sources.a_sha256)
        with self.assertRaises(ValueError):
            self.prepare()
        self.sources = replace(self.sources, attempt=self.sources.a_attempt)
        prepared = self.prepare()
        self.assertEqual(prepared.a_attempt, prepared.attempt)
        self.assertEqual(self.freeze(), prepared.a_sha256)
        self.assertIn("Финал — базовый профиль A", self.issue().read_text(encoding="utf-8"))

    def repin_scorer(self, **changes):
        manifest, replay = self.inputs["manifest"], self.inputs["run"]
        replay["manifest_sha256"] = digest(manifest)
        self.sources = replace(self.sources, manifest_sha256=digest(manifest),
                               run_sha256=digest(replay), **changes)

    def test_rehashed_regional_attempt_cannot_impersonate_replay_a(self):
        regional_attempt = self.complete(.35)
        self.inputs["manifest"]["profiles"]["A"] = self.regional
        self.inputs["run"]["results"]["A"]["profile_sha256"] = self.regional
        self.repin_scorer(a_attempt=regional_attempt, a_sha256=self.regional)
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(self.log)

    def test_rehashed_group_count_cannot_promote_a_preliminary_report(self):
        self.inputs["manifest"]["control_groups"] = 20
        self.repin_scorer()
        with self.assertRaises(ValueError):
            self.prepare()
        with self.assertRaises(ValueError):
            self.prepare(sources=replace(self.sources, control_groups=20))
        del self.inputs["manifest"]["control_groups"]
        self.repin_scorer()
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(self.log)

    def test_wrong_completed_attempt_or_approval(self):
        other = self.complete(.48)
        for fields in (dict(a_attempt=other), dict(attempt=other),
                       dict(a_sha256=self.regional), dict(final_sha256=self.regional)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.prepare(sources=replace(self.sources, **fields))
        self.assertFalse(self.log)

    def test_verified_sources_and_stale_operator_records(self):
        evidence = {self.key: {"ribbon": [dict(
            source="full", reason="threshold", bbox=None, a=.15, final=.42,
            trace=dict(owner="full", rule="general_threshold", effect="block", score=.4,
                       profile_sha256=self.inputs["manifest"]["profiles"]["P01"]))]}}
        rows = [dict(profile="A", mode="warm", size=1, result=dict(gap="budget"))]
        self.sources = replace(self.sources, evidence_sha256=digest(evidence),
                               measurements_sha256=digest(rows))
        self.prepare(evidence=evidence, measurements=rows)
        self.freeze()
        for field in ("journal_sha256", "measurements_sha256", "evidence_sha256", "run_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.issue(sources=replace(self.sources, **{field: "0" * 64}))
        for field in ("package_sha256", "receipt_sha256", "final_sha256", "sources_sha256",
                      "a_attempt", "a_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.issue(prepared=replace(self.log[0], **{field: "0" * 64}))
        self.assertFalse(list(self.reports.iterdir()))
        html = self.issue().read_text(encoding="utf-8")
        self.assertIn("full.general_threshold", html)
        self.assertIn("лимит бюджета", html)

    def test_no_unsigned_additions_or_cross_split_previews(self):
        for field in ("plan_sha256", "versions_sha256", "split_sha256", "search_sha256", "manifest_sha256",
                      "run_sha256", "previews_sha256", "attempt"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.prepare(sources=replace(self.sources, **{field: "0" * 64}))
        with self.assertRaises(ValueError):
            self.prepare(measurements=[dict(profile="A", mode="cold", size=1,
                                            result=dict(gap="budget"))])
        with self.assertRaises(ValueError):
            self.prepare(evidence={self.key: {}})
        with self.assertRaises(ValueError):
            self.prepare(access=data.AccessContext("review", self.access.split_id, self.access.run_id))
        previews = self.inputs["previews"]
        with self.assertRaises(ValueError):
            self.prepare(previews=dict(zip(previews, reversed(list(previews.values())))))
        records = dict(self.inputs["preview_records"])
        records[self.closed] = records.pop(self.key)
        with self.assertRaises(ValueError):
            self.prepare(preview_records=records, sources=replace(self.sources, previews_sha256=digest(records)),
                         previews={self.closed if k == self.key else k: v for k, v in previews.items()})
        self.assertFalse(self.log)
        self.assertFalse(list(self.packages.iterdir()))

    def test_unknown_attempt_blocks_preparation(self):
        row = self.store.reserve_attempt(self.access.run_id,
                                         [dict(op="set_full_threshold", category="general", value=.47)])
        self.store.update_attempt(row["attempt"]["id"], state="unknown")
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(self.log)

    def test_different_completed_attempt_pinned(self):
        self.prepare()
        self.freeze(self.complete(.48))
        with self.assertRaises(ValueError):
            self.issue()
        self.assertFalse(list(self.reports.iterdir()))

    def test_manager_sql_rejects_final_update(self):
        self.prepare()
        self.freeze()
        with self.catalog.open(True) as db:
            split = self.access.split_id
            query = "SELECT body,digest FROM optimizer_evaluation_finals WHERE split=?"
            original = tuple(db.execute(query, (split,)).fetchone())
            with self.assertRaisesRegex(sqlite3.IntegrityError, "optimizer evaluation is immutable"):
                db.execute("UPDATE optimizer_evaluation_finals SET body=?,digest=? WHERE split=?",
                           (canonical({}), digest({}), split))
            self.assertEqual(tuple(db.execute(query, (split,)).fetchone()), original)
        self.assertTrue(self.issue().is_file())

    def test_rehashed_fake_final_is_not_a_manager_pin(self):
        self.prepare()
        self.freeze()
        with self.catalog.open() as db:
            db.execute("BEGIN")
            record = data._split(db, self.access.split_id)
            run = data._bound_run(db, self.access, ("evaluation",))
            vocabulary = self.inputs["manifest"]["vocabulary_sha256"]
            row = db.execute("SELECT * FROM optimizer_evaluation_finals WHERE split=? AND run=?",
                             (self.access.split_id, self.access.run_id)).fetchone()
            _check_final(db, record, run, row, vocabulary)
            fake = json.loads(row["body"])
            fake["profiles"]["candidate"] = fake["profiles"]["regional_base"]
            forged = dict(row, body=canonical(fake), digest=digest(fake))
            self.assertNotEqual(forged["digest"], row["digest"])
            with self.assertRaises(data.AccessDenied):
                _check_final(db, record, run, forged, vocabulary)
        self.assertFalse(list(self.reports.iterdir()))

    def test_no_overwrite_and_detect_replacement(self):
        self.prepare()
        package, = self.packages.iterdir()
        package.chmod(stat.S_IRUSR | stat.S_IWUSR)
        package.write_bytes(b"other")
        package.chmod(stat.S_IRUSR)
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertEqual(package.read_bytes(), b"other")
        self.assertEqual(len(self.log), 1)
        self.freeze()
        with self.assertRaises(ValueError):
            self.issue()
        self.assertFalse(list(self.reports.iterdir()))

    def test_no_success_when_journal_did_not_commit(self):
        with self.assertRaises(ValueError):
            self.prepare(record_prepared=lambda entry: False)
        self.assertFalse(self.log)
        self.assertFalse(list(self.reports.iterdir()))

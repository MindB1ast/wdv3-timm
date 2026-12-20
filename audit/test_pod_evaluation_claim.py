"""Temporary Catalog only; synthetic prepare receipts and a test-only live lease."""
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

from Scripts.optimizer_versions import observed_versions
from audit import test_pod_evaluation, test_pod_seal
from manager import optimizer_data as data, pod_evaluation_claim as claim
from manager.catalog import Catalog
from manager.optimizer_contract import canonical, digest
from wdv3_server.contract import PROTOCOL, Plan, digest as wire_digest
from wdv3_server.archive_stream import V2
from wdv3_server.inference import version_pin
from wdv3_server.manifest import LIMITS, Memory, schedule


class FileStampTest(unittest.TestCase):
    def test_windows_stat_sources_and_posix_strictness(self):
        path = Path(self.enterContext(TemporaryDirectory())).resolve() / "source"
        path.write_bytes(b"fixture")
        files = ((path, sha256(b"fixture").hexdigest(), 7),)
        info = path.lstat()
        fields = {key: getattr(info, key) for key in (
            "st_mode", "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")}
        opened = SimpleNamespace(**dict(fields, st_ctime_ns=info.st_ctime_ns + 1))
        with patch.object(claim, "os") as platform:
            platform.name = "nt"
            platform.fstat.return_value = opened
            self.assertEqual(claim._verify_files(files), (claim._stamp(info),))
            for key in ("st_dev", "st_ino", "st_size"):
                with self.subTest(field=key), self.assertRaises(ValueError):
                    platform.fstat.return_value = SimpleNamespace(**(vars(opened) | {key: fields[key] + 1}))
                    claim._verify_files(files)
            for key in ("st_mtime_ns", "st_ctime_ns"):
                changed = SimpleNamespace(**(vars(opened) | {key: fields[key] + 2}))
                with self.subTest(field=key), self.assertRaises(ValueError):
                    platform.fstat.side_effect = [opened, changed]
                    claim._verify_files(files)
            platform.fstat.side_effect = None
            platform.fstat.return_value = opened
            with patch.object(claim, "_current", side_effect=[claim._stamp(info), claim._stamp(opened)]):
                with self.assertRaises(ValueError):
                    claim._verify_files(files)
            platform.name = "posix"
            with self.assertRaises(ValueError):
                claim._verify_files(files)


class EvaluationClaimTest(unittest.TestCase):
    def setUp(self):
        # Add a second encoding for every eligible singleton, with the same
        # label. Inventory drops those duplicates before writing split rows.
        original_png = test_pod_seal.png
        setup = test_pod_seal.SealTest.setup_campaign
        images = {}

        def png(index, salt):
            if type(salt) is int:
                images[salt] = original_png(index - 153 if salt >= 260 else index, salt)
                return images[salt]
            return original_png(index, salt)

        def checksum(value):
            if isinstance(value, list) and value[0] == "label" and value[1] >= 260:
                return digest(["label", value[1] - 153])
            return digest(value)

        fx = self.fx = test_pod_evaluation.EvaluationPreflightTest()
        self.addCleanup(fx.doCleanups)
        self.settings = dict(device="cpu", wd_models={}, yolo_models={})
        self.workspace = Memory(128 << 20, 0)
        self.server_pin = version_pin(self.settings, self.workspace, schema=V2)
        self.versions = observed_versions(self.settings)
        with patch.object(test_pod_seal, "png", png), patch.object(test_pod_seal, "digest", checksum), \
                patch.object(test_pod_evaluation, "versions", return_value=self.versions.copy()), \
                patch.object(test_pod_seal.SealTest, "setup_campaign", lambda s, n: setup(s, 313)):
            fx.setUp()
        fx.pin()
        pins = fx.check()
        root = Path(fx.db.execute("PRAGMA database_list").fetchone()["file"]).parent.resolve()
        final = json.loads(fx.db.execute("SELECT body FROM optimizer_evaluation_finals").fetchone()[0])
        rows = data._frames(fx.db, fx.split, "closed")
        originals = {c.post_id: c.original for c in fx.campaign.inventory.candidates}
        entries = tuple(replace(originals[int(Path(f["id"]).stem)], ref=ref) for f, ref in rows)
        self.plan = Plan(
            PROTOCOL, "a" * 32, 1, "evaluate", "closed", pins.manifest_sha256,
            tuple(e.commitment for e in entries), schedule(entries),
            wire_digest([final["profiles"][k] for k in ("full", "regional_base", "candidate")]),
            LIMITS, self.server_pin, fx.campaign.inventory.vocabulary_sha256)
        self.paths = {}
        self.tokens = set()
        for frame, _ in rows:
            i = int(Path(frame["id"]).stem)
            self.tokens.update(data._tokens(frame))
            for post in ([i, i + 153] if i >= 107 else [i, 103]):
                self.assertTrue(i >= 107 or i == 102)
                image, label = root / f"{post}.png", root / f"{post}.txt"
                image.write_bytes(images[post])
                label.write_bytes(canonical(["label", i]).encode())
                self.paths[image.name] = (image, label)
                self.tokens.add(("image", originals[post].image_sha256))
        self.alias = next(k for k in self.paths if int(Path(k).stem) >= 260)
        fx.db.commit()
        self.catalog = Catalog(root)
        self.options = dict(access=fx.access, campaign=fx.campaign, keys=fx.keys,
                            isolation=fx.isolation, environment=fx.environment,
                            permission=fx.permission, pins=pins, operator_request_id="b" * 32,
                            server_versions_sha256=self.server_pin,
                            plan=self.plan, approved_plan_sha256=self.plan.sha256, paths=self.paths)

    def live(self, *, nonce, binding_sha256, environment, paths):
        return nullcontext(claim._LiveEvidence(
            nonce, binding_sha256, environment, self.server_pin, self.versions.copy(), digest("fixture")))

    def attempt(self, **changes):
        return claim._claim(self.catalog, **(self.options | changes))

    def refused(self, **changes):
        with self.assertRaisesRegex(data.AccessDenied, "^Pod evaluation claim unavailable$"):
            self.attempt(**changes)
        with self.catalog.open() as db:
            for table in ("optimizer_split_reveals", "optimizer_revealed"):
                self.assertIsNone(db.execute(f"SELECT 1 FROM {table}").fetchone())

    def receipt(self):
        with self.catalog.open() as db:
            row, = db.execute("SELECT split,source,reason FROM optimizer_split_reveals")
            self.assertEqual((row[0], row[1]), (self.fx.split, "evaluation"))
            body = json.loads(row[2])
            self.assertNotIn("job_id", body)
            self.assertEqual(body["operator_request_id"], self.options["operator_request_id"])
            self.assertEqual(body["server_versions_sha256"], self.server_pin)
            self.assertEqual(body["final_versions_sha256"], digest(self.versions))
            self.assertEqual(body["plan_sha256"], self.plan.sha256)
            self.assertEqual(body["pins"]["final_sha256"], self.fx.permission.final_sha256)
            self.assertEqual({tuple(r) for r in db.execute(
                "SELECT kind,content_hash FROM optimizer_revealed WHERE split=? AND source='evaluation'",
                (self.fx.split,))}, self.tokens)
            return digest(body)

    def test_gate_requires_independent_fresh_observations(self):
        self.refused()
        with patch.object(claim, "_operator_lease", return_value=nullcontext(True)):
            self.refused()
        for change in (dict(nonce="a" * 64), dict(binding_sha256=digest("other")),
                       dict(environment=self.fx.isolation.search), dict(server_versions_sha256=digest("old"))):
            def stale(**kwargs):
                with self.live(**kwargs) as evidence:
                    return nullcontext(replace(evidence, **change))
            with patch.object(claim, "_operator_lease", stale):
                self.refused()
        with patch.object(claim, "_operator_lease", self.live):
            result = self.attempt()
        self.assertEqual(result, self.receipt())

    def test_v2_server_pin_and_observed_versions_are_independent(self):
        other = version_pin(self.settings, Memory(self.workspace.ram * 2, 0), schema=V2)
        self.assertNotEqual(other, self.server_pin)
        self.assertNotEqual(self.server_pin, digest(self.versions))
        with patch.object(claim, "_operator_lease", self.live):
            self.refused(server_versions_sha256=None)
            self.refused(server_versions_sha256=other)
            altered = replace(self.plan, versions_sha256=other)
            self.refused(plan=altered, approved_plan_sha256=altered.sha256)
            self.refused(plan=altered, approved_plan_sha256=altered.sha256, server_versions_sha256=other)

        def wrong_live(**kwargs):
            with self.live(**kwargs) as evidence:
                return nullcontext(replace(evidence, **change))

        with patch.object(claim, "_operator_lease", wrong_live):
            raw = digest(self.versions)
            change = dict(server_versions_sha256=raw)
            altered = replace(self.plan, versions_sha256=raw)
            self.refused(plan=altered, approved_plan_sha256=altered.sha256, server_versions_sha256=raw)
            for key in self.versions:
                with self.subTest(field=key):
                    change = dict(observed_versions=self.versions | {key: digest("different")})
                    self.refused()
            change = dict(observed_versions={})
            self.refused()
        with patch.object(claim, "_operator_lease", self.live):
            self.assertEqual(self.attempt(), self.receipt())

    def test_prepare_collisions_rejected_before_lease(self):
        job = self.fx.db.execute("SELECT job FROM pod_preparation_batches LIMIT 1").fetchone()[0]
        spec = self.fx.campaign.requests[0]
        with patch.object(claim, "_operator_lease", side_effect=self.live) as gate:
            for reserved in (job, spec.plan.session_id, spec.challenge.nonce):
                self.refused(operator_request_id=reserved)
                plan = replace(self.plan, session_id=reserved)
                self.refused(plan=plan, approved_plan_sha256=plan.sha256)
            gate.assert_not_called()

    def test_lease_cannot_suppress_failure_into_success(self):
        suppressed = []

        @contextmanager
        def suppress_failure(**kwargs):
            with self.live(**kwargs) as evidence:
                try:
                    yield evidence
                except OSError:
                    suppressed.append(True)

        with patch.object(claim, "_operator_lease", suppress_failure), \
                patch.object(data, "reveal_identities", side_effect=OSError("write failed")):
            self.refused()
        self.assertEqual(suppressed, [True])
        with patch.object(claim, "_operator_lease", self.live):
            self.assertEqual(self.attempt(), self.receipt())

    def test_permission_pins_plan_and_writer_recheck(self):
        with patch.object(claim, "_operator_lease", self.live):
            self.refused(permission=None)
            self.refused(access=replace(self.fx.access, surface="search"))
            self.refused(pins=replace(self.options["pins"], permission_sha256=digest("other")))
            self.refused(approved_plan_sha256=digest("other"))
            self.refused(operator_request_id=True)
            for change in (dict(role="search", partition="search"),
                           dict(inputs=self.plan.inputs[::-1]),
                           dict(inputs=self.plan.inputs[:1], ends=(1,)),
                           dict(profiles_sha256=digest("other")), dict(versions_sha256=digest("other")),
                           dict(split_sha256=digest("other")), dict(vocabulary_sha256=digest("other"))):
                plan = replace(self.plan, **change)
                self.refused(plan=plan, approved_plan_sha256=plan.sha256)
            with self.catalog.open(write=True) as db:
                db.execute("UPDATE optimizer_attempts SET status='running'")
            self.refused()

    def test_all_encodings_and_labels_checked_and_stable_until_commit(self):
        with patch.object(claim, "_operator_lease", self.live):
            self.refused(paths={k: v for k, v in self.paths.items() if k != self.alias})
            label = self.paths[self.alias][1]
            saved_label = label.read_bytes()
            for path in self.paths[self.alias]:
                original = path.read_bytes()
                path.write_bytes(bytes(len(original)))
                self.refused()
                path.write_bytes(original)
            reveal = data.reveal_identities
            visible = []

            def change_after_hash(*args, **kwargs):
                reveal(*args, **kwargs)
                with self.catalog.open() as reader:
                    visible.append(reader.execute(
                        "SELECT 1 FROM optimizer_split_reveals UNION ALL SELECT 1 FROM optimizer_revealed"
                    ).fetchone())
                label.write_bytes(b"changed")

            with patch.object(data, "reveal_identities", change_after_hash):
                self.refused()
            self.assertEqual(visible, [None])
            label.write_bytes(saved_label)
            result = self.attempt()
            self.assertEqual(result, self.receipt())

    def test_partial_identity_write_rolls_back(self):
        with self.catalog.open(write=True) as db:
            db.execute("""CREATE TRIGGER skip_label BEFORE INSERT ON optimizer_revealed
                          WHEN NEW.kind='label' BEGIN SELECT RAISE(IGNORE); END""")
        with patch.object(claim, "_operator_lease", self.live):
            self.refused()

    def test_lost_ack_and_second_request_never_reissue(self):
        @contextmanager
        def lose_ack(**kwargs):
            with self.live(**kwargs) as evidence:
                yield evidence
            raise OSError("lost ACK after commit")

        with patch.object(claim, "_operator_lease", lose_ack), self.assertRaises(data.AccessDenied):
            self.attempt()
        saved = self.receipt()
        with patch.object(claim, "_operator_lease", side_effect=self.live) as gate:
            for request_id in ("b" * 32, "c" * 32):
                with self.assertRaises(data.AccessDenied):
                    self.attempt(operator_request_id=request_id)
            gate.assert_not_called()
        self.assertEqual(self.receipt(), saved)

    def test_concurrent_writers_only_one_receipt(self):
        start = Barrier(2)

        def compete(_):
            start.wait(timeout=10)
            try:
                return self.attempt()
            except data.AccessDenied:
                return None

        with patch.object(claim, "_operator_lease", self.live), ThreadPoolExecutor(2) as pool:
            results = list(pool.map(compete, range(2)))
        self.assertCountEqual(results, [None, self.receipt()])

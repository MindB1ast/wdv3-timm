import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from audit.test_optimizer_store import plan, versions
from manager import optimizer_data as data
from manager.catalog import Catalog
from manager.optimizer_store import OptimizerStore


def png(color, note=None):
    with Image.new("RGB", (4, 3), (color, 0, 0)) as image, BytesIO() as raw:
        info = PngImagePlugin.PngInfo()
        if note is not None:
            info.add_text("comment", note)
        image.save(raw, format="PNG", pnginfo=info)
        return raw.getvalue()


class OptimizerDataTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.catalog = Catalog(Path(work.name))
        self.data = data.OptimizerData(self.catalog)
        self.store = OptimizerStore(self.catalog)
        self.images = {}
        self.labels = {}
        self.pilot = [png(color) for color in range(4)]
        pilot_hashes = frozenset(sha256(raw).hexdigest() for raw in self.pilot)
        self.enterContext(patch.object(data, "REVEALED_PILOT_IMAGE_SHA256", pilot_hashes))

    def frame(self, name, color, *, group=None, encoded=None, label=None):
        raw = png(color, encoded)
        self.images[name] = raw
        self.labels[name] = label
        return {
            "id": name, "image_sha256": sha256(raw).hexdigest(),
            "group": group, "label_status": "none" if label is None else "verified",
            "label_sha256": None if label is None else sha256(label).hexdigest(),
        }

    def snapshot(self, *frames):
        return {
            "schema_version": 1, "name": "closed-name",
            "metadata": {"freeform": {"unexpected": "image/private.png"}},
            "frames": frames,
        }

    def seal(self, *frames):
        return self.data.seal_split(self.snapshot(*frames), load_image=self.images.__getitem__)

    def open(self, split_id):
        with self.catalog.open(True) as db:
            row = db.execute("SELECT run FROM optimizer_evaluation_finals WHERE split=?", (split_id,)).fetchone()
            if row is None:
                # Set up a real pinned candidate before testing the low-level claim.
                from manager import optimizer_store as store
                from manager.optimizer_evaluation import _pin

                candidate_plan = plan()
                candidate_plan["snapshot"] = data.search_snapshot(db, split_id)
                run_id = store.create_run(db, candidate_plan, split_id=split_id, versions=versions())["id"]
                reservation = store.reserve_attempt(db, run_id, candidate_plan["hypothesis"]["changes"])
                attempt_id = reservation["attempt"]["id"]
                store.update_attempt(db, attempt_id, state="completed")
                _pin(db, data.AccessContext("evaluation", split_id, run_id), attempt_id)
            else:
                run_id = row["run"]
            return data._claim_closed_snapshot(
                db, data.AccessContext("evaluation", split_id, run_id),
                load_image=self.images.__getitem__, load_label=self.labels.__getitem__,
            )

    def members(self, split_id):
        with self.catalog.open() as db:
            return {row["frame_id"]: row["part"] for row in db.execute(
                "SELECT frame_id,part FROM optimizer_split_frames WHERE split=?", (split_id,)
            )}

    def test_pilot_bootstrap_and_reencoded_pixels_are_analysis_only(self):
        pilot = [self.frame(f"renamed/{color}", color, encoded="new metadata") for color in range(4)]
        one = self.frame("one", 10)
        two = self.frame("two", 11)
        with self.assertRaises(data.SplitError):
            self.seal(one, two)
        with self.assertRaises(data.SplitError):
            self.data.register_pilot_pixels(self.pilot[:-1])
        self.data.register_pilot_pixels(self.pilot)
        split_id = self.seal(*pilot, one, two)
        self.assertTrue(all(self.members(split_id)[frame["id"]] == "analysis" for frame in pilot))
        analysis = self.data.safe_split_view(data.AccessContext("analysis", split_id))
        search = self.data.safe_split_view(data.AccessContext("search", split_id))
        self.assertEqual(len(analysis["frames"]), 4)
        self.assertEqual(len(search["frames"]), 1)

    def test_transitive_grouping_deduplicates_pixels_and_rejects_substitution(self):
        self.data.register_pilot_pixels(self.pilot)
        a = self.frame("a", 10, group="scene")
        b = self.frame("b", 11, group="scene")
        copy = self.frame("copy", 11, group="other-scene", encoded="different file")
        other = self.frame("other", 12, group="other-scene")
        independent = self.frame("independent", 13)
        raw = self.snapshot(a, b, copy, other, independent)
        with self.catalog.open() as db:
            _, assignments = data.plan_split(db, raw, load_image=self.images.__getitem__)
            self.assertIn({"a", "b", "copy", "other"}, [
                {frame["id"] for frame in members} for _, _, members in assignments
            ])
        with self.assertRaises(data.SplitError):
            self.seal(a, b, dict(copy, pixel_sha256="a" * 64), other, independent)
        with self.assertRaises(data.SplitError):
            self.seal(a, b, dict(copy, label_status="verified", label_sha256="a" * 64), independent)
        split_id = self.seal(a, b, copy, other, independent)
        closed = self.open(split_id)
        search = self.data.safe_split_view(data.AccessContext("api", split_id))
        self.assertEqual(len(closed["frames"]) + len(search["frames"]), 4)

    def test_seal_and_reveal_are_immutable_and_follow_aliases_across_runs(self):
        self.data.register_pilot_pixels(self.pilot)
        left = self.frame("left", 10, group="left-group", label=b"left label")
        right = self.frame("right", 11, group="right-group", label=b"right label")
        split_id = self.seal(left, right)
        closed = next(name for name, part in self.members(split_id).items() if part == "closed")
        frame = left if closed == "left" else right
        alias = self.frame("alias", 15, group=frame["group"])
        one = self.frame("one", 16)
        two = self.frame("two", 17)
        with self.assertRaises(data.SplitError):
            self.seal(alias, one, two)
        with self.catalog.open() as db:
            (secret,) = db.execute("SELECT closed_snapshot FROM optimizer_splits").fetchone()
        with self.assertRaises(ValueError):
            self.store.snapshot(secret)
        for sql, args in (
            ("UPDATE optimizer_snapshots SET body='{}' WHERE digest=?", (secret,)),
            ("INSERT OR REPLACE INTO optimizer_snapshots(digest,body) VALUES(?,'{}')", (secret,)),
            ("DELETE FROM optimizer_split_frames WHERE split=?", (split_id,)),
            ("""INSERT INTO optimizer_split_frames
                SELECT split,'new','additional',group_key,part,image_sha256,label_sha256,frame_body
                FROM optimizer_split_frames WHERE split=? LIMIT 1""", (split_id,)),
        ):
            with self.assertRaises(sqlite3.IntegrityError), self.catalog.open(True) as db:
                db.execute(sql, args)
        original_label = self.labels[closed]
        self.labels[closed] = b"changed label"
        with self.assertRaises(data.SplitError):
            self.open(split_id)
        self.labels[closed] = original_label

        def claim():
            try:
                return self.open(split_id)
            except data.AccessDenied:
                return None

        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda _: claim(), range(2)))
        self.assertEqual(sum(body is not None for body in results), 1)
        split2 = self.seal(alias, one, two)
        self.assertEqual(self.members(split2)["alias"], "analysis")
        self.assertEqual(self.members(split_id)[closed], "closed")

    def test_api_memory_and_queue_only_use_authorized_handles_and_run(self):
        self.data.register_pilot_pixels(self.pilot)
        frames = [self.frame("private/one", 10), self.frame("private/two", 11)]
        split_id = self.seal(*frames)
        api = data.AccessContext("api", split_id)
        with self.catalog.open() as db:
            search = data.search_snapshot(db, split_id)
            row = db.execute(
                "SELECT frame_id, ref FROM optimizer_split_frames WHERE part='closed'"
            ).fetchone()
            closed_id, private_ref = row
            visible_ref = data.safe_split_view(db, api)["frames"][0]["ref"]
            self.assertEqual(
                data.guard_api_params(db, api, {"frame_ref": visible_ref}), {"frame_ref": visible_ref}
            )
            for params in (
                {"frame_ref": private_ref}, {"frame_ref": closed_id}, {"frame_ref": []},
                {"frame_ref": visible_ref, "purpose": "evaluation"},
                {"metadata": {"some_key": "do not leak"}},
            ):
                with self.assertRaises(data.AccessDenied):
                    data.guard_api_params(db, api, params)
        candidate_plan = plan()
        with self.assertRaises(ValueError):
            self.store.create_run(candidate_plan, split_id=split_id, versions=versions())
        with self.assertRaises(data.AccessDenied):
            self.store.create_run(candidate_plan)
        candidate_plan["snapshot"] = search
        run = self.store.create_run(candidate_plan, split_id=split_id, versions=versions())
        queue = data.AccessContext("queue", split_id, run["id"])
        memory = data.AccessContext("memory", split_id, run["id"])
        candidate = {"changes": [{"op": "set_full_threshold", "category": "general", "value": 0.4}]}
        for payload in (
            candidate | {"versions": versions()},
            candidate | {"run_id": run["id"]},
            candidate | {"split_id": split_id},
            {"changes": [{"op": "set_sam_query", "detector": "ribbon_sam", "prompt": private_ref}]},
            {"changes": [{"op": "set_sam_query", "detector": "ribbon_sam", "prompt": "file:///x"}]},
        ):
            with self.assertRaises(data.AccessDenied):
                self.data.reserve_search_attempt(queue, payload)
        with self.assertRaises(data.AccessDenied):
            self.data.reserve_search_attempt(data.AccessContext("queue", "0" * 32, run["id"]), candidate)
        self.assertEqual(self.data.reserve_search_attempt(queue, candidate), {
            "state": "reserved", "reused": False, "requires_reconciliation": False,
        })
        self.assertTrue(self.data.reserve_search_attempt(queue, candidate)["requires_reconciliation"])
        with self.catalog.open() as db:
            data.verify_search_input(db, queue, load_image=self.images.__getitem__)
            with self.assertRaises(data.SplitError):
                data.verify_search_input(db, queue, load_image=lambda _: png(99))
        attempt = self.store.attempts(run["id"])[0]
        self.store.update_attempt(
            attempt["id"], state="completed", outcome=closed_id,
            result={"arbitrary": [private_ref, "https://example.test/secret", 123456]},
        )
        with self.catalog.open() as db:
            view = data.project_memory(db, memory)
            self.assertEqual(view["attempt_counts"]["completed"], 1)
            self.assertEqual(set(view), {"attempt_counts"})
            with self.assertRaises(data.AccessDenied):
                data.guard_memory_params(db, memory, {"frame_ref": private_ref})
            with self.assertRaises(data.AccessDenied):
                data._claim_closed_snapshot(db, api, load_image=self.images.__getitem__)
            with self.assertRaises(data.AccessDenied):
                data._claim_closed_snapshot(
                    db, {"surface": "evaluation", "split_id": split_id},
                    load_image=self.images.__getitem__,
                )
        self.data.reveal_identities(
            [("pixel", search["frames"][0]["pixel_sha256"])], source="fixture", reason="reviewed"
        )
        with self.assertRaises(data.AccessDenied):
            self.data.reserve_search_attempt(queue, candidate)
        with self.assertRaises(data.AccessDenied), self.catalog.open() as db:
            data.project_memory(db, memory)

    def test_legacy_search_cannot_be_chosen_for_closed_under_new_encoding(self):
        self.data.register_pilot_pixels(self.pilot)
        old = self.frame("old", 10)
        candidate_plan = plan()
        candidate_plan["snapshot"] = self.snapshot(old)
        self.store.create_run(candidate_plan, versions=versions())
        alias = self.frame("alias", 10, encoded="reencoded")
        independent = self.frame("new", 11)
        with self.assertRaises(data.SplitError):
            self.seal(alias, independent)
        self.data.register_legacy_pixels([self.images["old"]])
        split_id = self.seal(alias, independent)
        self.assertEqual(self.members(split_id), {"alias": "search", "new": "closed"})

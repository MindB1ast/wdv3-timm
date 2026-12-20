import unittest
import tempfile
import hashlib
from pathlib import Path
from unittest.mock import Mock, patch

from audit import danbooru_cohort as c


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for attr in ("HOME", "SOURCE", "TEMP", "ROOT"):
            self.enterContext(patch.object(c, attr, self.root))
        self.enterContext(patch.object(c, "api", side_effect=AssertionError("network disabled")))
        self.row = dict(id=1, uploader_id=c.USER, rating="g", is_deleted=False,
                        tag_string_general="x", created_at=c.now(), updated_at=c.now(),
                        parent_id=None, file_url="test", file_ext="png", md5="a"*32)
        self.inv = c.inventory([dict(post_id=i, updater_id=c.USER, version=i)
                                for i in [1, 2]], [self.row, dict(self.row, id=2)])

    def test_only_first_and_current(self):
        self.assertEqual(self.inv["edits_only"], [2])
        for edits, reason in [({}, "candidate"), (dict(rating="s"), "other_rating"),
                              (dict(is_deleted=True), "deleted"),
                              (dict(uploader_id=2), "other_uploader")]:
            result = c.reconcile(self.inv, [dict(self.row, **edits), dict(id=2, uploader_id=123)])
            self.assertTrue(result["complete"])
            self.assertEqual(result["reasons"], {1: reason})
            self.assertEqual(bool(result["changes"].get("rating")), "rating" in edits)

    def test_partial(self):
        for rows in [[], [dict(self.row, updated_at=None)], [dict(self.row, file_url=None)]]:
            self.assertFalse(c.reconcile(self.inv, rows)["complete"])

    def test_missing_first_with_edit_retained(self):
        for rows in [[self.row], [self.row, dict(id=2, uploader_id=c.USER)]]:
            self.assertFalse(c.reconcile(self.inv, rows)["complete"])
        with self.assertRaises(ValueError):
            c.inventory([dict(post_id=1, updater_id=c.USER, version=2)], [self.row],
                        [dict(post=1, user_first=True)])

    def test_local_prior_preserves_known_links_only(self):
        local = dict(source="local-shinobu", files=["a", "b"], rows=[])
        c.check_extra(local)
        link = dict(id=1, md5="a", parent_id=None)
        c.check_extra(dict(local, rows=[link]))
        for bad in [dict(local, source="unknown"), dict(local, files=["a"]),
                    dict(local, rows=[link, dict(link, md5="b")]),
                    dict(local, rows=[dict(link, md5="c")])]:
            with self.assertRaises(ValueError):
                c.check_extra(bad)

    def test_danbooru_coverage(self):
        local = dict(source="local-shinobu", files=["a", "b"], rows=[])
        history = {i: f"{i:032x}" for i in range(1, 13)}
        rows = [dict(self.row, id=i, md5=md5, at=c.now()) for i, md5 in history.items()]
        c.validate_links(rows, list(history), history, [], local)
        for altered in [rows[:-1], [dict(rows[0], parent_id=100), *rows[1:]],
                        [dict(rows[0], md5="b"*32), *rows[1:]]]:
            with self.assertRaises(ValueError):
                c.validate_links(altered, list(history), history, [], local)
        outside = rows + [dict(id=20, parent_id=21, md5="e"*32)]
        c.validate_links(outside, list(history), history, [dict(id=21, parent_id=None)], local)
        for ancestors in [[dict(id=21, parent_id=22)], [dict(id=21, parent_id=20)],
                          [dict(id=21, parent_id=None), dict(id=22, parent_id=None)]]:
            with self.assertRaises(ValueError):
                c.validate_links(outside, list(history), history, ancestors, local)

    def test_no_remote_lookup_for_local_files(self):
        with patch.object(c, "local_links", return_value=dict(source="local-shinobu",
                          files=["a","b"],rows=[])), patch.object(c,"api") as api, \
                patch.object(c,"historical_posts",return_value={}), self.assertRaises(ValueError):
            c.prior_links(None, [])
        api.assert_not_called()
        self.assertFalse(any(self.root.iterdir()))

    def test_conflicting_post_history(self):
        c.save(self.root / "reference.json", [{"post": i} for i in range(4)])
        (self.root / c.DOT).mkdir()
        c.save(self.root / c.DOT / "manifest.json", dict(accepted=[
            dict(post_id=i, md5=f"{i:032x}") for i in range(4, 12)]))
        rows = [dict(id=i, md5=f"{i:032x}") for i in range(12)]
        c.save(self.root / "posts.json", [dict(id=1, md5="a"*32), *rows])
        with self.assertRaises(ValueError):
            c.historical_posts()

    def test_receipt_requires_complete_matching_latest_attempt(self):
        rows = [dict(id=101, parent_id=None, md5="a"*32), dict(id=102, parent_id=101)]
        snapshot = self.root / "ancestors-v3.json"
        c.save(snapshot, dict(rows=rows))
        raw = snapshot.read_bytes()
        c.save(self.root / "inventory-api-v3.json", dict(current={}, previous=[]))
        for name in ("local_links", "historical_posts", "validate_links", "login"):
            self.enterContext(patch.object(c, name))
        self.enterContext(patch("builtins.print"))
        with patch.object(c, "api", return_value=rows) as api:
            c.repeat_parents()
            self.assertIn("only=id%2Cparent_id%2Cmd5", api.call_args.args[0])
        first = c.require_parent_receipt()
        for bad in [rows[:1], rows[:1]*2, [rows[0], dict(rows[1], parent_id=None)],
                    [dict(rows[0], md5=None), rows[1]]]:
            with patch.object(c, "api", return_value=bad), self.assertRaises(ValueError):
                c.repeat_parents()
            with self.assertRaises(ValueError):
                c.require_parent_receipt()
        self.assertTrue(c.read(first)["complete"])
        self.assertEqual(snapshot.read_bytes(), raw)

    def test_local_provenance_requires_both_manifests_and_copies(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(c, "TEMP", root))
        self.enterContext(patch.object(c, "ROOT", root))
        source = root / "Shinobu"
        source.mkdir()
        names = ["target.jpg", "reserve.jpg"]
        frames = []
        for name in names:
            (source / name).write_bytes(name.encode())
            frames.append(dict(id=name, image_sha256=hashlib.sha256(name.encode()).hexdigest()))
        for suffix in ("", "-bounded"):
            directory = root / ("wdv3-optimizer-pilot-20261218" + suffix)
            (directory / "frames").mkdir(parents=True)
            for name in names:
                (directory / "frames" / name).write_bytes(name.encode())
            c.save(directory / "inputs.json", dict(sources=[str(source / n) for n in names], frames=frames))
        self.assertEqual(len(c.local_links()["files"]), 2)
        (directory / "frames" / names[0]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            c.local_links()
        (directory / "inputs.json").unlink()
        with self.assertRaises(FileNotFoundError):
            c.local_links()

    def test_challenge_and_redirect(self):
        for code in (200, 302, 403):
            response = Mock(status=code)
            response.getheader.return_value = "text/html"
            with self.assertRaises(ValueError):
                c.decoded(response)
            response.read.assert_not_called()

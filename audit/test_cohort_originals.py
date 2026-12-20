import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from audit import cohort_originals as originals
from audit import cohort_seal
from manager import optimizer_data as data
from manager.catalog import Catalog


def png(n, compression=6):
    out = io.BytesIO()
    Image.new("RGB", (16, 16), (0, n, 0)).save(out, "PNG", compress_level=compression)
    return out.getvalue()


def post(n, raw):
    md5 = hashlib.md5(raw).hexdigest()
    url = f"https://cdn.donmai.us/original/{md5[:2]}/{md5[2:4]}/{md5}.png"
    return dict(id=n, file_ext="png", md5=md5, file_url=url, tag_string_general="bow")


class OriginalsTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for attr in ("HOME", "SOURCE", "TEMP", "ROOT"):
            self.enterContext(patch.object(originals.c, attr, self.dir))
        self.enterContext(patch.object(originals.c, "api", side_effect=AssertionError("network disabled")))
        self.enterContext(patch.object(originals, "memory", return_value=2**31))

    def test_restart_and_corruption(self):
        raw = png(1)
        p = post(1, raw)
        opener = Mock(return_value=raw)
        first = originals.acquire(p, self.dir, opener)
        self.assertEqual(originals.acquire(p, self.dir, opener), first)
        opener.assert_called_once()
        (self.dir / first["file_name"]).write_bytes(b"bad")
        self.assertEqual(originals.acquire(p, self.dir, opener), first)
        self.assertEqual(opener.call_count, 2)

    def test_html_md5_and_memory(self):
        for raw, reason in [(b"<html>", "html"), (png(2), "md5_mismatch")]:
            with self.assertRaises(originals.selection.SelectionError) as caught:
                originals.acquire(post(1, png(1)), self.dir, Mock(return_value=raw))
            self.assertEqual(caught.exception.reason, reason)
        originals.memory.return_value = 10
        opener = Mock()
        with self.assertRaises(originals.selection.SelectionError):
            originals.acquire(post(1, png(1)), self.dir, opener)
        opener.assert_not_called()

    def test_transitive_prior(self):
        a = originals.acquire(post(1, png(1)), self.dir, Mock(return_value=png(1)))
        b = originals.acquire(post(2, png(1, 0)), self.dir, Mock(return_value=png(1, 0)))
        self.assertNotEqual(a["md5"], b["md5"])
        rows = [dict(id=2, parent_id=9), dict(id=3, parent_id=9),
                dict(id=4, parent_id=3), dict(id=5), dict(id=6, md5=a["md5"])]
        self.assertEqual(originals.groups(rows, [], [a], [b]), {2:0, 3:0, 4:0, 5:5, 6:0})

    def test_incomplete_ancestor_isolation(self):
        rows = [dict(id=1, md5="a"), dict(id=2, md5="b", parent_id=3),
                dict(id=3, md5="c", parent_id=4), dict(id=4, parent_id=None)]
        _, excluded = originals.checked_components(rows, [], [], [], {1})
        self.assertEqual([r["post_id"] for r in excluded], [2, 3, 4])
        self.assertEqual(excluded[-1]["reason"], "missing_md5")
        for prior, old, late, eligible in [
                ([2], [], [], {1}), ([], [], [], {2}), ([], [dict(md5="b")], [], {1}),
                ([], [], [dict(post_id=i, pixel_sha256="p") for i in [1, 2]], {1}),
                ([], [dict(pixel_sha256="p")], [dict(post_id=2, pixel_sha256="p")], {1})]:
            with self.assertRaises(ValueError):
                originals.checked_components(rows, prior, old, late, eligible)

    def fixture(self, posts, previous=None):
        state = dict(complete=True, previous=previous or [],
                     reasons={str(p["id"]): "candidate" for p in posts},
                     current={str(p["id"]): p for p in posts})
        c = originals.c
        self.enterContext(patch.object(c, "ROOT", self.dir))
        self.enterContext(patch.object(originals, "prior", return_value=[]))
        self.enterContext(patch.object(cohort_seal, "prior", return_value=[]))
        self.enterContext(patch("builtins.print"))
        self.enterContext(patch.object(c, "historical_posts", return_value={}))
        self.enterContext(patch.object(c, "validate_links"))
        self.enterContext(patch.object(c, "SOURCE", self.dir / "originals"))
        c.save(self.dir / "ancestors-v3.json",
               dict(rows=[dict(id=i, md5=f"{i:032x}", parent_id=None) for i in previous or []]))
        c.save(self.dir / "prior-local-v3.json", dict(source="local-shinobu", files=["a", "b"], rows=[]))
        c.save(self.dir / "inventory-api-v3.json", state)
        self.enterContext(patch.object(originals.time, "sleep"))
        return state

    def test_incomplete_then_resume(self):
        self.fixture([post(i, png(i)) for i in (1, 2)])
        c = originals.c
        default = self.enterContext(patch.object(originals.selection, "_default_opener",
                                               side_effect=[png(1), b"<html>", png(2)]))
        with self.assertRaises(originals.selection.SelectionError):
            originals.collect()
        journal = self.dir / "collection-v2.json"
        self.assertFalse(c.read(journal)["complete"])
        self.assertEqual(c.read(journal)["reasons"]["2"], "html")
        originals.collect()
        self.assertTrue(c.read(journal)["complete"])
        self.assertEqual(len(c.read(journal)["entries"]), 2)
        self.assertEqual(default.call_count, 3)

    def test_offline_requires_pinned_size_or_real_original(self):
        p = post(1, png(1))
        state = self.fixture([p])
        c = originals.c
        with patch.object(originals, "fetch", side_effect=AssertionError):
            with self.assertRaises(originals.selection.SelectionError):
                originals.collect(offline=True)
            self.assertFalse(c.read(self.dir / "collection-v2.json")["complete"])
            evidence = dict(id=1, md5=p["md5"], file_size=originals.selection.MAX_FILE_BYTES+1)
            c.save(self.dir / "sizes-v3.json", dict(rows=[dict(evidence, md5="bad")]))
            with self.assertRaises(ValueError):
                originals.oversized(state)
            c.save(self.dir / "sizes-v3.json", dict(rows=[evidence]))
            originals.collect(offline=True)
            self.assertEqual(c.read(self.dir / "collection-v2.json")["reasons"], {"1":"too_large"})

    def test_typo_is_never_an_exclusion(self):
        p = post(1, png(1))
        p.update(file_ext="pgn", file_url=p["file_url"][:-3]+"pgn")
        state = self.fixture([p])
        fake = dict(complete=True, entries=[], prior=[], excluded_ancestors=[],
                    reasons={"1": "not_static"})
        with patch.object(originals, "fetch", side_effect=AssertionError):
            for operation in [lambda: originals.original_path(p, self.dir),
                              lambda: originals.oversized(state),
                              lambda: originals.collect(offline=True),
                              lambda: cohort_seal.build(state, fake, "a"*64)]:
                with self.assertRaises(originals.selection.SelectionError) as caught:
                    operation()
                self.assertEqual(caught.exception.reason, "unknown_format")
        self.assertFalse((self.dir / "collection-v2.json").exists())

    def test_video_extension_must_agree_with_original(self):
        p = post(1, png(1))
        p["file_ext"] = "mp4"
        with self.assertRaises(originals.selection.SelectionError) as caught:
            originals.video(p)
        self.assertEqual(caught.exception.reason, "bad_url")
        p["file_url"] = p["file_url"][:-3] + "mp4"
        self.assertTrue(originals.video(p))

    def test_repeated_interruptions_keep_tail(self):
        self.fixture([post(i, png(i)) for i in (1, 2, 3, 4)])
        path = self.dir / "collection-v2.json"
        with patch.object(originals, "fetch", side_effect=[png(1), png(2), png(3), b"<html>"]):
            with self.assertRaises(originals.selection.SelectionError):
                originals.collect()
        with patch.object(originals, "fetch", side_effect=AssertionError):
            for _ in range(2):
                with patch.object(originals, "validated", side_effect=[
                        originals.c.read(path)["entries"][0], OSError()]):
                    with self.assertRaises(OSError):
                        originals.collect()
                self.assertEqual(len(originals.c.read(path)["entries"]), 3)
                self.assertFalse(originals.c.read(path)["complete"])
        with patch.object(originals, "fetch", return_value=png(4)) as get:
            originals.collect()
            get.assert_called_once()

    def test_low_memory_retries_same_original(self):
        self.fixture([post(i, png(i)) for i in (1, 2)])
        low = originals.selection.SelectionError("low_memory", "reserve")
        originals.memory.side_effect = [2**31, 2**31, low] + [2**31]*12
        with patch.object(originals, "fetch", side_effect=[png(1), png(2)]) as get:
            originals.collect()
            self.assertEqual(get.call_count, 2)
        journal = originals.c.read(self.dir / "collection-v2.json")
        self.assertTrue(journal["complete"])
        self.assertEqual([r["post_id"] for r in journal["entries"]], [1, 2])

    def test_linked_copy_and_contradiction(self):
        self.fixture([dict(post(1, png(1)), parent_id=9), post(2, png(1, 0))], [9])
        with patch.object(originals, "fetch", side_effect=[png(1), png(1, 0)]):
            originals.collect()
        report = originals.c.read(self.dir / "collection-v2.json")
        self.assertEqual(list(report["reasons"].values()), ["prior_group"]*2)
        report["reasons"]["1"] = "html"
        with self.assertRaises(ValueError):
            cohort_seal.build(originals.c.read(self.dir / "inventory-api-v3.json"), report, "a"*64)

    def test_jpeg_local_metadata_only_reencode(self):
        copies = []
        for i in [1, 2]:
            stream = io.BytesIO()
            Image.new("RGB", (12, 12), "blue").save(stream, "JPEG", comment=str(i).encode())
            raw = stream.getvalue()
            p = post(i, raw)
            p.update(file_ext="jpg", file_url=p["file_url"][:-3]+"jpg")
            (self.dir / f"{i}.jpg").write_bytes(raw)
            copies.append(originals.acquire(p, self.dir, originals.local_only))
        first, second = copies
        self.assertNotEqual(first["md5"], second["md5"])
        self.assertNotEqual(first["file_sha256"], second["file_sha256"])
        self.assertEqual(first["pixel_sha256"], second["pixel_sha256"])
        self.assertEqual(originals.groups([dict(id=2), dict(id=3, parent_id=2)],
                                          [], [first], [second]), {2: 0, 3: 0})

    def test_disagreeing_labels_drop_both(self):
        c = originals.c
        state = self.fixture([dict(post(i, png(1, i)), tag_string_general=str(i), at=c.now(),
                                   updated_at=c.now(), created_at="2020-01-01T00:00:00Z",
                                   uploader_id=c.USER, parent_id=None, is_deleted=False, rating="g")
                              for i in (1, 2)])
        with patch.object(originals, "fetch", side_effect=[png(1, 1), png(1, 2)]):
            originals.collect()
        report = c.read(self.dir / "collection-v2.json")
        snapshot, labels, reasons = cohort_seal.build(state, report, "a"*64)
        self.assertFalse(snapshot["frames"] or labels)
        self.assertEqual(set(reasons.values()), {"label_conflict"})
        report["entries"].pop()
        with self.assertRaises(ValueError):
            cohort_seal.build(state, report, "a"*64)

    def test_apng_exclusion_but_corruption_blocks(self):
        out = io.BytesIO()
        Image.new("RGB", (4, 4)).save(out, "PNG", save_all=True,
                                     append_images=[Image.new("RGB", (4, 4), "red")])
        raw = out.getvalue()
        self.fixture([post(1, raw), post(2, raw[:len(raw)//2])])
        with patch.object(originals, "fetch", side_effect=[raw, raw[:len(raw)//2]]):
            with self.assertRaises((OSError, ValueError, SyntaxError)):
                originals.collect()
        report = originals.c.read(self.dir / "collection-v2.json")
        self.assertFalse(report["complete"])
        self.assertEqual(report["reasons"]["1"], "not_static")

    def test_seal(self):
        raw = {f"{i}.png": png(i) for i in range(125)}
        frames = [dict(id=name, **data.image_identity(value), label_status="unverified",
                       label_sha256=hashlib.sha256(name.encode()).hexdigest(), group=name)
                  for name, value in raw.items()]
        pilot = [png(240)]
        with patch.object(data, "REVEALED_PILOT_IMAGE_SHA256",
                          {hashlib.sha256(pilot[0]).hexdigest()}):
            for n in (125, 50):
                catalog = Catalog(self.dir / str(n))
                snapshot = dict(schema_version=1, frames=frames[:n])
                _, result = cohort_seal.seal(catalog, pilot, snapshot, raw.__getitem__)
                self.assertEqual(result["preliminary"], n == 50)
                self.assertEqual(result["search"], n*4//5)

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from audit.dot_research_selection import (
    SelectionError,
    accept_downloaded,
    download_one,
    select_candidates,
)
from audit.test_optimizer_data import png
from manager import optimizer_data as data
from manager.catalog import Catalog
from manager.optimizer_data import image_identity


def post(pid, *, rating="g", ext="jpg", md5=None, deleted=False, tags="bow ribbon"):
    return {
        "id": pid, "rating": rating, "file_ext": ext, "is_deleted": deleted,
        "md5": md5 or hashlib.md5(f"post-{pid}".encode()).hexdigest(),
        "tag_string_general": tags,
        "file_url": f"https://cdn.donmai.us/original/aa/bb/post-{pid}.{ext}",
        "large_file_url": f"https://cdn.donmai.us/sample/aa/bb/post-{pid}.jpg",
    }


def fake_opener(files):
    calls = []

    def opener(url, timeout):
        calls.append(url)
        return files[url]

    opener.calls = calls
    return opener


class SelectionTests(unittest.TestCase):
    def test_criteria_and_reproducible_order(self):
        posts = [post(i) for i in range(1, 40)]
        posts += [
            post(100, rating="s"), post(101, ext="gif"), post(102, deleted=True),
            post(103, ext="webm"),
        ]
        first = select_candidates(posts, revealed_md5=set())
        second = select_candidates(list(reversed(posts)), revealed_md5=set())
        self.assertEqual(first["ranked_ids"], second["ranked_ids"])
        self.assertEqual(len(first["ranked_ids"]), 39)
        self.assertEqual(first["excluded_counts"]["rating_not_g"], 1)
        self.assertEqual(first["excluded_counts"]["not_static"], 2)
        self.assertEqual(first["excluded_counts"]["deleted"], 1)

    def test_md5_group_and_revealed_exclusion(self):
        shared = hashlib.md5(b"same").hexdigest()
        posts = [post(5, md5=shared), post(3, md5=shared), post(7)]
        revealed = {hashlib.md5(b"post-7").hexdigest()}
        result = select_candidates(posts, revealed_md5=revealed)
        self.assertEqual(result["duplicate_md5_groups"], 1)
        self.assertEqual(result["ranked_ids"], [3])
        self.assertEqual(result["excluded_counts"]["revealed_copy"], 1)

    def test_download_checks_md5_url_and_size(self):
        raw = png(3)
        good = post(11, md5=hashlib.md5(raw).hexdigest())
        with TemporaryDirectory() as tmp:
            entry = download_one(good, Path(tmp) / "11.png", opener=fake_opener({good["file_url"]: raw}))
            self.assertEqual(entry["post_id"], 11)
            self.assertEqual(entry["file_sha256"], hashlib.sha256(raw).hexdigest())
            with self.assertRaises(SelectionError) as ctx:
                download_one(good, Path(tmp) / "x.png", opener=fake_opener({good["file_url"]: b"other"}))
            self.assertEqual(ctx.exception.reason, "md5_mismatch")
            evil = post(12)
            evil["file_url"] = "http://cdn.donmai.us/original/aa/bb/post-12.jpg"
            with self.assertRaises(SelectionError) as ctx:
                download_one(evil, Path(tmp) / "y.jpg", opener=fake_opener({}))
            self.assertEqual(ctx.exception.reason, "bad_url")
            other_host = post(13)
            other_host["file_url"] = "https://example.com/original/aa/bb/post-13.jpg"
            with self.assertRaises(SelectionError):
                download_one(other_host, Path(tmp) / "z.jpg", opener=fake_opener({}))

    def test_low_memory_guard_stops_before_download(self):
        raw = png(4)
        good = post(21, md5=hashlib.md5(raw).hexdigest())
        opener = fake_opener({good["file_url"]: raw})
        with TemporaryDirectory() as tmp:
            with self.assertRaises(SelectionError) as ctx:
                download_one(
                    good, Path(tmp) / "21.png", opener=opener,
                    available_bytes=lambda: 100 * 1024 * 1024,
                )
            self.assertEqual(ctx.exception.reason, "low_memory")
            self.assertEqual(opener.calls, [])

    def test_accept_downloaded_pixel_unique(self):
        files = {}
        posts = []
        for i in range(10):
            raw = png(i + 20)
            p = post(30 + i, ext="png", md5=hashlib.md5(raw).hexdigest())
            p["file_url"] = f"https://cdn.donmai.us/original/aa/bb/post-{30 + i}.png"
            files[p["file_url"]] = raw
            posts.append(p)
        # duplicate pixel content under a different md5-tagged post is
        # impossible here (md5 must match bytes), so pixel dedup is covered
        # by constructing a second post whose bytes equal the first's:
        dup_raw = files[posts[0]["file_url"]]
        dup = post(99, ext="png", md5=hashlib.md5(dup_raw).hexdigest())
        dup["file_url"] = "https://cdn.donmai.us/original/aa/bb/post-99.png"
        files[dup["file_url"]] = dup_raw
        with TemporaryDirectory() as tmp:
            result = accept_downloaded(
                [dup] + posts, Path(tmp), revealed_pixels=set(),
                opener=fake_opener(files),
            )
            self.assertEqual(len(result["accepted"]), 8)
            pixels = [e["pixel_sha256"] for e in result["accepted"]]
            self.assertEqual(len(pixels), len(set(pixels)))

    def test_seal_split_excludes_revealed_as_analysis(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        catalog = Catalog(root / "manager")
        # revealed pilot identities (synthetic stand-ins registered the
        # same way the queue fixture does)
        with catalog.open(True) as db:
            db.executemany(
                "INSERT INTO optimizer_verified_pixels(image,pixel) VALUES(?,?)",
                [(image, image_identity(png(i))["pixel_sha256"])
                 for i, image in enumerate(sorted(data.REVEALED_PILOT_IMAGE_SHA256))],
            )
        frames = []
        raw_by_name = {}
        for color in range(40, 48):
            name = f"new-{color}.png"
            raw = png(color)
            raw_by_name[name] = raw
            frames.append(dict(id=name, image_sha256=hashlib.sha256(raw).hexdigest(),
                               label_status="unverified",
                               label_sha256=hashlib.sha256(f"bow ribbon {color}".encode()).hexdigest()))
        # one revealed frame included: must land in analysis, not search/closed
        revealed_raw = png(0)
        raw_by_name["revealed.png"] = revealed_raw
        frames.append(dict(
            id="revealed.png",
            image_sha256=sorted(data.REVEALED_PILOT_IMAGE_SHA256)[0],
            label_status="unverified",
            label_sha256=hashlib.sha256(b"bow ribbon").hexdigest(),
        ))
        # the revealed frame's bytes must hash to its registered image id:
        # synthetic png(0) sha may differ; instead register its identity too
        with catalog.open(True) as db:
            db.execute(
                "INSERT OR IGNORE INTO optimizer_verified_pixels(image,pixel) VALUES(?,?)",
                (hashlib.sha256(revealed_raw).hexdigest(), image_identity(revealed_raw)["pixel_sha256"]),
            )
        frames[-1]["image_sha256"] = hashlib.sha256(revealed_raw).hexdigest()
        split = data.OptimizerData(catalog).seal_split(
            dict(schema_version=1, frames=frames),
            load_image=lambda name: raw_by_name[name],
            closed_fraction=0.5, seed="dot-research-af-20261218-v1",
        )
        with catalog.open() as db:
            search = data.search_snapshot(db, split)
            closed = data._frames(db, split, "closed")
            analysis = data._frames(db, split, "analysis")
        self.assertEqual(len(search["frames"]), 4)
        self.assertEqual(len(closed), 4)
        self.assertEqual([f["id"] for f, _ref in analysis], ["revealed.png"])
        search_ids = {f["id"] for f in search["frames"]}
        self.assertNotIn("revealed.png", search_ids)

    def test_no_network_in_default_opener_redirect(self):
        from audit.dot_research_selection import _NoRedirect

        handler = _NoRedirect()
        with self.assertRaises(SelectionError):
            handler.redirect_request(None, None, 302, "Found", {}, "https://cdn.donmai.us/original/x.jpg")


if __name__ == "__main__":
    unittest.main(verbosity=2)

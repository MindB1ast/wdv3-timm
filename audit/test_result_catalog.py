"""Local result catalog regressions without inference."""
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from Scripts.artifact_store import ArtifactStore, StoreError, computation_key
from Scripts.result_catalog import ResultCatalog, ResultReader
from Scripts.result_package import ResultPackage
from audit.test_result_package import frame


class CatalogTests(unittest.TestCase):
    def test_find_versions_and_load_after_reopen(self):
        catalog = ResultCatalog(self.store)
        first, second, other = frame(), frame(), frame()
        second["settings"]["threshold"] = .9
        second["detectors"]["face"][0]["general"] = {}
        other["dataset_relative_path"] = "b/same.png"
        packages = [ResultPackage.from_results(f) for f in (first, second, other)]
        old, new, separate = [catalog.save(p, str(i))[0] for i, p in enumerate(packages)]
        catalog.save(packages[0], "repeat")
        reader = ResultReader(self.store.root)

        def ids(**options):
            return [r["snapshot_id"] for r in reader.find(**options)]

        self.assertEqual(ids(), [separate, new, old])
        self.assertEqual(ids(limit=1, offset=1), [new])
        self.assertEqual(ids(image="a/same.png"), [new, old])
        self.assertEqual(ids(image=packages[0].data()["images"][0]["image_key"], latest=True), [new])
        self.assertEqual(ids(source="face", tag="hair"), [separate, old])
        self.assertEqual(ids(source="face", tag="hair", latest=True), [separate])
        self.assertEqual(ids(source="box", tag="hair"), [])
        self.assertEqual(ids(tag="blue_hair"), [])
        self.assertEqual(ids(tag="blue_hair", kind="raw"), [separate, new, old])
        self.assertEqual(ids(source="box"), [separate, new, old])
        self.assertEqual(ids(tag="portrait"), [separate, new, old])
        for key, expected in zip((old, new, separate), packages, strict=True):
            self.assertEqual(reader.load(key), expected)
        with self.assertRaisesRegex(StoreError, "Unknown snapshot"):
            reader.load("0" * 64)
        with self.assertRaises(StoreError):
            reader.find(limit=0)

    def test_incomplete_json_does_not_invent_assets(self):
        catalog = ResultCatalog(self.store)
        package = ResultPackage.from_results_json(frame())
        key, = catalog.save(package, "legacy")
        self.assertEqual(catalog.find()[0]["masks"], 0)
        self.assertEqual(catalog.load(key), package)

    def test_bad_mask_and_broken_reference(self):
        catalog = ResultCatalog(self.store)
        package = ResultPackage.from_results(frame())
        key, = catalog.save(package, "save")
        digest = package.data()["images"][0]["regions"][0]["mask"]["sha256"]
        path = self.store.blob_path(digest)
        path.write_bytes(b"damaged")
        for message in ("Checksum mismatch", "Missing blob"):
            for read in (catalog.find, lambda: catalog.load(key)):
                with self.assertRaisesRegex(StoreError, message):
                    read()
            path.unlink(missing_ok=True)
        catalog.save(package, "save")
        self.assertEqual(catalog.load(key), package)
        with self.store.transaction() as db:
            db.execute("DELETE FROM result_assets WHERE digest=?", (digest,))
        with self.assertRaisesRegex(StoreError, "Broken result_assets"):
            catalog.load(key)

    def test_reader_never_initializes_database(self):
        missing = self.root / "nothing"
        with self.assertRaises(sqlite3.OperationalError):
            ResultReader(missing).find()
        self.assertFalse(missing.exists())
        with self.assertRaisesRegex(StoreError, "No saved result catalog"):
            ResultReader(self.store.root).find()

    def test_read_without_model_runtime_in_new_process(self):
        catalog = ResultCatalog(self.store)
        key, = catalog.save(ResultPackage.from_results(frame()), "fixture")
        subprocess.run([sys.executable, "-B", "-c", """
import sys
sys.modules['torch'] = None
from Scripts.result_catalog import ResultReader
from Scripts.result_files import export_package
import json
from pathlib import Path
reader = ResultReader(sys.argv[1])
assert reader.find()[0]['snapshot_id'] == sys.argv[2]
package = reader.load(sys.argv[2])
assert package.data()['images'][0]['regions'][1]['local']['general'] == {'hair': .7}
path = export_package(package, Path(sys.argv[1]).parent / 'portable', crops=True, preview=True)
manifest = json.loads(path.read_bytes())
assert manifest['snapshot_id'] == sys.argv[2]
for row in manifest['regions'][:2]:
    assert (path.parent / row['mask']['path']).read_bytes() == package.mask_png(0, row['region_key'])
""", str(self.store.root), key], check=True, timeout=30)

    def test_save_retry_conflict_shared_assets(self):
        catalog = ResultCatalog(self.store)
        first = ResultPackage.from_results(frame())
        second = frame()
        second["settings"]["threshold"] = .9
        other = ResultPackage.from_results(second)
        refs = catalog.save(first, "one")
        self.assertEqual(refs, catalog.save(first, "one"))
        with self.assertRaisesRegex(StoreError, "conflict"):
            catalog.save(other, "one")
        self.assertNotEqual(refs, catalog.save(other, "two"))
        self.assertEqual(refs, catalog.save(first, "another"))
        with self.store.transaction() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM result_snapshots").fetchone(), (2,))
            self.assertEqual(db.execute("SELECT count(*), count(DISTINCT digest) FROM result_assets").fetchone(),
                             (6, 3))
            self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())
            for payload, in db.execute("SELECT payload FROM result_snapshots"):
                self.assertNotIn("iVBOR", payload)
            self.assertEqual(db.execute("SELECT DISTINCT kind FROM result_tags WHERE tag='blue_hair'").fetchall(),
                             [("raw",)])

    def test_failure_after_indexing_rolls_back_whole_batch(self):
        catalog = ResultCatalog(self.store)
        other = frame()
        other["dataset_relative_path"] = "b/same.png"
        package = ResultPackage.from_results([frame(), other])
        with self.store.transaction() as db:
            db.execute("""CREATE TRIGGER reject_operation BEFORE INSERT ON operations
                          BEGIN SELECT RAISE(ABORT, 'simulated failure'); END""")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "simulated failure"):
            catalog.save(package, "batch")
        with self.store.transaction() as db:
            for table in ("operations", "result_images", "result_snapshots", "result_regions",
                          "result_tags", "result_assets"):
                self.assertEqual(db.execute(f"SELECT count(*) FROM {table}").fetchone(), (0,))
            db.execute("DROP TRIGGER reject_operation")
        self.assertEqual(len(set(catalog.save(package, "batch"))), 2)

    def test_parallel_writers(self):
        package = ResultPackage.from_results(frame())
        start = Barrier(2, timeout=15)
        def write(_):
            catalog = ResultCatalog(ArtifactStore(self.root))
            start.wait()
            return catalog.save(package, "shared")

        with ThreadPoolExecutor(max_workers=2) as pool:
            left, right = pool.map(write, range(2))
        self.assertEqual(left, right)
        with self.store.transaction() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM operations").fetchone(), (1,))
            self.assertEqual(db.execute("SELECT count(*) FROM result_snapshots").fetchone(), (1,))

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = ArtifactStore(self.root)

    def test_existing_cache_and_schema(self):
        key = computation_key("wd", {"image": "example"})
        ref = self.store.publish(self.store.claim(key), "wd", {"score": .7})
        ResultCatalog(self.store)
        reopened = ArtifactStore(self.root)
        ResultCatalog(reopened)
        self.assertEqual(self.store.store_id, reopened.store_id)
        self.assertEqual(reopened.lookup(key)["artifact_id"], ref)
        with reopened.transaction() as db:
            self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("INSERT INTO result_assets VALUES ('missing', NULL, 'image', 'x')")
            indexes = {r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE type='index'")}
            self.assertTrue({"result_versions", "result_sources", "result_tag_lookup"} <= indexes)

    def test_future_catalog_refused_before_any_repair(self):
        with self.store.transaction() as db:
            db.execute("INSERT INTO metadata VALUES ('result_schema','99')")
            db.execute("DROP TABLE claims")
        before = self.store.db.read_bytes()
        marker = self.store.root / "store.json"
        marker.unlink()
        with self.assertRaisesRegex(StoreError, "result_schema"):
            ArtifactStore(self.root)
        with self.assertRaisesRegex(StoreError, "result_schema"):
            ResultCatalog(self.store)
        self.assertEqual(self.store.db.read_bytes(), before)
        self.assertFalse(marker.exists())

    def test_failed_migration_rolls_back(self):
        with self.store.transaction() as db:
            db.execute("CREATE TABLE result_tags (id INTEGER)")
        with self.assertRaises(sqlite3.OperationalError):
            ResultCatalog(self.store)
        with closing(sqlite3.connect(self.store.db)) as db:
            self.assertIsNone(db.execute("SELECT 1 FROM sqlite_schema WHERE name='result_images'").fetchone())
            self.assertIsNone(db.execute("SELECT 1 FROM metadata WHERE name='result_schema'").fetchone())

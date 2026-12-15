import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from PIL import Image

from manager.api import create_app
from manager.catalog import Catalog, revision
from manager.knowledge import Knowledge


class LibraryTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.cat = Catalog(self.root / "data")
        self.kb = Knowledge(self.cat)
        self.csv = self.root / "models/a/selected_tags.csv"
        self.csv.parent.mkdir(parents=True)
        self.csv.write_text(
            "tag_id,name,category,count,extra\n1,square_neckline,0,9,test\n2,general,9,10,x\n"
        )
        url = "http://localhost"
        self.c = TestClient(
            create_app(self.cat.data, self.root / "models"),
            base_url=url,
            headers={"origin": url},
        )

    def save(self, **fields):
        res = self.c.post("/api/library/cards", json=fields)
        self.assertEqual(res.status_code, 200, res.text)
        return res.json()

    def test_revision(self):
        tag = self.save(name="my pose", description="one")
        uid = tag["id"]
        second = self.save(**dict(tag, name="named pose", description="two"))
        self.assertEqual(second["former"], ["my_pose"])
        self.assertEqual(self.c.post("/api/library/cards", json=tag).status_code, 409)
        with Knowledge(self.cat).open() as db:
            from manager.knowledge import get

            self.assertEqual(get(db, uid, tag["version"])["description"], "one")
            db.execute("PRAGMA user_version=11")
        with self.assertRaises(ValueError):
            Knowledge(self.cat)

    def test_import(self):
        self.assertFalse(self.kb.import_csv("a", self.csv))
        self.kb.import_csv("b", self.csv)
        self.csv.write_text("tag_id,name,category,count\n1,wrong,99,2")
        self.assertTrue(self.kb.import_models(self.root / "models"))
        with self.kb.open() as db:
            models = self.kb.models(db)
            self.assertEqual(len(models["square_neckline"]), 2)
            self.assertEqual(models["general"][0]["category"], 9)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM heads").fetchone()[0], 0)

    def test_stats(self):
        folder = self.root / "pics"
        folder.mkdir()
        Image.new("RGB", (4, 3)).save(folder / "a.png")
        txt = folder / "a.txt"
        txt.write_text("dress, dress")
        self.cat.scan(self.cat.register(folder, False))
        self.assertEqual(self.kb.statistics()[1]["dress"], 1)
        with self.cat.open(True) as db:
            revision(
                db,
                1,
                {"tags": ["shirt"], "regions": {"a": {"tags": ["dress"]}}},
                "edit",
                1,
            )
        self.assertEqual(self.kb.statistics()[0]["dress"], 0)
        batch = self.c.post(
            "/api/batch", json={"items": {"1": 2}, "apply": True, "add": "dress"}
        ).json()
        self.assertEqual(self.kb.statistics()[0]["dress"], 1)
        self.c.post("/api/undo", params={"group": batch["batch"]})
        self.assertEqual(self.kb.statistics()[0]["dress"], 0)
        self.assertEqual(txt.read_text(), "dress, dress")

    def test_search(self):
        self.save(
            name="puffy short sleeves", aliases=["puff"], description="Сборки на плече"
        )
        self.save(name="sleeveless")
        self.save(name="sleeve")
        self.save(name="100%")

        def find(q, **args):
            return [r["name"] for r in self.kb.search(q, **args)["items"]]

        self.assertEqual(
            find("sleeve"), ["sleeve", "sleeveless", "puffy_short_sleeves"]
        )
        self.assertEqual(find("плече"), ["puffy_short_sleeves"])
        self.assertEqual(find("puff")[0], "puffy_short_sleeves")
        self.assertEqual(find("square neck"), ["square_neckline"])
        self.assertEqual(find("_", source="models"), ["square_neckline"])
        self.assertEqual(find("%"), ["100%"])
        self.assertEqual(find("absent"), [])
        self.assertEqual(find("sleeve", page=2, limit=1), ["sleeveless"])

    def test_graph(self):
        import sqlite3
        from unittest.mock import patch

        from manager.tag_context import context

        self.save(name="shirt", similar=["dress"], bases=["sleeveless_shirt"])
        self.save(name="dress")
        self.save(name="sleeveless_shirt", implies=["shirt"])
        rule = {
            "task": "distinguish",
            "text": "check hem",
            "tags": ["shirt", "dress"],
            "descendants": True,
        }
        first = self.c.post("/api/library/instructions", json=rule).json()
        area = {"image": 9, "region": "left"}
        old = context(self.kb, "sleeveless_shirt", "merge", area)
        self.assertEqual(old["status"], "found")
        self.assertEqual(old["area"], area)
        self.assertEqual([r["matched"] for r in old["instructions"]], [["shirt"]])
        self.assertNotIn("dress", old["paths"])
        self.assertEqual(context(self.kb, "shirt")["children"], ["sleeveless_shirt"])
        self.c.post("/api/library/instructions", json=dict(first, text="new"))
        self.assertEqual(
            context(self.kb, "sleeveless_shirt", "merge", area, at=old["at"]), old
        )
        self.assertEqual(context(self.kb, "shirt")["instructions"][0]["text"], "new")
        self.assertEqual(
            context(self.kb, "square_neckline", "definition")["status"], "no_match"
        )
        with patch.object(self.kb, "open", side_effect=sqlite3.OperationalError()):
            self.assertEqual(context(self.kb, "shirt")["status"], "error")

    def test_references(self):
        tag = self.save(name="hair")
        folder = self.root / "pics"
        folder.mkdir()
        image = folder / "a.png"
        Image.new("RGB", (4, 3)).save(image)
        self.cat.scan(self.cat.register(folder))
        with self.cat.open(True) as db:
            revision(
                db,
                1,
                {
                    "record": {"snapshot_id": "s"},
                    "regions": {"k": {"tags": [], "bbox": [0, 0, 1, 2]}},
                    "tags": [],
                },
                "WDV3",
            )
        url = "/api/library/cards/" + tag["id"] + "/examples"
        payload = {
            "image": 1,
            "version": 2,
            "region": "k",
            "positive": False,
            "tag_version": tag["version"],
        }
        self.assertEqual(
            self.c.post(url, json=dict(payload, version=1)).status_code, 409
        )
        added = self.c.post(url, json=payload).json()
        picture = f"{url}/{added['version']}/0"
        self.assertEqual(self.c.get(picture).status_code, 200)
        self.assertFalse(added["examples"][0]["positive"])
        Image.new("RGB", (4, 3), "yellow").save(image)
        self.assertEqual(self.c.get(picture).status_code, 409)

    def test_external(self):
        from unittest.mock import patch

        import httpx

        from manager import danbooru
        from manager.tag_context import context

        tag = self.save(
            name="my dress", wiki="dress", description="user", disabled=["clothes"]
        )
        uid = tag["id"]
        wiki = {"title": "dress", "body": "first", "id": 9}
        names = ["clothes", "outfit"]

        def fetch(path, params=None):
            if not params:
                return wiki
            if path == "/tag_implications.json" and "search[antecedent_name]" in params:
                return [
                    {
                        "antecedent_name": "dress",
                        "consequent_name": n,
                        "status": "active",
                    }
                    for n in names[params["page"] - 1 : params["page"]]
                ]
            return []

        with patch.object(danbooru, "LIMIT", 1):
            first = danbooru.sync(self.kb, uid, tag["version"], fetch)
            self.assertEqual(first["external"]["implies"], names)
            self.assertEqual(
                danbooru.sync(self.kb, uid, first["version"], fetch), first
            )
            result = context(self.kb, "my_dress")
            self.assertEqual(result["definition"], "user")
            self.assertEqual([p[0] for p in result["parents"]], ["outfit"])

            def partial(path, params=None):
                if params and params["page"] == 2:
                    raise httpx.ReadTimeout("incomplete")
                return fetch(path, params)

            with self.assertRaises(ValueError):
                danbooru.sync(self.kb, uid, first["version"], partial)
            self.assertEqual(context(self.kb, "my_dress"), result)
            names.clear()
            wiki = None
            second = danbooru.sync(self.kb, uid, first["version"], fetch)
            self.assertIsNone(second["external"]["body"])
            self.assertFalse(context(self.kb, "my_dress")["parents"])
            self.assertEqual(context(self.kb, "my_dress", at=result["at"]), result)

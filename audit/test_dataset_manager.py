import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from PIL import Image

from manager.api import create_app
from manager.catalog import Catalog, safe
from Scripts.artifact_store import ArtifactStore
from Scripts.result_catalog import ResultCatalog
from Scripts.result_files import export_package
from Scripts.result_package import ResultPackage


def example(folder, tag="blue_eyes"):
    path = folder / "01.jpg"
    with Image.open(path) as im:
        original = BytesIO()
        im.convert("RGB").save(original, "PNG")
        mask = BytesIO()
        Image.new("L", im.size, 255).save(mask, "PNG")
        return ResultPackage.from_results(
            {
                "image_path": path.name,
                "image_size": list(im.size),
                "image_png": original.getvalue(),
                "caption": "portrait",
                "detectors": {
                    "person": [
                        {
                            "region_uid": "p",
                            "bbox": [0, 0, 320, 280],
                            "general": {"person": 0.81},
                        }
                    ],
                    "face": [
                        {
                            "region_uid": "f",
                            "parent_region_uid": "p",
                            "bbox": [60, 65, 215, 220],
                            "mask_png": mask.getvalue(),
                            "general": {tag: 0.95},
                        }
                    ],
                },
            }
        )


class ManagerTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.data = self.root / "manager"
        url = "http://127.0.0.1:8765"
        self.client = TestClient(
            create_app(self.data), base_url=url, headers={"origin": url}
        )

    def test_local(self):
        self.assertTrue(self.client.get("/api/health").json()["ok"])
        self.assertEqual(
            self.client.get("/api/health", headers={"host": "example.org"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/api/roots", headers={"origin": "http://localhost:9000"}
            ).status_code,
            403,
        )

    def test_scan(self):
        folder = self.root / "pics"
        folder.mkdir()
        for name in ["a.jpg", "a.png", "b.png", "c.png"]:
            Image.new("RGB", (4, 3)).save(folder / name)
        (folder / "a.txt").write_text("chair")
        (folder / "cons.txt").touch()
        (folder / ".wdv3").mkdir()
        (folder / ".wdv3/x.png").touch()
        before = list(folder.rglob("*"))
        cat = Catalog(self.data)
        with self.assertRaises(ValueError):
            cat.register(self.root)
        with self.assertRaises(ValueError):
            safe(folder, "../x")
        rid = cat.register(folder)
        cat.scan(rid)
        Catalog(self.data).scan(rid)
        self.assertEqual(before, list(folder.rglob("*")))
        root = self.client.get("/api/roots").json()["roots"][0]
        self.assertEqual((root["count"], root["ro"], len(root["issues"])), (4, 1, 3))
        (folder / "c.png").unlink()
        Image.new("RGB", (2, 3)).save(folder / "b.png")
        cat.scan(rid)
        with cat.open() as db:
            self.assertEqual(
                tuple(
                    db.execute("SELECT count(*),sum(present) FROM images").fetchone()
                ),
                (5, 3),
            )
            self.assertEqual(
                db.execute("SELECT count(*) FROM versions").fetchone()[0], 5
            )
            db.execute("PRAGMA user_version=99")
        with self.assertRaises(ValueError):
            Catalog(self.data)

    def test_gallery(self):
        folder = self.root / "pics"
        folder.mkdir()
        for i in range(50):
            Image.new("RGB", (4, 3)).save(folder / f"{i:02}.png")
        (folder / "00.txt").write_text("school desk pile, chair")
        (folder / "01.txt").write_text("school desk pile")
        cat = Catalog(self.data)
        cat.scan(cat.register(folder))
        get = self.client.get
        self.assertEqual(get("/api/images?page=2").json()["items"][0]["path"], "48.png")
        self.assertEqual(get("/api/images?caption=no&root=1").json()["count"], 48)
        self.assertEqual(get("/api/images?q=desk").json()["count"], 0)
        self.assertEqual(
            get("/api/images?q=school_desk_pile%20-chair").json()["items"][0]["path"],
            "01.png",
        )
        self.assertEqual(get("/api/suggest?prefix=sch").json(), ["school_desk_pile"])
        self.assertEqual(
            get("/api/picture/1?thumb=true").headers["content-type"], "image/jpeg"
        )

    def test_region_export(self):
        folder = self.root / "source"
        folder.mkdir()
        original = folder / "01.jpg"
        Image.new("RGB", (480, 300)).save(original)
        pixels = original.read_bytes()
        cat = Catalog(self.data)
        cat.scan(cat.register(folder, False))
        post = self.client.post
        get = self.client.get
        package = export_package(example(folder), self.root)
        snapshot = post("/api/import/1", params={"path": str(package.parent)}).json()[0]
        before = get(f"/api/version/1?id={snapshot}").json()
        for parent in (1, snapshot):
            stamp = get("/api/history/1").json()["image"]["stamp"]
            ops = [{"name": "person", "bbox": [320, 0, 480, 280], "text": "solo"}]
            if parent == 1:
                ops.append({"name": "person", "bbox": [0, 0, 320, 280]})
            change = {
                "parent": parent,
                "stamp": stamp,
                "operations": ops,
                "reason": "coverage",
            }
            draft = (
                post("/api/regions/1", json=change).raise_for_status().json()["draft"]
            )
            state = get(f"/api/version/1?id={draft}").json()
            self.assertTrue(state["stale"])
            self.assertNotIn("solo", state["tags"])
            self.assertTrue(any("solo" in r["tags"] for r in state["regions"].values()))
            proposal = (
                post(
                    "/api/proposals/1",
                    json={
                        "parent": draft,
                        "stamp": stamp,
                        "text": "2girls, standing",
                        "reason": "full frame",
                    },
                )
                .raise_for_status()
                .json()
            )
            post(
                "/api/edit/1", json={"parent": proposal, "stamp": stamp}
            ).raise_for_status()
            out = self.root / str(parent)
            out.mkdir()
            stamp = get("/api/history/1").json()["image"]["stamp"]
            post(
                "/api/publish", json={"items": {"1": stamp}, "directory": str(out)}
            ).raise_for_status()
            self.assertEqual((out / "01.txt").read_text(), "2girls, standing")
        self.assertEqual(original.read_bytes(), pixels)
        self.assertFalse(original.with_suffix(".txt").exists())
        self.assertEqual(get(f"/api/version/1?id={snapshot}").json(), before)

    def test_history(self):
        folder = self.root / "pics"
        folder.mkdir()
        Image.new("RGB", (480, 300)).save(folder / "01.jpg")
        cat = Catalog(self.data)
        cat.scan(cat.register(folder, False))
        store = ArtifactStore(self.root)
        package = example(folder)
        ResultCatalog(store).save(package, "test")
        manifest = export_package(package, self.root)
        other = export_package(example(folder, "red_eyes"), self.root)
        record = json.loads(other.read_bytes())
        record.update(schema_version=2, unknown={"text": "test", "result": [1]})
        other.write_text(json.dumps(record))
        post = self.client.post
        get = self.client.get
        for path in (manifest.parent, store.root, other.parent):
            res = post("/api/import/1", params={"path": str(path)})
            self.assertEqual(res.status_code, 200, res.text)
        history = get("/api/history/1").json()
        self.assertEqual(len(history["versions"]), 3)
        state = get("/api/version/1?id=3").json()
        self.assertEqual(state["record"]["unknown"], record["unknown"])
        self.assertEqual(get("/api/images?q=blue_eyes&source=face").json()["count"], 1)
        self.assertEqual(
            get("/api/images?q=blue_eyes&source=person").json()["count"], 0
        )
        key = list(state["regions"])[1]
        edit = {"parent": 2, "stamp": 1, "scope": key, "text": "green eyes"}
        self.assertEqual(post("/api/edit/1", json=edit).status_code, 409)
        edit["parent"] = 3
        self.assertEqual(post("/api/edit/1", json=edit).json(), 4)
        self.assertTrue(get("/api/version/1?id=4").json()["stale"])
        self.assertEqual(
            post("/api/edit/1", json={"parent": 3, "stamp": 2, "text": "alt"}).json(), 5
        )
        self.assertEqual(post("/api/edit/1", json={"parent": 4, "stamp": 3}).json(), 6)
        with Catalog(self.data).open() as db:
            from manager.history import state_for

            self.assertEqual(
                state_for(db, 1, 6)["regions"][key]["tags"], ["green eyes"]
            )
            self.assertEqual(state_for(db, 1, 5)["tags"], ["alt"])
        record["image_digest"] = "abc"
        other.write_text(json.dumps(record))
        self.assertEqual(
            post("/api/import/1", params={"path": str(other.parent)}).status_code, 409
        )

    def test_agent_proposal(self):
        folder = self.root / "dataset"
        folder.mkdir()
        cat = Catalog(self.data)
        for name in ("01", "02"):
            Image.new("RGB", (480, 300)).save(folder / f"{name}.jpg")
        txt = folder / "01.txt"
        txt.write_text("portrait")
        cat.scan(cat.register(folder, False))
        post, get = self.client.post, self.client.get
        manifest = export_package(example(folder), self.root)
        parent = post("/api/import/1", params={"path": str(manifest.parent)}).json()[0]
        base = get(f"/api/version/1?id={parent}").json()
        scope = next(iter(base["regions"]))
        payload = {
            "parent": parent,
            "scope": scope,
            "stamp": 1,
            "text": "child",
            "reason": "test",
        }
        for patch in ({"stamp": 2}, {"scope": "bad"}, {"parent": 2}, {"reason": " "}):
            self.assertEqual(
                post("/api/proposals/1", json=payload | patch).status_code, 409
            )
        proposal = post("/api/proposals/1", json=payload).json()
        history = get("/api/history/1").json()
        self.assertEqual(len(history["versions"]), 3)
        self.assertEqual(history["image"]["head"], 1)
        self.assertEqual(history["image"]["stamp"], 1)
        draft = get(f"/api/version/1?id={proposal}").json()
        self.assertEqual(draft["agent_reason"], "test")
        self.assertTrue(draft["stale"])
        self.assertEqual(draft["regions"][scope]["tags"], ["child"])
        self.assertEqual(draft["tags"], base["tags"])
        self.assertEqual(get(f"/api/version/1?id={parent}").json(), base)
        self.assertEqual(txt.read_text(), "portrait")
        with cat.open(True) as db:
            db.execute("UPDATE roots SET ro=1")
        self.assertEqual(post("/api/proposals/1", json=payload).status_code, 409)

    def test_batch_and_files(self):
        from unittest.mock import patch

        folder = self.root / "dataset"
        folder.mkdir()
        for i in range(50):
            Image.new("RGB", (2, 3)).save(folder / f"{i:02}.png")
        cat = Catalog(self.data)
        cat.scan(cat.register(folder, False))
        post = self.client.post
        get = self.client.get
        payload = {"items": {"1": 1, "50": 1}, "add": "dress"}
        self.assertEqual(len(post("/api/batch", json=payload).json()["changes"]), 2)
        post("/api/edit/50", json={"parent": 50, "stamp": 1, "text": "shirt"})
        payload["apply"] = True
        self.assertEqual(post("/api/batch", json=payload).status_code, 409)
        self.assertEqual(get("/api/images?q=dress").json()["count"], 0)
        payload["items"]["50"] = 2
        group = post("/api/batch", json=payload).json()["batch"]
        self.assertEqual(get("/api/images?q=dress").json()["count"], 2)
        self.assertEqual(post("/api/undo", params={"group": group}).status_code, 200)
        self.assertEqual(get("/api/images?q=dress").json()["count"], 0)
        txt = folder / "49.txt"

        def publish(**opts):
            stamp = get("/api/history/50").json()["image"]["stamp"]
            return post("/api/publish", json={"items": {"50": stamp}, **opts}).json()[0]

        txt.write_text("external")
        conflict = publish()
        self.assertEqual(conflict["disk"], "external")
        publish(choice="local", expected=conflict["expected"])
        self.assertEqual(txt.read_text(), "shirt")
        with patch("manager.changes.os.replace", side_effect=OSError("write failed")):
            self.assertEqual(publish()["status"], "write failed")
        txt.unlink()
        self.assertIsNone(publish()["expected"])
        publish(choice="local")
        txt.write_text("new")
        publish(choice="disk", expected=publish()["expected"])
        out = self.root / "export"
        out.mkdir()
        publish(directory=str(out))
        self.assertEqual((out / "49.txt").read_text(), "new")
        self.assertIn("существует", publish(directory=str(out))["status"])
        cat.register(folder, True)
        self.assertEqual(publish()["status"], "Только чтение")

    def test_recovery(self):
        from manager.catalog import digest

        folder = self.root / "pics"
        folder.mkdir()
        Image.new("RGB", (4, 3)).save(folder / "x.png")
        cat = Catalog(self.data)
        cat.scan(cat.register(folder, False))
        txt = folder / "x.txt"
        txt.write_text("after")
        with cat.open(True) as db:
            db.execute(
                "INSERT INTO writes(image,version,target,after_hash,status) VALUES(1,1,?,?,'pending')",
                (str(txt), digest(txt)),
            )
        create_app(self.data)
        with cat.open() as db:
            self.assertEqual(
                db.execute("SELECT base FROM images").fetchone()[0], digest(txt)
            )
            self.assertEqual(
                db.execute("SELECT status FROM writes").fetchone()[0], "recovered"
            )

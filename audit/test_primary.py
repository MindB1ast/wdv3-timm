import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from audit.install_tagger import install
from manager.api import create_app
from manager.catalog import Catalog


class Primary(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.folder = root / "in"
        self.folder.mkdir()
        self.cat = Catalog(root / "data")
        url = "http://127.0.0.1:8765"
        self.client = TestClient(
            create_app(root / "data", root / "models"),
            base_url=url + "/api/",
            headers={"origin": url},
        )
        self.addCleanup(self.client.close)

    def post(self, path, /, **data):
        return self.client.post(path, json=data).raise_for_status().json()

    def test_setup(self):
        self.assertEqual(
            self.client.post("runs", json={"stage": "tag"}).status_code, 409
        )
        mid = install(self.client)
        self.assertEqual(install(self.client), mid)
        self.assertEqual(self.post("runs", stage="tag")["method"]["id"], mid)
        custom = self.post(
            "methods",
            name="WDV3 Tagger",
            stage="tag",
            parent=mid,
            procedure="custom",
            reason="test",
        )
        self.post(f"methods/{custom}/accept?expected={mid}")
        self.assertEqual(install(self.client), custom)
        self.assertEqual(len(self.client.get("methods").json()["versions"]), 2)

    def prepare(self, count=2, ro=False):
        install(self.client)
        for i in range(count):
            folder = self.folder / str(i)
            folder.mkdir()
            Image.new("RGB", (32, 32), "red").save(folder / "art.png")
        (self.folder / "0/art.txt").write_text("red background, original")
        self.cat.scan(self.cat.register(self.folder, ro))
        return self.post("runs", stage="tag")["run"]

    def test_select(self):
        run = self.prepare()
        args = {"run": run, "root": 1, "instruction": "check", "mode": "check"}
        self.assertEqual(
            self.client.post(
                "tag/selection", json=args | {"path": "art.png"}
            ).status_code,
            409,
        )
        item = self.post("tag/selection", **args, path="0/art.png")["next"]
        self.assertFalse(item["missing_txt"])
        self.assertEqual(
            self.client.post(
                f"proposals/{item['image']}",
                json={
                    "parent": item["version"],
                    "stamp": item["stamp"],
                    "run": run,
                    "text": "oops",
                    "reason": "test",
                },
            ).status_code,
            409,
        )
        self.assertIsNone(
            self.post(
                "tag/checkpoint",
                run=run,
                image=item["image"],
                version=item["version"],
                status="text",
                summary="review only",
            )["next"]
        )

    def test_read_only(self):
        run = self.prepare(ro=True)
        item = self.post(
            "tag/selection",
            run=run,
            root=1,
            image=2,
            mode="new",
            instruction="describe",
        )["next"]
        self.assertTrue(item["read_only"])
        self.post(
            "tag/checkpoint",
            run=run,
            image=2,
            version=item["version"],
            status="text",
            summary="chat only",
        )
        self.assertEqual(len(self.client.get("history/2").json()["versions"]), 1)

    def test_review_is_bound_to_the_actual_draft(self):
        run = self.prepare()
        item = self.post(
            "tag/selection",
            run=run,
            root=1,
            image=1,
            mode="extend",
            instruction="add missing details",
        )["next"]
        args = {"run": run, "stamp": item["stamp"], "reason": "observed"}
        draft = self.post(
            "proposals/1", **args, parent=item["head"], text="red background, original"
        )
        stage = "tag_description_review"
        mid = self.post(
            "methods", stage=stage, name="Direct", procedure="review", reason="test"
        )
        self.post(f"methods/{mid}/accept?expected=0")
        review = self.post("runs", stage=stage)["run"]
        look = self.post(
            "review/input", run=review, image=1, version=draft, scene="solid red"
        )
        report = self.post(
            "review/report",
            run=review,
            observation=look["observation"],
            task="direct-fixture",
            model="fixture",
            summary="missing detail",
            coverage=["whole frame"],
            findings=[
                {
                    "subject": "people",
                    "comment": "No people visible",
                    "issue": "missing",
                    "severity": "important",
                    "confidence": "high",
                }
            ],
        )
        corrected = self.post(
            "proposals/1",
            **args,
            parent=draft,
            text="red background, original, no humans",
        )
        saved = self.post(
            "tag/checkpoint",
            run=run,
            image=1,
            version=corrected,
            status="draft",
            summary="Verified no people, original tag retained",
            direct=report["attempt"],
        )
        entry = self.client.get("attempts", params={"event": saved["attempt"]}).json()[
            "items"
        ][0]
        self.assertIn(f"checked:{draft}", entry["evidence"])
        self.assertEqual(entry["version"], corrected)
        self.assertEqual(entry["verdict"], "pending")

    def test_changed_head(self):
        run = self.prepare()
        item = self.post(
            "tag/selection",
            run=run,
            root=1,
            image=1,
            mode="new",
            instruction="describe",
        )["next"]
        self.post("edit/1", parent=item["head"], stamp=item["stamp"], text="user edit")
        self.assertTrue(
            self.client.get("tag/progress/" + run).json()["next"]["conflict"]
        )
        response = self.client.post(
            "proposals/1",
            json={
                "parent": item["head"],
                "stamp": item["stamp"],
                "run": run,
                "text": "oops",
                "reason": "test",
            },
        )
        self.assertEqual(response.status_code, 409)

    def test_resume(self):
        run = self.prepare(53)
        state = self.post(
            "tag/selection",
            run=run,
            root=1,
            all_frames=True,
            mode="extend",
            instruction="extend",
            limit=50,
            missing_txt=True,
        )
        self.assertEqual(state["total"], 50)
        first = state["next"]
        url = f"proposals/{first['image']}"
        body = {
            "parent": first["version"],
            "stamp": first["stamp"],
            "text": "red",
            "reason": "test",
            "run": run,
        }
        draft = self.post(url, **body)
        self.assertEqual(self.client.post(url, json=body).status_code, 409)
        Image.new("RGB", (10, 10)).save(self.folder / "000.png")
        self.cat.scan(1)

        def resume():
            return self.client.get("tag/progress/" + run).raise_for_status().json()

        row = resume()["next"]
        self.assertTrue(row["unreported"])
        self.assertEqual(row["version"], draft)
        self.post(
            "tag/checkpoint",
            run=run,
            image=row["image"],
            version=draft,
            status="partial",
            summary="stop",
        )
        self.assertEqual(resume()["next"]["summary"], "stop")
        state = self.post(
            "tag/checkpoint",
            run=run,
            image=row["image"],
            version=draft,
            status="draft",
            summary="ok",
        )
        seen = {row["image"]}
        while state["next"]:
            row = state["next"]
            self.assertNotIn(row["image"], seen)
            self.assertNotEqual(row["path"], "000.png")
            seen.add(row["image"])
            state = self.post(
                "tag/checkpoint",
                run=run,
                image=row["image"],
                version=row["version"],
                status="text",
                summary="chat",
            )
        self.assertEqual(len(seen), 50)
        self.assertEqual(resume()["completed"], 50)

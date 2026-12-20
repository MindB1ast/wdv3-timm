import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from manager.api import create_app
from manager.catalog import Catalog, revision


class Direct(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        p = Path(work.name)
        folder = p / "frames"
        folder.mkdir()
        Image.new("RGB", (200, 100)).save(folder / "sample.png")
        cat = Catalog(p / "data")
        cat.scan(cat.register(folder, True))
        with cat.open(True) as db:
            self.version = revision(
                db,
                1,
                {
                    "tags": ["pants", "red cropped shirt", "blue cropped shirt"],
                    "regions": {
                        k: {
                            "tags": [color + " cropped shirt", "pants"],
                            "source": "person",
                            "bbox": box,
                        }
                        for k, color, box in [
                            ("A", "red", [0, 0, 120, 100]),
                            ("B", "blue", [90, 0, 200, 100]),
                        ]
                    },
                },
                "fixture",
                parent=1,
                activate=False,
            )
        url = "http://127.0.0.1:8765"
        self.c = TestClient(
            create_app(p / "data", p / "models"), base_url=url, headers={"origin": url}
        )
        self.post(
            "methods",
            {
                "stage": "tag_description_review",
                "name": "Direct",
                "procedure": "test",
                "reason": "test",
            },
        )
        self.post("methods/1/accept?expected=0", {})
        self.run = self.post("runs", {"stage": "tag_description_review"})["run"]
        self.look = {
            "run": self.run,
            "image": 1,
            "version": self.version,
            "scene": "two people",
        }

    def post(self, path, data, status=200):
        response = self.c.post("/api/" + path, json=data)
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def test_scopes(self):
        data = self.post("review/input", self.look)
        self.assertEqual(data["shared"], {"pants": ["A", "B"]})
        self.assertEqual(data["regions"]["A"]["tags"], ["red cropped shirt", "pants"])
        self.assertEqual(data["regions"]["B"]["tags"], ["blue cropped shirt", "pants"])
        detail = {
            "subject": "right",
            "regions": ["B"],
            "issue": "uncertain",
            "comment": "overlap",
            "severity": "detail",
            "confidence": "low",
        }
        major = detail | {
            "issue": "owner",
            "severity": "critical",
            "comment": "wrong owner",
        }
        quantity = detail | {
            "issue": "quantity",
            "regions": ["A", "B"],
            "comment": "two wearers",
        }
        report = {
            "run": self.run,
            "observation": data["observation"],
            "task": "t",
            "model": "test",
            "summary": "check",
            "coverage": ["A", "B", "scene"],
            "findings": [detail, quantity, major],
            "limitations": ["occluded"],
        }
        self.post(
            "review/report", report | {"findings": [detail | {"regions": ["C"]}]}, 409
        )
        self.post("review/report", report)
        item = self.c.get("/api/attempts").json()["items"][0]
        self.assertEqual(item["findings"], [major, detail, quantity])
        self.assertEqual(item["verdict"], "pending")
        self.assertEqual(self.c.get("/api/history/1").json()["image"]["head"], 1)

    @patch("manager.danbooru.request")
    def test_control_and_wiki(self, remote):
        trial = self.post(
            f"review/trial?image=1&version={self.version}&run={self.run}", ["shirt"]
        )
        self.post("review/input", self.look | {"version": 1, "trial": trial}, 409)
        data = self.post("review/input", self.look | {"trial": trial})
        self.assertEqual(data["tags"], ["shirt"])
        ref = {"run": self.run, "observation": data["observation"], "online": True}
        self.post("review/definition", ref | {"tag": "hat"}, 409)
        remote.assert_not_called()
        remote.return_value = {"title": "shirt", "body": "definition"}
        self.assertEqual(
            self.post("review/definition", ref | {"tag": "shirt"})["definition"],
            "definition",
        )
        self.assertIn("pants", self.post("review/input", self.look)["tags"])

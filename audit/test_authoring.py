import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from manager.api import create_app
from manager.authoring import Operation, apply
from manager.catalog import Catalog


class Geometry(unittest.TestCase):
    def edit(self, state, *ops):
        return apply(state, [Operation(**op) for op in ops], (100, 100), 7, "AI")[0]

    def test_instances(self):
        state = {"tags": []}
        bow = {"name": "bow", "bbox": [2, 4, 8, 10], "owner": "dress"}
        ids = self.edit(
            state,
            {"name": "dress", "alias": "dress", "bbox": [0, 0, 90, 90]},
            dict(bow, alias="a"),
            dict(bow, alias="b"),
        )
        self.assertEqual(len(set(ids.values())), 3)
        self.edit(state, {"name": "bow", "merge": [ids["a"], ids["b"]]})
        self.assertEqual(set(state["excluded"]), {ids["a"], ids["b"]})
        self.assertEqual(len(state["regions"]), 2)
        with self.assertRaises(ValueError):
            self.edit(state, {"key": ids["dress"], "exclude": True})

    def test_snapshot(self):
        old = {
            "region_key": "sam",
            "bbox": [0, 0, 30, 40],
            "mask": {"png": "raw"},
            "tags": ["eye"],
        }
        state = {"regions": {"sam": old.copy()}}
        self.edit(state, {"key": "sam", "bbox": [0, 0, 31, 40]})
        self.assertNotIn("mask", state["regions"]["sam"])
        self.assertEqual(state["regions"]["sam"]["geometry_basis"], 7)
        self.assertEqual(old["mask"]["png"], "raw")


class Api(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.folder = root / "images"
        self.folder.mkdir()
        for name in ("a", "b"):
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (1800, 70), "red").save(
                self.folder / f"{name}.png", exif=exif
            )
        self.cat = Catalog(root / "data")
        self.cat.scan(self.cat.register(self.folder, False))
        url = "http://127.0.0.1:8765"
        self.client = TestClient(
            create_app(root / "data", root / "models"),
            base_url=url,
            headers={"origin": url},
        )
        self.addCleanup(self.client.close)

    def draft(self, **kwargs):
        return self.client.post(
            "/api/regions/1",
            json={
                "parent": 1,
                "stamp": 1,
                "reason": "test",
                "operations": [{"name": "hat", "alias": "h", "bbox": [0, 0, 20, 10]}],
            }
            | kwargs,
        )

    def test_api(self):
        data = self.draft().raise_for_status().json()
        key = data["aliases"]["h"]
        for args in [
            {"parent": 2},
            {"stamp": 2},
            {"parent": data["draft"], "operations": [{"key": key, "owner": key}]},
            {
                "operations": [
                    {"name": "x", "bbox": [0, 0, 1, 1]},
                    {"name": "y", "bbox": [-1, 0, 2, 2]},
                ]
            },
        ]:
            self.assertEqual(self.draft(**args).status_code, 409)
        self.cat.register(self.folder, True)
        self.assertEqual(self.draft().status_code, 409)
        history = self.client.get("/api/history/1").json()
        self.assertEqual(history["image"]["head"], 1)
        self.assertEqual(len(history["versions"]), 2)

    def test_preview(self):
        data = self.draft().raise_for_status().json()
        url = f"/api/coverage/1?version={data['draft']}"
        full = self.client.get(url).raise_for_status()
        self.assertEqual(full.headers["X-Original"], "70,1800")
        self.assertAlmostEqual(
            float(full.headers["X-Scale"].split(",")[1]), 1536 / 1800
        )
        crop = self.client.get(
            url + "&padding=50&region=" + data["aliases"]["h"]
        ).raise_for_status()
        self.assertEqual(crop.headers["X-Window"], "0,0,40,20")

    def test_worker(self):
        data = self.draft().raise_for_status().json()
        key = data["aliases"]["h"]
        body = {
            "version": data["draft"],
            "stamp": 1,
            "items": [{"key": key, "padding": 10}],
        }
        url = "/api/region-wd/1"

        def start():
            return self.client.post(url, json=body)

        with patch(
            "manager.region_jobs.RegionJobs.profiles", return_value={"vit": False}
        ):
            self.assertEqual(start().status_code, 409)

        def finish(args, **kw):
            Path(args[-1]).write_text(
                json.dumps({"scores": [{}], "tags": [{"solo": 0.99}]})
            )
            return subprocess.CompletedProcess(args, 0)

        with (
            patch(
                "manager.region_jobs.RegionJobs.profiles", return_value={"vit": True}
            ),
            patch("manager.region_jobs.Thread") as thread,
        ):
            thread.side_effect = lambda target, args, daemon: type(
                "Inline", (), {"start": lambda self: target(*args)}
            )()
            with patch(
                "manager.region_jobs.subprocess.run",
                side_effect=subprocess.TimeoutExpired("wd", 240),
            ):
                job = start().raise_for_status().json()
                self.assertEqual(
                    self.client.get(url + "/" + job["id"]).json()["state"], "timeout"
                )
            later = self.draft(
                parent=data["draft"], operations=[{"key": key, "bbox": [1, 1, 25, 30]}]
            ).json()
            with patch("manager.region_jobs.subprocess.run", side_effect=finish):
                start().raise_for_status()
            rows = (
                self.client.get(url, params={"version": later["draft"]})
                .raise_for_status()
                .json()
            )
            self.assertTrue(next(r for r in rows if r["state"] == "ready")["stale"])
            self.assertEqual(
                self.client.get("/api/version/1", params={"id": later["draft"]}).json()[
                    "tags"
                ],
                [],
            )

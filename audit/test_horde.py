import base64
import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from manager.horde import LANDSCAPE, MODEL, Generation, Horde


class HordeTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.h = Horde(self.data)
        self.h.folder.mkdir()
        key = self.data / "key"
        key.write_text("test-only")
        (self.h.folder / "key.path").write_text(str(key), "utf8")
        self.request = Generation(prompt=LANDSCAPE, seed=5)

    def test_aspect(self):
        from manager.catalog import Catalog
        from manager.horde import resolution

        self.assertEqual(resolution(1920, 1080), (1344, 768))
        self.assertEqual(resolution(1080, 1920), (768, 1344))
        with self.assertRaises(ValueError):
            resolution(0, 0)
        folder = self.data / "frames"
        folder.mkdir()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (200, 300)).save(folder / "sample.jpg", exif=exif)
        cat = Catalog(self.data / "catalog")
        cat.scan(cat.register(folder, True))
        h = Horde(self.data, cat)
        with patch.object(h, "call", return_value={"id": str(uuid4())}) as call:
            job = h.submit(Generation(prompt=LANDSCAPE, seed=5, image=1))
            payload = call.call_args.args[2]
            self.assertEqual(job["resolution"]["source_size"], [300, 200])
            self.assertEqual(
                (payload["params"]["width"], payload["params"]["height"]), (1216, 832)
            )
            self.assertNotIn("image", payload)
            self.assertNotIn("source_size", payload["params"])

    def test_submit_resume_collect(self):
        remote = str(uuid4())
        with patch.object(httpx.Client, "request", autospec=True) as send:
            send.return_value = httpx.Response(
                202,
                json={"id": remote},
                request=httpx.Request("POST", "https://aihorde.net"),
            )
            job = self.h.submit(self.request)
            opts = send.call_args.kwargs
            self.assertEqual(opts["headers"]["apikey"], "test-only")
            self.assertFalse(opts["json"]["shared"])
            self.assertNotIn("source_image", opts["json"])
            self.assertNotIn("test-only", json.dumps(job))
            with self.assertRaises(ValueError):
                self.h.submit(self.request)
            send.assert_called_once()
        buf = BytesIO()
        params = job["request"]["params"]
        self.assertEqual((params["width"], params["height"]), (1024, 1024))
        Image.new("RGB", (1024, 1024), "red").save(buf, "WEBP")
        h = Horde(self.data)
        app = FastAPI(lifespan=h.lifespan)
        h.routes(app)
        with TestClient(app) as c, patch.object(h, "call") as call:
            call.side_effect = [
                {"done": True, "faulted": False},
                {
                    "generations": [
                        {
                            "model": MODEL,
                            "seed": "5",
                            "img": base64.b64encode(buf.getvalue()).decode(),
                        }
                    ]
                },
            ]
            h.tick()
            self.assertEqual(h.read(job["id"])["state"], "ready")
            self.assertEqual(call.call_args.args, ("GET", "status/" + remote))
            image = c.get("/api/horde/image", params={"job": job["id"]})
            self.assertEqual(Image.open(BytesIO(image.content)).format, "PNG")

    def test_reduced_result(self):
        buf = BytesIO()
        Image.new("RGB", (512, 512)).save(buf, "PNG")
        with patch.object(self.h, "call") as call:
            call.return_value = {"id": str(uuid4())}
            job = self.h.submit(self.request)
            call.return_value = {
                "generations": [{"img": base64.b64encode(buf.getvalue()).decode()}]
            }
            self.h.collect(job)
            self.assertEqual(job["state"], "failed")
            self.assertEqual(job["actual_size"], (512, 512))

    def test_cancel(self):
        app = FastAPI()
        self.h.routes(app)
        with TestClient(app) as c, patch.object(self.h, "call") as call:
            remote = str(uuid4())
            call.return_value = {"id": remote}
            job = self.h.submit(self.request)
            self.assertEqual(
                c.post("/api/horde/cancel", params={"job": job["id"]}).json()["state"],
                "cancelling",
            )
            self.h.tick()
            call.assert_called_with("DELETE", "status/" + remote)
            self.assertEqual(self.h.read(job["id"])["state"], "cancelled")

    def test_block_and_no_replay(self):
        with patch.object(
            self.h, "call", side_effect=httpx.ReadTimeout("secret")
        ) as call:
            with self.assertRaises(ValueError):
                self.h.submit(Generation(prompt="private", seed=0))
            call.assert_not_called()
            job = self.h.submit(self.request)
            self.h.tick()
            call.assert_called_once()
            self.assertEqual(job["state"], "submission_unknown")
            self.assertNotIn("secret", json.dumps(job))

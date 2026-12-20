"""Opt-in Manager → LocalServer smoke tests, using installed Full ViT files.

PowerShell, from the repository root with the full Python environment:
    $env:WDV3_TAG_MANAGER_LIVE = '1'
    python -B -m unittest -v audit.test_tag_manager_live

Select TagManagerLiveTest.test_paused_memory_cancel for startup only (no inference).
"""
import json
import os
import secrets
import unittest
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from manager.api import create_app
from manager.catalog import Catalog


URL = "http://127.0.0.1"
JOBS = "/api/tag-jobs"


@unittest.skipUnless(os.environ.get("WDV3_TAG_MANAGER_LIVE") == "1",
                     "set WDV3_TAG_MANAGER_LIVE=1 to launch a real LocalServer")
class TagManagerLiveTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        images = root / "images"
        images.mkdir()
        with Image.new("RGB", (128, 96), "white") as frame:
            ImageDraw.Draw(frame).ellipse((24, 8, 103, 87), fill="red")
            frame.save(images / "frame.png")
        self.txt = images / "frame.txt"
        self.txt.write_bytes(b"original_caption\n")
        self.catalog = Catalog(root / "data")
        self.catalog.scan(self.catalog.register(images))
        self.before = self.snapshot()
        image, _, stamp = self.before[0]
        self.body = dict(id=secrets.token_hex(16), mode="local", device="cpu",
                         profile="full-vit", items=[dict(id=image, stamp=stamp)])
        self.path = f"{JOBS}/{self.body['id']}"
        self.token = secrets.token_urlsafe(32)
        (self.catalog.data / "tag-operator.sha256").write_text(
            sha256(self.token.encode()).hexdigest(), encoding="ascii")

    def snapshot(self):
        with self.catalog.open() as db:
            row, = db.execute("SELECT id,head,stamp FROM images")
            tags = list(db.execute("SELECT source,region,tag FROM tags WHERE version=? ORDER BY rowid",
                                   (row["head"],)))
        return tuple(row), [tuple(tag) for tag in tags], self.txt.read_bytes()

    def configure(self, *, oversized=False):
        from audit import pod_local_profile as profile
        from wdv3_server.manifest import Memory

        wd = profile.MODELS / "taggers" / "wd-vit-tagger-v3"
        config = profile.build(wd, profile.MODELS / "yolo")
        local = config["profiles"][0]["local"]
        cpu = local["devices"]["cpu"]
        if oversized:
            import psutil

            # Declare a cost above physical RAM, never allocate it. V2 binds the cost.
            workspace = Memory(psutil.virtual_memory().total + cpu["workspace"]["ram"], 0)
            pin = profile._server_pin(Path(local["python"]), Path(local["wd_models"]), workspace)
            self.assertNotEqual(pin, cpu["versions_sha256"])
            cpu.update(workspace=asdict(workspace), versions_sha256=pin)
        profile.save(self.catalog.data, json.dumps(config), operator=False)

    def client(self):
        return TestClient(create_app(self.catalog.data), base_url=URL, headers={"Origin": URL})

    def login(self, client):
        self.assertEqual(client.get(JOBS).status_code, 403)
        reply = client.post("/api/tag-operator/session", data={"token": self.token},
                            follow_redirects=False)
        self.assertEqual(reply.status_code, 303)
        return client.get(JOBS).raise_for_status().json()

    def submit(self, client):
        overview = self.login(client)
        self.assertIsNone(overview["current"])
        self.assertEqual([p["id"] for p in overview["profiles"]], ["full-vit"])
        accepted = client.post(JOBS, json=self.body).raise_for_status().json()
        self.assertEqual(accepted["id"], self.body["id"])
        worker = client.app.state.tag_jobs.worker
        self.assertIsNotNone(worker, accepted)
        worker.join(600)
        if worker.is_alive():
            status = client.post(self.path + "/cancel").raise_for_status().json()
            worker.join(60)
            self.fail(f"LocalServer timeout; cancellation requested: {status['state']}")
        job = client.get(self.path).raise_for_status().json()
        self.assertEqual((job["mode"], job["device"], job["total"]), ("local", "cpu", 1))
        self.assertEqual(self.snapshot(), self.before)
        return job

    def check_history(self, saved):
        # A fresh app and operator session must recover the same job without dispatch.
        with self.client() as client:
            self.assertEqual(self.login(client)["current"], saved)
            self.assertEqual(client.get(self.path).raise_for_status().json(), saved)
            self.assertEqual(client.post(JOBS, json=self.body).raise_for_status().json(), saved)
            self.assertIsNone(client.app.state.tag_jobs.worker)
        self.assertEqual(self.snapshot(), self.before)

    def test_full_vit(self):
        self.configure()
        with self.client() as client:
            job = self.submit(client)
        self.check_history(job)
        self.assertEqual(job["state"], "completed",
                         f"Full ViT CPU: state={job['state']}; {job['detail']}")
        self.assertTrue(job["terminal"])
        self.assertEqual(job["completed"], 1)
        result, = job["results"]
        self.assertEqual(result["id"], self.body["items"][0]["id"])
        self.assertIsInstance(result["caption"], str)
        self.assertTrue(result["caption"].strip())
        self.assertNotIn(result["caption"].strip(), ("Подпись недоступна", "original_caption"))

    def test_paused_memory_cancel(self):
        from wdv3_server.contract import digest

        self.configure(oversized=True)
        with self.client() as client:
            job = self.submit(client)
            self.assertEqual(job["state"], "paused_memory", job)
            self.assertFalse(job["terminal"])
            self.assertEqual((job["completed"], job["results"]), (0, []))
            with self.catalog.open() as db:
                reason = db.execute("SELECT code FROM tag_job_pauses WHERE id=?", (job["id"],)).fetchone()
                self.assertEqual(reason["code"], "memory", "Expected child workspace refusal")
            work = self.catalog.data / "tag-execution" / digest(job["id"])
            self.assertTrue((work / "closed.json").is_file())
            self.assertFalse((work / "attempt.json").exists())
            self.assertFalse((work / "server").exists())
            self.assertEqual(client.post(JOBS, json=self.body).raise_for_status().json(), job)
            cancelled = client.post(self.path + "/cancel").raise_for_status().json()
            self.assertEqual(cancelled["state"], "cancelled")
            self.assertTrue(cancelled["terminal"])
            self.assertEqual((cancelled["completed"], cancelled["results"]), (0, []))
        self.check_history(cancelled)

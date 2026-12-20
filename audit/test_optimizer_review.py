import os
import json
import socket
import subprocess
import threading
import time
import unittest
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import uvicorn
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient
from PIL import Image
from starlette.routing import Mount

from audit import test_optimizer_memory as fixture
from audit.test_optimizer_store import plan, versions
from manager.api import create_app
from manager.optimizer_data import OptimizerData
from manager.optimizer_review import _rank

KEY = "temporary-review-fixture-operator-token"
AGENT = "temporary-review-fixture-agent-token"
ORIGIN = "http://127.0.0.1:8765"
PREFIX = "/api/optimizer-review"
ROOT = Path(__file__).resolve().parents[1]


def run_manager_browser(app, work, key, scenario="review"):
    manager = ROOT / "manager"
    dist = work / "dist"
    subprocess.run(["node", str(manager / "node_modules/vite/bin/vite.js"), "build",
                    "--outDir", str(dist)], check=True, cwd=manager, timeout=60)
    app.router.routes[:] = [route for route in app.router.routes
                            if not (isinstance(route, Mount) and route.path == "")]
    app.mount("/", StaticFiles(directory=dist, html=True))
    with socket.create_server(("127.0.0.1", 0)) as sock:
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, proxy_headers=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.05)
            if not server.started:
                raise RuntimeError("The isolated test Manager did not start")
            origin = f"http://127.0.0.1:{sock.getsockname()[1]}"
            subprocess.run(
                ["node", str(ROOT / "audit/optimizer_review_browser.mjs"),
                 os.environ["WDV3_REVIEW_BROWSER"], str(work), origin, key, scenario],
                check=True, timeout=70,
            )
        finally:
            server.should_exit = True
            thread.join(10)


class ReviewTest(unittest.TestCase):
    def setUp(self):
        setup = fixture.TrialTest("test_local_gain_in_regression_costs_and_independent_examples")
        self.addCleanup(setup.doCleanups)
        setup.setUp()
        self.fixture = setup
        setup.record()
        # A second recorded run selects the same evidence, without adding a
        # second question for the same owner/version/tag.
        setup.record(setup.attempt(0.43, ["bow"]))
        with setup.catalog.open(True) as db:
            db.execute("UPDATE images SET present=1 WHERE id=1")
        case = {"image": 1, "version": 1, "region": "ear", "tag": "bow"}
        head = setup.memory.feedback_history(setup.review, setup.ref, **case)["head"]
        setup.memory.record_user(setup.review, setup.ref, **case, event="reopen-ear",
                                 author="user", decision="unknown", previous=head)
        for model, decision in (("Model A", "yes"), ("Model B", "no")):
            setup.memory.import_model(setup.access, setup.ref, **case, event=model,
                                      model=model, model_version="v1", decision=decision)
        setup.memory.import_model(
            setup.access, setup.ref, image=1, version=1, region="ear2", tag="ribbon",
            event="region-2", model="Model A", model_version="v1", decision="no",
        )
        fixture_plan = plan()
        (setup.catalog.data / "optimizer-access.json").write_text(json.dumps({
            "schema_version": 1, "operator_token_sha256": sha256(KEY.encode()).hexdigest(),
            "grants": {"fixture": {
                "token_sha256": sha256(AGENT.encode()).hexdigest(), "split_id": setup.split,
                "versions": versions(), "profile_id": setup.store.run(setup.access.run_id)["profile_id"],
                **{key: fixture_plan[key] for key in ("hypothesis", "bounds", "metric", "budget")},
                "worker": {
                    "python": sys.executable, "dataset_root": str(setup.dataset),
                    "store_path": str(setup.catalog.data / "evidence"), "wd_models": {}, "attempt_seconds": 1,
                },
            }},
        }), encoding="utf-8")
        self.app = create_app(setup.catalog.data, models=setup.dataset.parent / "models")
        self.client = TestClient(self.app, base_url=ORIGIN, headers={"origin": ORIGIN})
        self.questions = f"{PREFIX}/{setup.split}/questions"

    def unlock(self):
        response = self.client.post("/api/optimizer/operator/session", data={"token": KEY},
                                    follow_redirects=False)
        self.assertEqual(response.status_code, 303, response.text)
        cookie = response.headers["set-cookie"]
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=strict", cookie)

    def test_priority_dedup_previews_and_answer_history(self):
        self.assertEqual(self.client.get(self.questions).status_code, 403)
        self.assertEqual(self.client.post(
            "/api/optimizer/operator/session", data={"token": AGENT}
        ).status_code, 403)
        self.unlock()
        page = self.client.get(self.questions).json()
        self.assertEqual(page["total"], 4)
        first, *rest = page["items"]
        self.assertEqual((first["tag"], first["region"], first["owner"]), ("bow", "ear", "person-a"))
        self.assertEqual([(item["tag"], item["region"]) for item in rest],
                         [("hair", "ear"), ("ribbon", "ear"), ("ribbon", "ear2")])
        self.assertEqual(rest[-1]["owner"], "person-b")
        self.assertEqual(first["priority"]["comparisons"], 2)
        detail = f"{self.questions}/{first['id']}"
        self.assertEqual(self.client.get(detail).headers["cache-control"], "no-store")
        for suffix, size in (("", (4, 3)), ("?crop=true", (2, 2))):
            img = self.client.get(detail + "/preview" + suffix)
            self.assertEqual(img.headers["cache-control"], "no-store")
            with Image.open(BytesIO(img.content)) as image:
                self.assertEqual(image.size, size)
        head = first["head"]
        stale = head
        for value in ("yes", "no", "unknown"):
            result = self.client.post(detail + "/answer", json={"decision": value, "previous": head})
            self.assertEqual(result.status_code, 200, result.text)
            head = result.json()["head"]
            answer_page = self.client.get(self.questions, params={"answered": value != "unknown"}).json()
            self.assertIn(first["id"], {entry["id"] for entry in answer_page["items"]})
        result = self.client.post(detail + "/answer", json={"decision": "yes", "previous": stale})
        self.assertEqual(result.status_code, 409)
        history = self.client.get(detail).json()["history"]
        self.assertEqual([row["answer"] for row in history if row["kind"] == "human"],
                         ["yes", "unknown", "yes", "no", "unknown"])
        self.assertEqual(self.client.post(detail + "/answer", json={
            "decision": "yes", "previous": head, "role": "review", "author": "agent",
        }).status_code, 422)
        for suffix, method in (("", "GET"), ("/preview", "GET"), ("/answer", "POST")):
            response = self.client.request(method, detail + suffix,
                                           headers={"authorization": f"Bearer {AGENT}"})
            self.assertEqual(response.status_code, 403)

    def test_reveal_withdraws_previously_open_question(self):
        self.unlock()
        item = self.client.get(self.questions).json()["items"][0]
        with self.fixture.catalog.open() as db:
            pixel = db.execute(
                "SELECT frame_body FROM optimizer_split_frames WHERE ref=?", (self.fixture.ref,)
            ).fetchone()
        OptimizerData(self.fixture.catalog).reveal_identities(
            [("pixel", json.loads(pixel[0])["pixel_sha256"])], source="fixture", reason="now revealed"
        )
        detail = f"{self.questions}/{item['id']}"
        self.assertEqual(self.client.get(detail).status_code, 404)
        self.assertEqual(self.client.get(detail + "/preview").status_code, 404)
        self.assertEqual(self.client.post(detail + "/answer", json={
            "decision": "yes", "previous": item["head"],
        }).status_code, 404)
        self.assertEqual(self.client.get(self.questions).json()["total"], 0)

    def test_equal_priority_alternates_independent_groups(self):
        base = {"tag": "bow", "region": "ear", "version": 1, "decision": "unknown",
                "model_conflict": True, "comparisons": []}
        ranked = _rank([base | {"path": path, "group": group}
                        for path, group in (("a", "linked"), ("b", "linked"), ("c", "separate"))])
        self.assertEqual([item["path"] for item in ranked], ["a", "c", "b"])
        self.assertEqual(ranked[0]["priority"]["independent_groups"], 2)

    @unittest.skipUnless(os.getenv("WDV3_REVIEW_BROWSER"), "Set WDV3_REVIEW_BROWSER to run Chromium smoke test")
    def test_browser(self):
        run_manager_browser(self.app, self.fixture.catalog.data.parent, KEY)

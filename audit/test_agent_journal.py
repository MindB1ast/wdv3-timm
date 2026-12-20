import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from manager.api import create_app
from manager.catalog import Catalog


class Journal(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        p = Path(work.name)
        self.data = p / "catalog"
        folder = p / "images"
        folder.mkdir()
        self.txt = folder / "sample.txt"
        self.txt.write_text("blazer")
        Image.new("RGB", (10, 10)).save(folder / "sample.jpg")
        cat = Catalog(self.data)
        cat.scan(cat.register(folder, True))
        url = "http://127.0.0.1:8765"
        self.c = TestClient(
            create_app(self.data, p / "models"), base_url=url, headers={"origin": url}
        )
        self.post(
            "methods",
            {
                "name": "clothing",
                "stage": "tag",
                "procedure": "check",
                "reason": "test",
            },
        )
        self.post("methods/1/accept?expected=0", {})
        run = self.post("runs", {"stage": "tag"})["run"]
        self.entry = {
            "event": "a",
            "task": "q",
            "kind": "search",
            "question": "Which lapels?",
            "image": 1,
            "version": 1,
            "subject": "jacket",
            "agent": "test",
            "agent_version": "1",
            "run": run,
            "actions": ["lookup lapels"],
            "outcome": "no_answer",
            "reason": "unclear",
        }

    def post(self, path, body, code=200):
        response = self.c.post("/api/" + path, json=body)
        self.assertEqual(response.status_code, code, response.text)
        return response.json()

    def query(self, query=""):
        return self.c.get("/api/attempts?" + query).json()

    def test_discovery_snapshot(self):
        procedure = (
            Path(__file__).resolve().parents[1] / "docs/tag-discovery.md"
        ).read_text("utf8")
        method = {
            "stage": "tag_discovery",
            "name": "Search",
            "procedure": procedure,
            "reason": "pilot",
        }
        first = self.post("methods", method)
        self.post(f"methods/{first}/accept?expected=0", {})
        run = self.post("runs", {"stage": "tag_discovery"})
        second = self.post("methods", method | {"parent": first, "procedure": "new"})
        self.post(f"methods/{second}/accept?expected={first}", {})
        self.post(
            "attempts", self.entry | {"image": None, "version": None, "run": run["run"]}
        )
        self.assertEqual(self.query()["items"][0]["method"], first)
        self.assertEqual(run["method"]["procedure"], procedure.strip())
        self.assertEqual(
            self.post("runs", {"stage": "tag_discovery"})["method"]["id"], second
        )

    def discovery_run(self):
        mid = self.post(
            "methods",
            {
                "stage": "tag_discovery",
                "name": "test",
                "procedure": "test",
                "reason": "test",
            },
        )
        self.post(f"methods/{mid}/accept?expected=0", {})
        return self.post("runs", {"stage": "tag_discovery"})["run"]

    @patch("manager.danbooru.request")
    def test_remote_budget(self, remote):
        run = self.discovery_run()

        def lookup(mode, code=200):
            return self.post(
                "discovery", {"run": run, "mode": mode, "query": "blue gloves"}, code
            )

        remote.return_value = []
        for mode in ("aliases", "children", "parents", "names", "posts"):
            self.assertEqual(lookup(mode)["items"], [])
        self.assertEqual(remote.call_args.args[2]["tags"], "blue gloves rating:g")
        remote.side_effect = httpx.ConnectError("offline")
        self.assertIn("offline", lookup("wiki", 409)["detail"])
        remote.side_effect = None
        remote.return_value = [{"name": "blue_gloves"}]
        for _ in range(10):
            self.assertEqual(lookup("names")["items"][0]["name"], "blue_gloves")
        self.assertIn("limit", lookup("names", 409)["detail"])
        self.assertEqual(remote.call_count, 16)

    @patch("manager.danbooru.request")
    def test_public_definition(self, remote):
        self.post("library/cards", {"name": "coat", "description": "local"})
        run = self.discovery_run()
        for name in ("coat", "lapels"):
            remote.side_effect = [
                [{"name": name, "is_deprecated": False, "post_count": 123}],
                {"title": name, "body": "public", "updated_at": "2026"},
                [],
                [],
                [],
                [],
            ]
            self.post("discovery", {"run": run, "mode": "remember", "query": name})

        def context(name, r):
            return self.post("library/context", {"q": name, "run": r})

        self.assertEqual(context("lapels", run)["status"], "no_match")
        self.assertIsNone(context("coat", run)["card"]["external"])
        fresh = self.post("runs", {"stage": "tag_discovery"})["run"]
        self.assertEqual(context("lapels", fresh)["definition"], "public")
        self.assertEqual(context("coat", fresh)["definition"], "local")
        self.assertEqual(context("coat", fresh)["card"]["external"]["body"], "public")

    def test_outcomes(self):
        for outcome in ("no_answer", "limit", "error", "partial"):
            item = self.entry | {"outcome": outcome, "event": outcome}
            self.post("attempts", item)
            self.post("attempts", item)
            self.assertEqual(self.query("outcome=" + outcome)["count"], 1)
            self.post("attempts", item | {"reason": "changed"}, 409)
        self.post("attempts", self.entry | {"outcome": "success"}, 409)
        self.post("attempts", self.entry | {"region": "unknown"}, 409)
        self.post("attempts", self.entry | {"used": [123]}, 409)
        self.assertEqual(self.query()["count"], 4)
        self.assertEqual(self.txt.read_text(), "blazer")
        self.assertEqual(len(self.c.get("/api/history/1").json()["versions"]), 1)

    def test_correction(self):
        self.post("attempts", self.entry)
        self.post(
            "attempts",
            self.entry
            | {
                "event": "b",
                "actions": ["crop"],
                "outcome": "success",
                "result": "notched lapels",
                "reason": "",
                "evidence": ["V-shaped notch"],
            },
        )
        route = "attempts/b/"
        vote = {"event": "s", "verdict": "confirmed", "reason": "notch"}
        self.post(route + "assessment", vote | {"role": "user", "author": "me"}, 422)
        self.post(route + "assessment", vote | {"role": "self", "author": "test"})
        self.assertEqual(self.query("verdict=pending")["count"], 2)
        self.post(route + "feedback", vote | {"event": "1"})
        self.post(
            route + "feedback",
            {"event": "2", "verdict": "rejected", "reason": "shirt collar"},
        )
        result = self.query("image=1&region=&kind=search&task=q")
        self.assertEqual(result["count"], 2)
        self.assertEqual(self.query("verdict=confirmed")["count"], 0)
        b = self.query("verdict=rejected")["items"][0]
        self.assertEqual(len(b["feedback"]), 3)
        self.assertEqual(self.query("query=NOTCHED_LAPELS")["items"], [b])
        self.assertEqual(self.query("query=Jacket")["count"], 2)
        self.assertEqual(
            self.query("event=b")["items"][0]["feedback"][0]["reason"], "shirt collar"
        )
        self.assertEqual(b["result"], "notched lapels")
        self.assertEqual(b["outcome"], "success")
        self.post(route + "feedback", vote | {"event": "3", "verdict": "pending"})
        self.assertEqual(self.query("verdict=pending")["count"], 2)

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from PIL import Image

from manager.api import create_app
from manager.catalog import Catalog


class Provenance(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.data = self.root / "manager"
        app = create_app(self.data, self.root / "models")
        self.kb = app.state.kb
        url = "http://127.0.0.1:8765"
        self.c = TestClient(app, base_url=url, headers={"origin": url})
        self.cat = Catalog(self.data)
        folder = self.root / "images"
        folder.mkdir()
        Image.new("RGB", (480, 300)).save(folder / "01.jpg")
        (folder / "01.txt").write_text("blazer")
        self.cat.scan(self.cat.register(folder, False))
        self.method()
        self.accept(1)

    def post(self, path, **data):
        r = self.c.post("/api/" + path, json=data)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def method(self, stage="tag", parent=None, procedure="check", **kw):
        return self.post(
            "methods",
            stage=stage,
            name=stage,
            parent=parent,
            procedure=procedure,
            reason="test",
            **kw,
        )

    def accept(self, mid, expected=0):
        return self.post(f"methods/{mid}/accept?expected={expected}")

    def test_methods(self):
        self.method("merge")
        self.accept(2)
        self.method(parent=1, procedure="audit")
        result = self.c.get("/api/methods?left=1&right=3").json()
        self.assertEqual(result["accepted"], {"tag": 1, "merge": 2})
        self.assertEqual(result["changes"]["procedure"], ["check", "audit"])
        self.accept(3, 1)
        self.assertEqual(
            self.c.post("/api/methods/1/accept?expected=1").status_code, 409
        )
        self.assertEqual(self.accept(1, 3), result["accepted"])

    def origin(self, version=0):
        response = self.c.get(f"/api/provenance/1?version={version}")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def draft(self, run, parent=1, **kw):
        return self.post(
            "proposals/1",
            run=run,
            parent=parent,
            stamp=1,
            text="blazer",
            reason="confirmed",
            **kw,
        )

    def test_receipts(self):
        run = self.post("runs", stage="tag")["run"]
        oid = self.post("library/context", q="coat", run=run)["observation"]
        other = self.post("runs", stage="tag")["run"]
        for invalid in [{"used": [oid], "run": other}, {"inputs": [999], "run": run}]:
            r = self.c.post(
                "/api/proposals/1",
                json={
                    "parent": 1,
                    "stamp": 1,
                    "text": "coat",
                    "reason": "test",
                    **invalid,
                },
            )
            self.assertEqual(r.status_code, 409)
        self.assertEqual(len(self.c.get("/api/history/1").json()["versions"]), 1)
        draft = self.draft(
            run, inputs=self.origin()["bindings"], used=[oid], models=["example@1"]
        )
        fact, source = self.origin(draft)["facts"]
        self.post("library/context", q="new", run=run)
        self.assertEqual(self.origin(draft)["facts"][0], fact)
        self.assertTrue(fact["observations"][0]["used"])
        self.assertEqual(fact["inputs"], [source["id"]])
        self.assertEqual(source["stage"], "txt")
        self.assertEqual(self.origin()["version"], 1)

    def test_discovery_keeps_wd_evidence(self):
        from audit.test_dataset_manager import example
        from Scripts.result_files import export_package

        folder = self.root / "images"
        package = export_package(example(folder, "blue_eyes"), self.root).parent
        version = self.c.post("/api/import/1", params={"path": str(package)}).json()[0]
        area = next(f["scope"] for f in self.origin(version)["facts"] if f["scope"])

        def capture():
            return (
                self.c.get("/api/version/1", params={"id": version}).json(),
                self.c.get("/api/history/1").json(),
                (folder / "01.txt").read_bytes(),
                {p: p.read_bytes() for p in package.rglob("*") if p.is_file()},
            )

        before = capture()
        self.accept(self.method(stage="tag_discovery"))
        run = self.post("runs", stage="tag_discovery")["run"]
        self.post(
            "attempts",
            image=1,
            version=version,
            region=area,
            run=run,
            event="eye",
            task="colour",
            kind="search",
            question="colour?",
            subject="eye",
            agent="fixture",
            agent_version="1",
            actions=["view crop"],
            outcome="success",
            result="blue_eyes",
            evidence=["blue iris"],
        )
        self.post(
            "attempts/eye/feedback",
            event="human",
            verdict="confirmed",
            reason="checked",
        )
        self.assertEqual(
            self.c.get("/api/attempts?event=eye").json()["items"][0]["verdict"],
            "confirmed",
        )
        self.assertEqual(capture(), before)

    def test_import_and_restore(self):
        from audit.test_dataset_manager import example
        from Scripts.result_files import export_package

        imports = []
        for tag in ["blue_eyes", "red_eyes"]:
            folder = export_package(
                example(self.root / "images", tag), self.root
            ).parent
            result = self.c.post("/api/import/1", params={"path": str(folder)}).json()
            imports.append(self.origin(result[0]))
        a, b = imports
        self.assertFalse(set(a["bindings"]) & set(b["bindings"]))
        self.assertTrue(a["facts"][0]["policy_digest"])
        area = next(f["scope"] for f in a["facts"] if f["scope"])
        regional = self.verified(parent=a["version"], scope=area)
        dependency = next(
            f["id"] for f in self.origin(regional)["facts"] if f["scope"] == area
        )
        final = self.verified(parent=regional, inputs=[dependency])
        changed = self.verified(parent=final, scope=area)
        self.assertTrue(
            any(
                r["why"] == "Изменился входной результат"
                for r in self.origin(changed)["reasons"]
            )
        )
        self.assertFalse(
            any(r["status"] == "review" for r in self.origin(final)["reasons"])
        )
        edit = self.post(
            "edit/1", parent=a["version"], stamp=1, text="coat", scope=area
        )
        edited = self.origin(edit)
        self.assertEqual(len(set(edited["bindings"]) & set(a["bindings"])), 2)
        manual = next(f for f in edited["facts"] if f["scope"] == area)
        self.assertEqual((manual["stage"], manual["basis"]), ("edit", a["version"]))
        group = self.post("batch", items={"1": 2}, add="shirt", apply=True)["batch"]
        self.assertEqual(
            self.c.post("/api/undo", params={"group": group}).status_code, 200
        )
        self.assertEqual(set(self.origin()["bindings"]), set(edited["bindings"]))
        self.post("edit/1", parent=b["version"], stamp=4)
        self.assertEqual(set(self.origin()["bindings"]), set(b["bindings"]))

    def test_snapshots(self):
        a = self.post("runs", stage="tag", parameters={"seed": 1})
        b = self.post("runs", stage="tag", parameters={"seed": 1})
        self.assertEqual(a["snapshot"], b["snapshot"])
        self.assertNotEqual(a["run"], b["run"])
        self.assertEqual(
            self.c.post(
                "/api/runs", json={"stage": "tag", "parameters": {"api_key": "secret"}}
            ).status_code,
            422,
        )
        self.method(parent=1, parameters={"seed": 2})
        self.accept(2, 1)
        self.assertNotEqual(a["snapshot"], self.post("runs", stage="tag")["snapshot"])
        from manager.methods import snapshot

        with self.cat.open() as db:
            self.assertEqual(snapshot(db, a["run"])["parameters"]["seed"], 1)
            self.assertNotIn(
                "secret", str([tuple(r) for r in db.execute("SELECT * FROM snapshots")])
            )

    def test_context(self):
        self.post("library/cards", name="blazer", description="coat")
        rule = self.post(
            "library/instructions", text="old", tags=["blazer"], task="tag"
        )
        run = self.post("runs", stage="tag")["run"]
        self.post("library/instructions", **(rule | {"text": "new"}))
        for rid, text in [(run, "old"), (self.post("runs", stage="tag")["run"], "new")]:
            result = self.post("library/context", q="blazer", run=rid)
            self.assertEqual(result["instructions"][0]["text"], text)
        self.assertEqual(
            self.post("library/context", q="missing", run=run)["status"], "no_match"
        )
        with self.kb.open(True) as db:
            db.execute("UPDATE revisions SET payload='{}' WHERE version=1")
        self.assertEqual(
            self.c.post(
                "/api/library/context", json={"run": run, "q": "blazer"}
            ).status_code,
            409,
        )
        with self.kb.open(True) as db:
            db.execute("UPDATE metadata SET value='other' WHERE key='catalog'")
        self.assertEqual(
            self.c.post(
                "/api/library/context", json={"run": run, "q": "blazer"}
            ).status_code,
            409,
        )

    def classify(self, mode, tags=None):
        state = self.c.get("/api/impacts").json()
        item = state["changes"][0]
        self.post(
            f"impacts/{item['revision']}?library={state['library']}&expected={item['digest']}",
            mode=mode,
            tags=tags or [],
            stage="tag",
        )

    def verified(self, stage="tag", **kw):
        return self.draft(
            self.post("runs", stage=stage)["run"],
            models=["VLM@1"],
            tools=["inspect@1"],
            **kw,
        )

    def test_selective(self):
        v = self.verified()
        rule = self.post(
            "library/instructions", text="check lapels", task="tag", tags=["blazer"]
        )
        self.assertTrue(self.origin(v)["unclassified"])
        self.classify("semantic", ["blazer"])
        self.assertEqual(self.origin(v)["status"], "review")
        self.assertEqual(self.c.get("/api/images?status=review").json()["count"], 1)
        self.assertFalse(self.origin()["complete"])
        checked = self.verified()
        self.post(
            "library/instructions", **(rule | {"text": "change", "tags": ["shirt"]})
        )
        self.classify("semantic", ["shirt"])
        self.assertEqual(self.origin(checked)["status"], "review")
        self.classify("editorial")
        self.assertEqual(self.origin(checked)["status"], "current")
        self.assertEqual(self.origin(v)["status"], "review")
        self.assertEqual(
            self.c.get("/api/images?status=review&page=2").json()["items"], []
        )

    def test_dependencies(self):
        original = self.verified()
        self.method("merge")
        self.accept(2)
        merged = self.verified(
            "merge", parent=original, inputs=self.origin(original)["bindings"]
        )
        self.method(parent=1)
        self.method(parent=3, impact={"mode": "editorial"})
        self.accept(4, 1)
        self.assertEqual(self.origin(original)["status"], "different")
        self.assertEqual(self.origin(merged)["status"], "review")
        self.accept(1, 4)
        self.assertEqual(self.origin(merged)["status"], "current")
        self.method("merge", parent=2)
        self.accept(5, 2)
        self.assertEqual(self.origin(merged)["status"], "different")
        self.assertEqual(self.origin(original)["status"], "current")

    def test_direct_and_unused(self):
        card = self.post("library/cards", name="blazer", description="coat")
        run = self.post("runs", stage="tag")["run"]
        oid = self.post("library/context", q="blazer", run=run)["observation"]
        vid = self.draft(run, used=[oid])
        self.post("library/cards", **(card | {"description": "jacket"}))
        self.classify("semantic", ["shirt"])
        self.assertEqual(self.origin(vid)["status"], "different")
        self.assertEqual(self.origin(self.draft(run))["status"], "unknown")

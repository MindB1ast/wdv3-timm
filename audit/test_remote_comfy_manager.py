import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from manager.api import create_app
from manager.catalog import Catalog, revision
from manager.comparative import compare
from manager.comfy_evidence import direct_export


class Fixture(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        self.trust = root/"local"
        self.enterContext(patch("manager.comfy_evidence.ROOT", self.trust))
        self.original = root / "frames" / "scene.png"
        self.original.parent.mkdir()
        scene = Image.new("RGB", (64, 64), "skyblue")
        draw = ImageDraw.Draw(scene)
        draw.rectangle((4, 8, 24, 28), fill="red")
        draw.ellipse((48, 44, 60, 56), fill="yellow")
        scene.save(self.original)
        self.cat = Catalog(root / "manager")
        self.cat.scan(self.cat.register(self.original.parent, True))
        app = create_app(self.cat.data, root / "models")
        self.horde = app.state.horde
        self.enterContext(
            patch.object(self.horde, "call", side_effect=AssertionError("network"))
        )
        origin = "http://127.0.0.1:8765"
        self.client = TestClient(app, base_url=origin, headers={"origin": origin})
        self.addCleanup(self.client.close)
        self.post(
            "methods",
            {
                "stage": "tag_description_review",
                "name": "fixture",
                "procedure": "inspect",
                "reason": "fixture",
            },
        )
        self.post("methods/1/accept?expected=0", {})
        self.pair = uuid4().hex
        self.folder = self.cat.data / "comfyui" / self.pair
        self.folder.mkdir(parents=True)
        self.jobs = []
        for side, tags in (("A", ["sky", "red"]), ("B", ["sky", "blue"])):
            with self.cat.open(True) as db:
                regions = {"square": dict(tags=["red"], source="manual", parent_key="", bbox=[4, 8, 25, 29])}
                version = revision(
                    db, 1, {"tags": tags, "regions": regions if side == "A" else {}},
                    "fixture", parent=1, activate=False
                )
            run = self.begin()
            obs = self.post(
                "review/input",
                {"run": run, "image": 1, "version": version, "scene": "sky"},
            )
            direct = self.post(
                "review/report",
                {
                    "run": run,
                    "task": "direct",
                    "model": "fixture",
                    "observation": obs["observation"],
                    "summary": "scene",
                    "coverage": ["scene"],
                    "findings": [],
                },
            )
            file = self.folder / (side + ".png")
            sample = Image.new("RGB", (64, 64), tags[-1])
            if side == "B":
                ImageDraw.Draw(sample).ellipse((48, 44, 60, 56), fill="yellow")
            sample.save(file)
            settings = {
                "template": "image_anima_base_v1",
                "model": "Anima",
                "model_sha256": "a" * 64,
                "graph_sha256": "b" * 64,
                "environment_sha256": "c" * 64,
                "seed": 42,
                "width": 64,
                "height": 64,
                "steps": 30,
                "cfg": 4.0,
                "sampler": "euler",
                "scheduler": "simple",
                "negative_prompt": "blur",
            }
            self.jobs.append(
                {
                    "id": self.pair + "-" + side,
                    "prompt_id": str(uuid4()),
                    "direct": direct["attempt"],
                    "image": 1,
                    "version": version,
                    "prompt": ", ".join(tags),
                    "file": file.name,
                    "sha256": sha256(file.read_bytes()).hexdigest(),
                    "settings": settings,
                }
            )
        self.write()
        self.plan = dict(jobs=self.jobs.copy(), size=[64, 64])
        self.trusted_fixture()

    def trusted_fixture(self):
        with self.cat.open() as db:
            policy = dict(direct_export=direct_export(db, self.plan))
        for name, value in {"plan": self.plan, "policy": policy, "environment": {},
                            "stop": dict(session="fixture", status="stopped"),
                            "A.history": {}, "B.history": {}, "A.graph": {}, "B.graph": {}}.items():
            (self.folder/(name+".json")).write_text(json.dumps(value))
        hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in self.folder.iterdir()}
        path = self.trust/"receipts"/(self.pair+".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(pair=self.pair, jobs=self.jobs, hashes=hashes, session="fixture")))

    def write(self):
        obj = {
            "schema": "wdv3.comfy-pair.v1",
            "provider": "comfyui",
            "pair": self.pair,
            "jobs": self.jobs,
            "reason": "B: timeout" if len(self.jobs) == 1 else "",
        }
        (self.folder / "manifest.json").write_text(json.dumps(obj), encoding="utf-8")

    def post(self, path, body, status=200):
        res = self.client.post("/api/" + path, json=body)
        self.assertEqual(res.status_code, status, res.text)
        return res.json()

    def begin(self):
        return self.post("runs", {"stage": "tag_description_review"})["run"]

    def register(self, status=200):
        return self.post(
            "review/comfyui/import", {"run": self.begin(), "pair": self.pair}, status
        )

    def start(self, uid, status=200, *, issue=True, **extra):
        run = self.begin()
        data = self.post("review/generation", dict(run=run, job=uid, **extra), status)
        if status == 200 and issue:
            for side in ("original", "generated"):
                self.issue(run, data, side)
        return run, data

    def issue(self, run, data, side):
        result = self.client.post("/api/review/generation/pixels",
                                  params=dict(side=side, provider=data["job"]["provider"], job=data["job"]["id"]),
                                  json=dict(run=run, observation=data["observation"]))
        self.assertEqual(result.status_code, 200, result.content[:100])
        return result.content

    def finish(self, run, data, status=200, incomplete="", miss=None):
        checks = [
            {
                "index": i,
                "verdict": "missed" if i == miss else "met",
                "evidence": "pixels",
            }
            for i in range(len(data["parts"]))
        ]
        return self.post(
            "review/generation/report",
            {
                "run": run,
                "task": "generation",
                "model": "fixture",
                "observation": data["observation"],
                "checks": checks,
                "scene": "scene",
                "preparation": "prompt",
                "summary": "checked",
                "incomplete": incomplete,
            },
            status,
        )

    def horde_job(self):
        uid = self.jobs[0]["prompt_id"]
        self.horde.folder.mkdir(exist_ok=True)
        self.horde.save(
            {
                "id": uid,
                "state": "ready",
                "direct": self.jobs[0]["direct"],
                "resolution": {"image": 1},
                "request": {"prompt": "old###fog", "params": {}},
            }
        )
        Image.new("RGB", (8, 8)).save(self.horde.folder / (uid + ".png"))
        return uid

    def generations(self, incomplete=""):
        self.register()
        return [
            self.finish(
                *self.start(job["id"], provider="comfyui"),
                incomplete=incomplete if index else "",
                miss=0 if index else None,
            )["attempt"]
            for index, job in enumerate(self.jobs)
        ]

    def pair_reports(self, events, status=200, **extra):
        return self.post(
            "review/compare",
            dict(
                run=self.begin(),
                task="pair",
                before=events[0],
                after=events[1],
                **extra,
            ),
            status,
        )

    def report(self, event):
        return self.client.get("/api/attempts", params={"event": event}).json()[
            "items"
        ][0]


class Generation(Fixture):
    def test_requires_both_issued_for_same_observation(self):
        self.register()
        uid = self.jobs[0]["id"]
        self.start(uid, provider="comfyui")
        run, data = self.start(uid, provider="comfyui", issue=False)
        self.finish(run, data, 409)
        self.assertEqual(self.issue(run, data, "generated"), (self.folder/"A.png").read_bytes())
        self.finish(run, data, 409)
        self.assertEqual(self.issue(run, data, "original"), self.original.read_bytes())
        self.assertEqual(self.finish(run, data)["outcome"], "success")

    def test_local_png_separate_providers_and_legacy_source(self):
        uid = self.horde_job()
        self.assertTrue(self.register()["complete"])
        self.register()
        old, legacy = self.start(uid)
        self.assertEqual(legacy["job"]["provider"], "horde")
        self.assertEqual(legacy["parts"][1], {"side": "negative", "text": "fog"})
        with self.cat.open(True) as db:
            del legacy["job"]["provider"]
            db.execute(
                "UPDATE observations SET response=? WHERE id=?",
                (json.dumps(legacy), legacy["observation"]),
            )
        self.assertEqual(self.finish(old, legacy)["outcome"], "success")
        with patch.object(
            self.horde, "read", side_effect=AssertionError("wrong source")
        ):
            run, data = self.start(uid, provider="comfyui")
            self.assertEqual(data["job"]["id"], self.jobs[0]["id"])
            self.assertEqual(data["version"], self.jobs[0]["version"])
            self.assertEqual(data["parts"][-1], {"side": "negative", "text": "blur"})
            image = self.client.get(
                "/api/review/generation/image",
                params={"job": uid, "provider": "comfyui"},
            )
            self.assertEqual(image.content, (self.folder / "A.png").read_bytes())
            self.assertEqual(self.finish(run, data)["outcome"], "success")

    def test_bad_binding_and_replacement(self):
        for key, value in (
            ("direct", "missing"),
            ("version", 1),
            ("image", 99),
            ("prompt", "different"),
            ("file", "../A.png"),
            ("sha256", "0" * 64),
        ):
            with self.subTest(key=key):
                original = self.jobs[0][key]
                self.jobs[0][key] = value
                self.write()
                self.register(409)
                self.jobs[0][key] = original
        self.write()
        self.register()
        uid = self.jobs[0]["id"]
        run, data = self.start(uid, provider="comfyui")
        (self.folder / "A.png").write_bytes((self.folder / "B.png").read_bytes())
        self.finish(run, data, 409)
        self.jobs[0]["sha256"] = self.jobs[1]["sha256"]
        self.write()
        self.start(uid, 409, provider="comfyui")
        self.register(409)

    def test_partial_and_wrong_dimensions(self):
        self.jobs.pop()
        self.jobs[0]["settings"]["width"] = 32
        self.write()
        self.register(409)
        self.jobs[0]["settings"]["width"] = 64
        self.write()
        self.trusted_fixture()
        self.assertFalse(self.register()["complete"])
        self.finish(*self.start(self.jobs[0]["id"], provider="comfyui"))
        self.start(self.pair + "-B", 409, provider="comfyui")


class Comparative(Fixture):
    def test_alignment_and_actual_facts(self):
        events = self.generations()
        result = self.pair_reports(
            events,
            features=[
                {"feature": "red", "before": [1], "after": []},
                {"feature": "blue", "before": [], "after": [1]},
            ],
        )["comparison"]
        self.assertEqual(result["settings"], self.jobs[0]["settings"])
        self.assertEqual(result["provider"], "comfyui")
        self.assertEqual(
            [r["operation"] for r in result["rows"][:2]], ["remove", "add"]
        )
        self.assertEqual(
            [r["feature"] for r in result["rows"] if r["effect"] == "loss"], ["sky"]
        )
        a, b = map(self.report, events)
        settings = b["generation"]["job"]["settings"]
        for key, value in {
            "seed": 123,
            "graph_sha256": "f" * 64,
            "model_sha256": "d" * 64,
            "model": "other",
            "environment_sha256": "e" * 64,
            "width": 128,
            "height": 128,
            "sampler": "other",
            "scheduler": "other",
            "cfg": 5,
            "steps": 20,
            "negative_prompt": "fog",
        }.items():
            with (
                self.subTest(key=key),
                patch.dict(settings, {key: value}),
                self.assertRaises(ValueError),
            ):
                compare(a, b, [])
        del settings["seed"]
        with self.assertRaises(ValueError):
            compare(a, b, [])
        (self.folder / "B.png").write_bytes(b"changed")
        self.pair_reports(events, 409)

    def test_refusal_saved_without_effect(self):
        self.jobs[1]["settings"]["seed"] += 1
        self.write()
        self.trusted_fixture()
        error = self.pair_reports(self.generations(), 409)
        saved = self.report(error["attempt"])
        self.assertEqual(saved["outcome"], "partial")
        self.assertIn("seed", saved["reason"])
        self.assertNotIn("comparison", saved)

    def test_partial_and_mixed(self):
        events = self.generations("scene unclear")
        self.assertIn("полных", self.pair_reports(events, 409)["detail"])
        other = self.finish(*self.start(self.horde_job()))["attempt"]
        self.assertIn("источники", self.pair_reports([events[0], other], 409)["detail"])


class Original(Fixture):
    def setUp(self):
        super().setUp()
        self.link = {
            "pair": self.pair_reports(self.generations())["attempt"],
            "run": self.begin(),
        }
        self.coverage = {
            "whole": "two shapes",
            "subjects": "square and circle",
            "pose": "static",
            "quantity": "one each",
            "ownership": "red square",
            "relations": "circle below",
            "details": "yellow circle",
            "background": "blue",
            "revisit": "both still visible",
        }
        self.body = dict(
            **self.link,
            task="original",
            model="fixture",
            summary="review",
            coverage=self.coverage,
            findings=[],
        )

    def view(self):
        response = self.client.post("/api/review/compare/original", json=self.link)
        self.assertEqual(response.content, self.original.read_bytes())

    def test_second_pass_common_omission_and_distinct_causes(self):
        pair = self.report(self.link["pair"])
        first = self.report(pair["comparison"]["sources"][0]["event"])["generation"]
        self.assertEqual(first["region_context"], [
            dict(region="square", owner="", bbox=[4, 8, 25, 29], tags=["red"])])
        self.assertEqual(first["job"]["prompt"], "sky, red")
        self.assertNotIn("square", first["job"]["prompt"])
        self.view()
        self.view()
        finding = {
            "subject": "circle",
            "region": "bottom right",
            "evidence": "yellow, guessed only in B",
            "severity": "important",
            "confidence": "high",
            "before": "omitted",
            "after": "omitted",
            "effect": "improvement",
        }
        self.body["findings"] = [finding]
        self.post("review/compare/original/report", self.body, 409)
        finding["effect"] = "unrated"
        self.body["findings"] += [
            dict(
                finding,
                subject="ownership",
                before="preparation_loss",
                after="uncertain",
                evidence="flat text does not identify the owner of the color",
            ),
            dict(
                finding,
                subject="sky",
                before="covered",
                after="generator_miss",
                effect="regression",
                evidence="sky requested on both sides, absent in B",
            ),
        ]
        result = self.post("review/compare/original/report", self.body)
        self.assertEqual(result["common_omissions"], ["circle"])
        saved = self.report(result["attempt"])
        self.assertEqual(saved["pair"], self.link["pair"])
        self.assertEqual((saved["outcome"], saved["verdict"]), ("success", "pending"))
        self.assertEqual(len(saved["used"]), 2)
        self.assertEqual(saved["findings"], self.body["findings"])
        with self.cat.open() as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM versions").fetchone()[0], 3
            )
            self.assertEqual(db.execute("SELECT head FROM images").fetchone()[0], 1)
        self.assertFalse(self.original.with_suffix(".txt").exists())

    def test_unavailable_or_incomplete_is_partial(self):
        self.view()
        del self.coverage["details"]
        response = self.post("review/compare/original/report", self.body)
        self.assertEqual(response["outcome"], "partial")
        self.assertIn("details", str(response["reasons"]))
        self.link["run"] = self.begin()
        self.view()
        self.view()
        self.original.unlink()
        self.coverage["details"] = "circle"
        response = self.post("review/compare/original/report", self.body | self.link)
        self.assertEqual(response["outcome"], "partial")
        self.assertIn("недоступен", str(response["reasons"]))

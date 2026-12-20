import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from sqlite3 import connect

from fastapi.testclient import TestClient
from PIL import Image

from audit import staged_setup
from audit.install_tagger import install as install_base
from manager.api import create_app
from manager.catalog import Catalog
from manager.knowledge import Knowledge, commit

ROOT = Path(__file__).resolve().parents[1]
VOCABULARY = b"tag_id,name,category,count\n1,red_eyes,0,100\n2,solo,0,999\n"


def make_card(db, uid, name, description, examples=()):
    commit(
        db,
        uid,
        None,
        "tag",
        {
            "name": name,
            "former": [],
            "description": description,
            "internal": False,
            "external": None,
            "examples": list(examples),
            "wiki": name,
            "aliases": [],
            "implies": [],
            "bases": [],
            "similar": [],
            "disabled": [],
        },
        author="test",
    )


class StagedSetup(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.blind = root / "Blind"
        self.blind.mkdir()
        for name in staged_setup.FRAMES:
            Image.new("RGB", (32, 32), "red").save(self.blind / name)
        models = root / "models" / "test-model"
        models.mkdir(parents=True)
        (models / "selected_tags.csv").write_bytes(VOCABULARY)
        source = root / "source"
        source.mkdir()
        kb = Knowledge(Catalog(source))
        with kb.open(True) as db:
            make_card(db, "card-miniskirt", "miniskirt", "Короткая юбка")
            make_card(
                db,
                "card-sailor",
                "sailor_dress",
                "Матросское платье",
                examples=[{"image": 1, "version": 1, "note": "Blind/01.png подпись"}],
            )
        self.source_kb = source / "knowledge.sqlite3"
        self.data = root / "data"
        url = "http://127.0.0.1:18769"
        self.client = TestClient(
            create_app(self.data, root / "models"),
            base_url=url + "/api/",
            headers={"origin": url},
        )
        self.addCleanup(self.client.close)

    def post(self, path, /, **data):
        return self.client.post(path, json=data).raise_for_status().json()

    def test_pilot_procedure_markers(self):
        text = staged_setup.pilot_procedure()
        for marker in (
            "0.35",
            "reference.json",
            "log_attempt",
            "Direct",
            "posts",
            "до 4 дополнительных окон",
            "staged-blind-frames",
        ):
            self.assertIn(marker, text)

    def test_role_journal_permissions(self):
        text = (ROOT / ".opencode/agents/wdv3-tagger.md").read_text(encoding="utf8")
        self.assertIn('{ action: "*", resource: "*", effect: deny }', text)
        self.assertIn(
            '{ action: wdv3_log_attempt, resource: "*", effect: allow }', text
        )
        self.assertIn(
            '{ action: wdv3_research_log, resource: "*", effect: allow }', text
        )

    def test_prepare_rejects_extra_files(self):
        (self.blind / "notes.txt").write_text("служебный", encoding="utf8")
        with self.assertRaises(ValueError):
            staged_setup.prepare_frames(self.client, self.blind)

    def test_full_setup_is_idempotent(self):
        root, frames = staged_setup.prepare_frames(self.client, self.blind)
        self.assertEqual([path for _, path in frames], list(staged_setup.FRAMES))
        listing = self.client.get("roots").raise_for_status().json()["roots"]
        self.assertEqual(len(listing), 1)
        self.assertEqual(listing[0]["count"], len(staged_setup.FRAMES))

        knowledge = staged_setup.copy_knowledge(self.source_kb, self.data)
        self.assertEqual(knowledge["copied"], 2)
        verified = staged_setup.verify_knowledge(self.client, self.data)
        self.assertGreaterEqual(verified["cards"], 2)
        self.assertGreaterEqual(verified["terms"], 2)
        self.assertIn("test-model", verified["models"])
        with closing(connect(self.data / "knowledge.sqlite3")) as db, db:
            for uid, payload in db.execute("SELECT id,payload FROM revisions"):
                self.assertEqual(json_examples(payload), [])

        base = install_base(self.client)
        methods = staged_setup.install_methods(self.client)
        accepted = self.client.get("methods").raise_for_status().json()["accepted"]
        self.assertEqual(accepted, methods)
        self.assertEqual(
            staged_setup.install_methods(self.client),
            methods,
        )
        versions = self.client.get("methods").raise_for_status().json()["versions"]
        pilot = next(v for v in versions if v["id"] == methods["tag"])
        self.assertEqual(pilot["parameters"]["threshold"], 0.35)
        self.assertEqual(pilot["parent"], base)
        for stage in ("tag", "tag_discovery", "tag_description_review"):
            self.post("runs", stage=stage)

        run = self.post("runs", stage="tag")["run"]
        fixed = staged_setup.fix_frames(self.client, run, self.blind, root, frames)
        self.assertFalse(fixed["verified"])
        saved = self.client.get(
            "attempts", params={"task": staged_setup.TASK}
        ).raise_for_status().json()
        self.assertEqual(saved["count"], 1)
        self.assertEqual(saved["items"][0]["run"], run)
        again = staged_setup.fix_frames(self.client, run, self.blind, root, frames)
        self.assertTrue(again["verified"])
        self.assertEqual(
            self.client.get(
                "attempts", params={"task": staged_setup.TASK}
            ).raise_for_status().json()["count"],
            1,
        )

        smoke = staged_setup.selection_smoke(
            self.client, run, root, [image for image, _ in frames]
        )
        self.assertFalse(smoke["reused"])
        self.assertEqual(smoke["mode"], "check")
        self.assertEqual(smoke["next"]["image"], frames[0][0])
        reused = staged_setup.selection_smoke(
            self.client, run, root, [image for image, _ in frames]
        )
        self.assertTrue(reused["reused"])
        item = smoke["next"]
        response = self.client.post(
            f"proposals/{item['image']}",
            json={
                "parent": item["version"],
                "stamp": item["stamp"],
                "run": run,
                "text": "oops",
                "reason": "test",
            },
        )
        self.assertEqual(response.status_code, 409)

    def test_frames_mismatch_stops_without_rewrite(self):
        staged_setup.install_methods(self.client)
        root, frames = staged_setup.prepare_frames(self.client, self.blind)
        run = self.post("runs", stage="tag")["run"]
        staged_setup.fix_frames(self.client, run, self.blind, root, frames)
        Image.new("RGB", (16, 16), "blue").save(self.blind / "01.png")
        with self.assertRaises(ValueError):
            staged_setup.fix_frames(self.client, run, self.blind, root, frames)
        self.assertEqual(
            self.client.get(
                "attempts", params={"task": staged_setup.TASK}
            ).raise_for_status().json()["count"],
            1,
        )


def json_examples(payload):
    return json.loads(payload).get("examples")


if __name__ == "__main__":
    unittest.main()

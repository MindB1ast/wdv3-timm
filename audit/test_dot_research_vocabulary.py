import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from audit.dot_research_vocabulary import CorrectionError, publish
from audit.test_optimizer_data import png
from audit.test_optimizer_store import profile
from manager import optimizer_data as data
from manager.catalog import Catalog
from manager.optimizer_contract import snapshot_digest


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


class VocabularyCorrectionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.dest = self.root / "derived"
        self.csv = self.root / "selected_tags.csv"
        self.csv.write_bytes(b"name,category\r\nbow,0\r\n")
        self.profile = self.root / "profile.json"
        self.set_profile()
        self.catalog = Catalog(self.root / "manager")
        pilot = [png(i) for i in range(4)]
        hashes = frozenset(sha256(raw).hexdigest() for raw in pilot)
        self.enterContext(patch.object(data, "REVEALED_PILOT_IMAGE_SHA256", hashes))
        frames_dir = self.root / "frames"
        frames_dir.mkdir()
        frames, entries = [], []
        for i in range(4, 12):
            name, tag = f"{i}.png", f"tag{i}"
            raw = png(i)
            (frames_dir / name).write_bytes(raw)
            ident = data.image_identity(raw)
            label = sha256(tag.encode()).hexdigest()
            frames.append(dict(id=name, image_sha256=ident["image_sha256"],
                               label_status="unverified", label_sha256=label))
            entries.append(dict(file_name=name, file_sha256=ident["image_sha256"],
                                pixel_sha256=ident["pixel_sha256"], general_tags=[tag], label_sha256=label))
        old = "a" * 64
        with self.catalog.open(True) as db:
            data.register_pilot_pixels(db, pilot)
            self.split = data.seal_split(
                db, dict(schema_version=1, vocabulary_sha256=old, frames=frames),
                load_image=lambda name: (frames_dir / name).read_bytes(),
            )
            parent = data._split(db, self.split)["manifest_digest"]
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps(dict(
            split_id=self.split, split_digest=parent, accepted=entries,
            reference=dict(vocabulary_sha256=old, status="unverified"),
        )))

    def set_profile(self):
        p = profile()
        p["tagger"].update(model="animetimm/caformer_b36.dbv4-full", labels_sha256=pin(self.csv))
        self.profile.write_text(json.dumps(p))

    def run_correction(self):
        return publish(self.root, self.dest, self.split, self.profile, self.csv,
                       db_pin=pin(self.catalog.file), manifest_pin=pin(self.manifest))

    def blocked(self):
        original = pin(self.catalog.file)
        with self.assertRaises(CorrectionError):
            self.run_correction()
        self.assertFalse(self.dest.exists())
        self.assertEqual(original, pin(self.catalog.file))

    def test_reopen_no_redraw_no_permissions(self):
        original = pin(self.catalog.file)
        (self.root / "token").write_text("private")
        with patch.object(data, "plan_split", side_effect=AssertionError):
            result = self.run_correction()
        self.assertEqual(original, pin(self.catalog.file))
        self.assertEqual([p.name for p in self.dest.iterdir()], ["catalog.sqlite3"])
        child = result["split_id"]
        with Catalog(self.dest).open() as db:
            body = json.loads(data._split(db, child)["body"])
            self.assertEqual(body["parent"]["split"], self.split)
            old = data.search_snapshot(db, self.split)
            new = data.search_snapshot(db, child)
            self.assertEqual(new, old | {"vocabulary_sha256": pin(self.csv)})
            self.assertEqual(snapshot_digest(new), result["search_digest"])
            for part in ("closed", "search"):
                before, after = [data._frames(db, key, part) for key in (self.split, child)]
                self.assertEqual(len(after), 4)
                self.assertEqual([f for f, _ in before], [f for f, _ in after])
                self.assertFalse({r for _, r in before} & {r for _, r in after})
            self.assertIsNone(db.execute("SELECT 1 FROM optimizer_runs").fetchone())
        with self.assertRaises(CorrectionError):
            self.run_correction()

    def test_substitution_after_pinning_blocks_publication(self):
        db_pin, manifest_pin = pin(self.catalog.file), pin(self.manifest)
        original = self.manifest.read_bytes()

        def expect_rejection():
            before = self.catalog.file.read_bytes(), self.manifest.read_bytes()
            with self.assertRaises(CorrectionError):
                publish(self.root, self.dest, self.split, self.profile, self.csv,
                        db_pin=db_pin, manifest_pin=manifest_pin)
            self.assertFalse(self.dest.exists())
            self.assertEqual(before, (self.catalog.file.read_bytes(), self.manifest.read_bytes()))

        # Keep the JSON and split semantically valid: only the byte pins differ.
        self.manifest.write_bytes(original + b"\n")
        self.assertNotEqual(pin(self.manifest), manifest_pin)
        expect_rejection()
        self.assertEqual(pin(self.catalog.file), db_pin)

        self.manifest.write_bytes(original)
        with self.catalog.open(True) as db:
            db.execute("PRAGMA application_id=412")
        self.assertNotEqual(pin(self.catalog.file), db_pin)
        expect_rejection()
        self.assertEqual(pin(self.manifest), manifest_pin)

    def test_exact_csv_and_parser(self):
        self.csv.write_bytes(self.csv.read_bytes().replace(b"\r\n", b"\n"))
        self.blocked()
        self.csv.write_bytes(b"name,category\nbow,77\n")
        self.set_profile()
        self.blocked()

    def test_label_then_image_substitution(self):
        original = self.manifest.read_bytes()
        manifest = json.loads(original)
        manifest["accepted"][0]["general_tags"] = ["other"]
        self.manifest.write_text(json.dumps(manifest))
        self.blocked()
        self.manifest.write_bytes(original)
        (self.root / "frames/4.png").write_bytes(png(25))
        self.blocked()

    def test_role_and_group_substitution(self):
        with self.catalog.open(True) as db:
            db.execute("DROP TRIGGER optimizer_split_frames_no_update")
            db.execute("UPDATE optimizer_split_frames SET part=CASE part WHEN 'search' THEN 'closed' ELSE 'search' END")
        self.blocked()
        with self.catalog.open(True) as db:
            db.execute("UPDATE optimizer_split_frames SET part=CASE part WHEN 'search' THEN 'closed' ELSE 'search' END")
            db.execute("UPDATE optimizer_split_frames SET group_key='other'")
        self.blocked()

    def test_reveal_or_extra_authority_blocks_copy(self):
        with self.catalog.open(True) as db:
            frame = data._frames(db, self.split, "closed")[0][0]
            data.reveal_identities(db, data._tokens(frame), source="test", reason="test")
        self.blocked()

    def test_unknown_grant_store_blocks_copy(self):
        with self.catalog.open(True) as db:
            db.execute("CREATE TABLE grants(token TEXT)")
            db.execute("INSERT INTO grants VALUES('private')")
        self.blocked()

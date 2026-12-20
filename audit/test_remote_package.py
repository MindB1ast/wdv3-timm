import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from audit.remote_package import CODE, ROOT, build_package
from audit.remote_package import CONFIG_PINS, REVISION_PATH, WD, YOLO, verify_before_delivery
from audit.test_dot_research_warmup import warmup_baseline, warmup_bounds
from audit.test_optimizer_data import png
from manager import optimizer_data as data
from manager.catalog import Catalog
from manager.optimizer_contract import snapshot_digest


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fixture(base, count=4, *, case=None):
    catalog = Catalog(base / "catalog")
    raw = {f"private-{i}.png": png(20 + i) for i in range(count + 2)}
    for name, content in raw.items():
        (base / name).write_bytes(content)
    labels = b"name,category\nbow,0\n"
    with catalog.open(True) as db:
        db.executemany("INSERT INTO optimizer_verified_pixels(image,pixel) VALUES(?,?)",
                       [(digest, data.image_identity(png(i))["pixel_sha256"])
                        for i, digest in enumerate(data.REVEALED_PILOT_IMAGE_SHA256)])
        data.reveal_identities(db, {("image", sha(raw["private-0.png"]))},
                               source="fixture", reason="analysis")
        frames = [dict(id=name, image_sha256=sha(content), label_status="none")
                  for name, content in raw.items()]
        split = data.seal_split(db, dict(schema_version=1, frames=frames, vocabulary_sha256=sha(labels)),
                                load_image=raw.__getitem__, closed_fraction=0.1)
        snapshot = data.search_snapshot(db, split)
    profile = warmup_baseline()
    profile["tagger"].update(model=WD, weights_sha256=sha(b"weights"), labels_sha256=sha(labels))
    for d in profile["detectors"]:
        content = d["name"].encode()
        (base / d["model_path"]).write_bytes(content)
        d["model_sha256"] = sha(content)
    if case is not None:
        steps = [{"type": name} for name in
                 ("pad_to_size", "resize", "center_crop", "maybe_to_tensor", "normalize")]
        configs = {
            "config.json": dict(architecture="caformer_b36", num_classes=1, tags=["bow"],
                                pretrained_cfg={"input_size": [3, 384, 384]}),
            "preprocess.json": dict(test=steps, val=steps),
            "tagger-source.json": dict(repo_id=WD),
        }
        documents = {name: json.dumps(value).encode() for name, value in configs.items()}
        case.enterContext(patch.dict(CONFIG_PINS, {k: sha(v) for k, v in documents.items()}))
    else:
        documents = {name: (ROOT / "models/taggers" / WD / name).read_bytes() for name in CONFIG_PINS}
    for name, content in {"model.safetensors": b"weights", "selected_tags.csv": labels, **documents}.items():
        (base / name).write_bytes(content)
    settings = dict(dataset_root=str(base), wd_models={WD: str(base)},
                    yolo_models={name: str(base / name) for name in YOLO.values()})
    return dict(catalog=str(base / "catalog"), split=split, snapshot_sha256=snapshot_digest(snapshot),
                baseline_profile=profile, bounds=warmup_bounds(), settings=settings), snapshot


class PilotTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def test_only_search_and_pins(self):
        job, snapshot = fixture(self.base, case=self)
        dest = self.base / "out"
        build_package(dest, pilot=job)
        manifest = (dest / "plan.json").read_bytes()
        self.assertNotIn(b"private-", manifest)
        self.assertNotIn(b"label_sha256", manifest)
        self.assertEqual({sha(p.read_bytes()) for p in (dest / "inputs").iterdir()},
                         {f["image_sha256"] for f in snapshot["frames"]})
        self.assertEqual(len(json.loads(manifest)["frames"]), 4)
        for name in [*YOLO.values(), "selected_tags.csv", "model.safetensors",
                     snapshot["frames"][0]["id"]]:
            path = self.base / name
            original = path.read_bytes()
            path.write_bytes(b"changed")
            with self.subTest(name=name), self.assertRaises(ValueError):
                build_package(self.base / "bad", pilot=job)
            path.write_bytes(original)

    def test_pinned_revision_without_private_cache_metadata(self):
        from audit import remote_cuda

        job, _ = fixture(self.base, case=self)
        revision = "a" * 40
        job["baseline_profile"]["tagger"]["preprocess"]["revision"] = revision
        source = self.base / REVISION_PATH
        source.parent.mkdir(parents=True)
        source.write_bytes(revision.encode() + b"\r\nprivate-cache-details\n")
        dest = self.base / "out"
        pin = build_package(dest, pilot=job)["plan_sha256"]
        target = dest / "models/wd" / REVISION_PATH
        self.assertEqual(target.read_bytes(), revision.encode() + b"\n")
        self.assertTrue(verify_before_delivery(dest, pin, job))
        with patch.object(remote_cuda, "ROOT", dest / "code"):
            remote_cuda.bundle(dest, pin)
            target.write_bytes(b"b" * 40 + b"\n")
            with self.assertRaises(remote_cuda.Blocked):
                remote_cuda.bundle(dest, pin)
        with self.assertRaisesRegex(ValueError, "delivery WD revision"):
            verify_before_delivery(dest, pin, job)
        source.write_bytes(b"c" * 40 + b"\n")
        with self.assertRaisesRegex(ValueError, "local WD revision"):
            build_package(self.base / "bad", pilot=job)

    def test_revision_requires_profile_pin_for_all_line_endings(self):
        job, _ = fixture(self.base, case=self)
        profile = job["baseline_profile"]["tagger"]["preprocess"]
        source = self.base / REVISION_PATH
        source.parent.mkdir(parents=True)
        revision = "a" * 40
        for i, ending in enumerate((b"\n", b"\r\n", b"")):
            with self.subTest(ending=ending):
                source.write_bytes(revision.encode() + ending)
                profile.pop("revision", None)
                dest = self.base / str(i)
                with self.assertRaisesRegex(ValueError, "missing from profile"):
                    build_package(dest, pilot=job)
                self.assertFalse(dest.exists())
                profile["revision"] = revision
                pin = build_package(dest, pilot=job)["plan_sha256"]
                self.assertEqual((dest/"models/wd"/REVISION_PATH).read_bytes(), revision.encode()+b"\n")
                profile["revision"] = None
                with self.assertRaisesRegex(ValueError, "missing from profile"):
                    verify_before_delivery(dest, pin, job)

    def test_reject_other_partitions_and_stale_pin(self):
        job, snapshot = fixture(self.base, case=self)
        with Catalog(job["catalog"]).open() as db:
            parts = dict(db.execute("SELECT part, frame_id FROM optimizer_split_frames WHERE split=?",
                                    (job["split"],)))
        for part in ("closed", "analysis"):
            (self.base / parts["search"]).write_bytes((self.base / parts[part]).read_bytes())
            with self.subTest(part=part), self.assertRaises(ValueError):
                build_package(self.base / "bad", pilot=job)
        with self.assertRaisesRegex(ValueError, "snapshot"):
            build_package(self.base / "bad", pilot=dict(job, snapshot_sha256="a" * 64))

    def test_fifth_search_frame(self):
        job, snapshot = fixture(self.base, 5, case=self)
        self.assertEqual(len(snapshot["frames"]), 5)
        with self.assertRaisesRegex(ValueError, "snapshot"):
            build_package(self.base / "bad", pilot=job)

    def test_delivery_rechecks_live_split_and_bundle(self):
        job, snapshot = fixture(self.base, case=self)
        dest = self.base / "out"
        pin = build_package(dest, pilot=job)["plan_sha256"]
        self.assertIs(verify_before_delivery(dest, pin, job), True)
        extra = dest / "models/unlisted"
        extra.write_bytes(b"not authorized")
        with self.assertRaisesRegex(ValueError, "unlisted"):
            verify_before_delivery(dest, pin, job)
        extra.unlink()
        for path in (next((dest / "inputs").iterdir()), dest / "models/wd/config.json",
                     self.base / "model.safetensors", self.base / snapshot["frames"][0]["id"]):
            original = path.read_bytes()
            path.write_bytes(b"x" * len(original))
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "hash"):
                verify_before_delivery(dest, pin, job)
            path.write_bytes(original)
        with Catalog(job["catalog"]).open(True) as db:
            data.reveal_identities(db, {("image", snapshot["frames"][0]["image_sha256"])},
                                   source="fixture", reason="analysis")
        with self.assertRaises(data.AccessDenied):
            verify_before_delivery(dest, pin, job)

    def test_reject_unreviewed_json_fields(self):
        job, _ = fixture(self.base, case=self)
        for name in CONFIG_PINS:
            path = self.base / name
            original = path.read_bytes()
            path.write_text(json.dumps(dict(json.loads(original), extra="not allowed")))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "unapproved"):
                build_package(self.base / "bad", pilot=job)
            path.write_bytes(original)


class CodePackageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.tree = self.base / "tree"
        for name in CODE:
            target = self.tree / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)

    def test_worktree_and_reproducibility(self):
        for name in (".env", "key.pem", "catalog.sqlite3", "comfy_unknown.py", "labels.txt"):
            (self.tree / name).write_bytes(b"excluded")
        first = build_package(self.base / "first", root=self.tree)
        name = "comfy_persistent_runtime.py"
        with (self.tree / name).open("ab") as stream:
            stream.write(b"\n# worktree only\n")
        dest = self.base / "second"
        second = build_package(dest, root=self.tree)
        self.assertNotEqual(first["plan_sha256"], second["plan_sha256"])
        self.assertEqual(second, build_package(self.base / "third", root=self.tree))
        self.assertEqual((dest / "code" / name).read_bytes(), (self.tree / name).read_bytes())
        manifest = (dest / "plan.json").read_bytes()
        self.assertEqual(second["plan_sha256"], hashlib.sha256(manifest).hexdigest())
        actual = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
        self.assertEqual(actual, {"plan.json", *json.loads(manifest)["files"]})
        self.assertFalse(any(b"excluded" == (dest / p).read_bytes() for p in actual))
        self.assertEqual(second["transfer_bytes"], sum((dest / p).stat().st_size for p in actual))

    def test_link_in_allowlist_blocks_publication(self):
        outside = self.base / "outside"
        outside.write_text("excluded")
        target = self.tree / CODE[0]
        target.unlink()
        os.link(outside, target)
        with self.assertRaises(ValueError):
            build_package(self.base / "out", root=self.tree)
        self.assertFalse((self.base / "out").exists())

    @unittest.skipUnless(sys.platform == "linux" and os.getenv("WDV3_CPU_IMPORT") == "1",
                         "requires isolated Linux CPU wheels")
    def test_isolated_linux_import(self):
        destination = self.base / "standalone"
        build_package(destination, root=self.tree)
        env = dict(HOME=str(self.base), PATH=os.defpath, OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        result = subprocess.run(
            [sys.executable, "-I", "-B", destination / "code/audit/remote_package_import.py",
             "--cpu-fixture"], cwd=self.base, env=env, text=True, capture_output=True, timeout=100)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("imported audit.remote_cuda\n", result.stdout)
        self.assertIn("verified CPU fixture", result.stdout)

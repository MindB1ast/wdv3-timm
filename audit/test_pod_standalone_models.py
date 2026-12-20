from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from audit import pod_standalone_models as models


class ModelDelivery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.src = self.root / "private-source"
        self.dst = self.root / "models"
        self.vit = self.src / "taggers/wd-vit-tagger-v3"
        self.ca = self.src / "taggers" / models.CA
        for folder, arch in ((self.vit, "vit_base_patch16_224"), (self.ca, "caformer_b36")):
            folder.mkdir(parents=True)
            cfg = dict(input_size=[3, 384, 384], mean=[0]*3, std=[1]*3, interpolation="bicubic")
            (folder / "config.json").write_text(json.dumps(dict(
                architecture=arch, pretrained_cfg=cfg, num_classes=1)))
            (folder / "selected_tags.csv").write_bytes(b"name,category\ncat,0\n")
            (folder / "pytorch_model.bin").write_bytes(b"bin")
        (self.vit / "model.safetensors").write_bytes(b"safe")
        (self.ca / "tagger-source.json").write_text(json.dumps(dict(repo_id=models.CA)))
        (self.ca / "preprocess.json").write_bytes(b'{"test":[{"type":"resize"}]}')
        (self.src / "yolo").mkdir()
        for role, name in models.YOLO.items():
            (self.src / "yolo" / name).write_bytes(role.encode())

    def synthetic_pins(self):
        return patch.dict(models.CA_PINS, {
            name: hashlib.sha256((self.ca / name).read_bytes()).hexdigest()
            for name in models.CA_PINS})

    def test_exact_delivery_and_revision(self):
        cache = self.ca / models.CACHE
        cache.parent.mkdir(parents=True)
        cache.write_bytes(b"a"*40 + b"\r\nprivate-source\n")
        (self.src / "yolo/foreign.pt").write_bytes(b"unrelated")
        with self.synthetic_pins(), patch.object(models, "BLOCK", 256):
            report = models.preview(self.src)
            self.assertFalse(self.dst.exists())
            expected = report["manifest_sha256"]
            self.assertEqual(report, models.assemble(self.src, self.dst, expected_manifest_sha256=expected))
            self.assertEqual(report, models.verify(self.dst, expected_manifest_sha256=expected))
        self.assertNotIn("private-source", json.dumps(report))
        self.assertEqual((self.dst / "wd" / models.CA / models.CACHE).read_bytes(), b"a"*40 + b"\n")
        self.assertEqual(report["taggers"][models.CA]["revision"], "a"*40)
        self.assertEqual(report["taggers"]["vit"]["weights_sha256"], hashlib.sha256(b"safe").hexdigest())
        self.assertEqual(report["taggers"][models.CA]["weights"], "pytorch_model.bin")
        self.assertFalse((self.dst / "wd/vit/pytorch_model.bin").exists())
        self.assertEqual(set(p.name for p in (self.dst / "yolo").iterdir()), set(models.YOLO.values()))

    def test_isolated_cli_and_mandatory_pin(self):
        expected = models.preview(self.src, model="vit", full_only=True)["manifest_sha256"]
        report = models.assemble(self.src, self.dst, model="vit", full_only=True,
                                 expected_manifest_sha256=expected)
        self.assertFalse(list((self.dst / "yolo").iterdir()))
        script = shutil.copyfile(models.__file__, self.root / "check.py")
        cmd = [sys.executable, "-IS", str(script), "verify", "--bundle", str(self.dst)]
        for pin in (None, "0"*64, report["manifest_sha256"]):
            args = cmd if pin is None else cmd + ["--expected-manifest-sha256", pin]
            result = subprocess.run(args, cwd=self.root, capture_output=True, timeout=30)
            if pin == report["manifest_sha256"]:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout), report)
            else:
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn(str(self.root).encode(), result.stdout + result.stderr)

    def test_reject_modified_missing_foreign_and_forged_manifest(self):
        expected = models.preview(self.src, model="vit")["manifest_sha256"]
        receipt = models.assemble(self.src, self.dst, model="vit", expected_manifest_sha256=expected)
        pin = receipt["manifest_sha256"]

        def refused(expected=pin):
            with self.assertRaises((ValueError, OSError)):
                models.verify(self.dst, expected_manifest_sha256=expected)

        for name in receipt["files"]:
            with self.subTest(name=name):
                path = self.dst / name
                saved = path.read_bytes()
                path.unlink()
                refused()
                path.write_bytes(b"x"*len(saved))
                refused()
                path.write_bytes(saved)
        extra = self.dst / "wd/vit/pytorch_model.bin"
        extra.write_bytes(b"inactive")
        refused()
        extra.unlink()
        extra.mkdir()
        refused()
        extra.rmdir()
        manifest = self.dst / models.MANIFEST
        changed = json.loads(manifest.read_bytes())
        changed["files"]["../escape"] = {}
        manifest.write_bytes(models._encode(changed))
        refused()
        refused(hashlib.sha256(manifest.read_bytes()).hexdigest())

    def test_source_pins_and_destination(self):
        with self.assertRaises(ValueError):
            models.preview(self.src, model="caformer")
        with self.synthetic_pins():
            (self.ca / "preprocess.json").write_bytes(b'{"test":[1]}')
            with self.assertRaises(ValueError):
                models.preview(self.src)
        pin = models.preview(self.src, model="vit")["manifest_sha256"]
        for dest in (self.root, self.src / "nested", self.src / "../escape",
                     Path(models.__file__).resolve().parents[1] / "forbidden-models"):
            with self.assertRaises(ValueError):
                models.assemble(self.src, dest, model="vit", expected_manifest_sha256=pin)
        for invalid in (None, "", "0"*64, "Z"*64):
            with self.assertRaises(ValueError):
                models.assemble(self.src, self.dst, model="vit", expected_manifest_sha256=invalid)
            self.assertFalse(self.dst.exists())
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            models.main(["assemble", "--source", str(self.src), "--bundle", str(self.dst)])
        (self.vit / "model.safetensors").unlink()
        with self.assertRaises(ValueError):
            models.assemble(self.src, self.dst, model="vit", expected_manifest_sha256=pin)
        self.assertFalse(self.dst.exists())

    def test_unapproved_metadata_and_duplicate_keys(self):
        for name, content in (("preprocess.json", b'{"test":[{"type":"resize"}]}'),
                              ("tagger-source.json", json.dumps({"repo_id": models.VIT}).encode())):
            path = self.vit / name
            path.write_bytes(content)
            with self.assertRaises(ValueError) as caught:
                models.preview(self.src, model="vit")
            self.assertEqual(caught.exception.model_reason, "unapproved")
            path.unlink()
        cfg = self.vit / "config.json"
        cfg.write_bytes(cfg.read_bytes().replace(b'"mean":', b'"mean": null, "mean":'))
        with self.assertRaises(ValueError) as caught:
            models.preview(self.src, model="vit")
        self.assertEqual(caught.exception.model_reason, "duplicate_key")

    def test_windows_namespaces(self):
        for path in (r"\\host\share\x", r"\\?\C:\models", r"\\.\C:\models",
                     "//?/UNC/host/share", r"\??\C:\models", r"\\?\Volume{abc}\x"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                models._local_windows(path)
        models._local_windows(r"C:\models")
        models._local_windows("models")

    def test_separate_detectors_and_safe_diagnostics(self):
        yolo = self.root / "private-detectors"
        shutil.copytree(self.src / "yolo", yolo)
        with self.synthetic_pins():
            baseline = models.preview(self.src, model="caformer")
            for name in models.YOLO.values():
                os.link(self.src / "yolo" / name, self.root / name)
            args = ["preview", "--source", str(self.src), "--model", "caformer"]
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(models.main(args), 1)
            self.assertEqual(json.loads(out.getvalue()), dict(
                ok=False, error="ValueError", stage="person", reason="hardlink"))
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(models.main(args + ["--yolo-source", str(yolo)]), 0)
            self.assertEqual(json.loads(out.getvalue()), baseline)
            options = dict(model="caformer", yolo_source=yolo,
                           expected_manifest_sha256=baseline["manifest_sha256"])
            with self.assertRaises(ValueError):
                models.assemble(self.src, yolo / "nested", **options)
            with self.assertRaises(ValueError):
                models.assemble(self.src, self.dst, full_only=True, **options)
            self.assertFalse(self.dst.exists())
            self.assertEqual(models.assemble(self.src, self.dst, **options), baseline)
            os.link(yolo / models.YOLO["face"], self.root / "linked")
            with self.assertRaises(ValueError) as caught:
                models.preview(self.src, model="caformer", yolo_source=yolo)
            self.assertEqual(caught.exception.model_stage, "face")
            self.assertEqual(caught.exception.model_reason, "hardlink")
            with self.assertRaises(ValueError):
                models.preview(self.src, model="caformer", yolo_source=yolo / "../private-detectors")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                models.main(args + ["--full-only", "--yolo-source", str(yolo)])

    def test_links_and_open_file_substitution(self):
        path = self.vit / "model.safetensors"
        alias = self.root / "alias"
        os.link(path, alias)
        with self.assertRaises(ValueError):
            models.preview(self.src, model="vit")
        alias.unlink()
        alias.write_bytes(path.read_bytes())
        real_open = os.open

        def substitute(name, flags):
            return real_open(alias if name == path else name, flags)

        with patch.object(models.os, "open", substitute), self.assertRaises(ValueError):
            models.preview(self.src, model="vit")

    def test_symlink_ancestor_and_optional_file(self):
        link = self.root / "via"
        try:
            link.symlink_to(self.src, target_is_directory=True)
        except OSError:
            self.skipTest("directory symlinks unavailable")
        with self.assertRaises(ValueError):
            models.preview(link, model="vit")
        with self.assertRaises(ValueError):
            models.preview(self.src, model="vit", yolo_source=link / "yolo")
        (self.vit / "preprocess.json").symlink_to(self.root / "absent")
        with self.assertRaises(ValueError):
            models.preview(self.src, model="vit")

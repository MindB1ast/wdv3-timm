"""Small local byte fixtures; no model runtime required."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from audit import pod_model_pack as pack


def entry(path):
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class ModelPackTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.release, self.models = root / "release", root / "models"
        self.source = self.release / "app/server/main.py"
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(b"pass")
        self.expected = {"app/server/main.py": self.source}
        files = {}
        ca = "wd/animetimm/caformer_b36.dbv4-full"
        for name in ("config.json", "preprocess.json", "tagger-source.json", "selected_tags.csv",
                     "model.safetensors", "person_yolov8s-seg.pt", "face_yolov9c.pt"):
            key = ("yolo" if name.endswith(".pt") else ca) + "/" + name
            path = self.models / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            files[key] = entry(path)
            self.expected["models/" + key] = path
        self.weight = self.models / ca / "model.safetensors"
        cache = ca + "/.cache/huggingface/download/config.json.metadata"
        (self.models / cache).parent.mkdir(parents=True)
        (self.models / cache).write_bytes(b"metadata")
        files[cache] = entry(self.models / cache)
        self.code_manifest = self.release / "standalone.json"
        self.model_manifest = self.models / "models.json"
        self.code_manifest.write_text(json.dumps({"sources": {"server/main.py": entry(self.source)},
                                                  "wheels": {"unavailable": {}}}))
        self.model_manifest.write_text(json.dumps({"files": files}))
        self.expected["models/models.json"] = self.model_manifest
        self.enterContext(patch.object(pack, "RELEASE_SHA256", entry(self.code_manifest)["sha256"]))
        self.enterContext(patch.object(pack, "MODELS_SHA256", entry(self.model_manifest)["sha256"]))

    def prepare(self, check=lambda: None):
        return pack.prepare(self.release, self.models, check)

    def test_exact_payload_and_no_cached_success(self):
        self.source.with_name("private.py").write_bytes(b"private")
        self.weight.with_name("unrelated.bin").write_bytes(b"other")
        self.assertEqual(self.prepare(), {
            name: (path, path.stat().st_size, entry(path)["sha256"])
            for name, path in self.expected.items()
        })
        for path in (self.code_manifest, self.model_manifest, self.source, self.weight):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(original[::-1])
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    self.prepare()
                path.write_bytes(original)
        self.weight.unlink()
        with self.assertRaises(FileNotFoundError):
            self.prepare()

    def test_hardlink_rejected_even_for_identical_content(self):
        self.weight.with_name("alias").hardlink_to(self.weight)
        with self.assertRaises(ValueError):
            self.prepare()

    def test_linked_directory_rejected(self):
        folder = self.source.parent
        target = folder.rename(self.release / "outside")
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(target), str(folder))
        else:
            folder.symlink_to(target, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.prepare()

    def test_replacement_during_later_read(self):
        def replace():
            self.source.write_bytes(b"changed")

        self.during_weight(replace, ValueError, "sidecar input changed")

    def test_cancel_inside_weight(self):
        def cancel():
            raise InterruptedError("cancelled")

        self.during_weight(cancel, InterruptedError, "cancelled")

    def during_weight(self, action, error, message):
        read = pack.verify._read
        blocks = 0
        reading_weight = False

        def observe(path, *args, **kwargs):
            nonlocal reading_weight
            reading_weight = path == self.weight
            return read(path, *args, **kwargs)

        def check():
            nonlocal blocks
            if reading_weight:
                blocks += 1
                if blocks == 2:
                    action()

        with patch.object(pack.verify, "BLOCK", 6), patch.object(pack.verify, "_read", observe):
            with self.assertRaisesRegex(error, message):
                self.prepare(check)

"""Offline tests: real source imports and byte fixtures, no installation or CUDA calls."""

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

from audit import pod_standalone_bundle as bundle


class StandaloneImportTests(unittest.TestCase):
    def test_real_entry_imports_from_sources_only(self):
        with tempfile.TemporaryDirectory() as temp:
            app = Path(temp).resolve()
            for name in bundle.SOURCES:
                target = app / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(bundle.cuda.REPO_ROOT / name, target)

            # -I -S excludes PYTHONPATH, site packages and editable checkout hooks.
            probe = """
import sys
from pathlib import Path

app = Path.cwd().resolve()
checkout = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(app))
assert checkout not in {Path(p).resolve() for p in sys.path}, sys.path

import wdv3_server.standalone
import wdv3_server.tenant_series
from manager.optimizer_contract import validate_profile

for name, module in sys.modules.copy().items():
    if name.startswith(("wdv3_server.", "Scripts.", "manager.")):
        assert Path(module.__file__).resolve().is_relative_to(app), name
"""
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-B", "-c", probe, str(bundle.cuda.REPO_ROOT)],
                cwd=app, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)


class StandaloneBundleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.out = self.root / "output"
        self.wheels = self.root / "wheelhouse"
        self.wheels.mkdir()
        self.repo = self.root / "repo"
        for name in bundle.SOURCES:
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"# reviewed fixture\n")
        for name in (".env", "profile.json", "model.pt", "state.sqlite", "input.jpg"):
            (self.repo / name).write_bytes(b"private")
        self.lock = self.repo / "audit" / bundle.cuda.LOCK_NAME
        self.lock.parent.mkdir()
        data = bundle.cuda._load_lock()[0]
        for name, entry in data["wheels"].items():
            payload = name.encode()
            (self.wheels / entry[0]).write_bytes(payload)
            entry[1] = hashlib.sha256(payload).hexdigest()
        self.lock.write_text(json.dumps(data), encoding="utf-8")
        repo = patch.object(bundle.cuda, "REPO_ROOT", self.repo)
        repo.start()
        self.addCleanup(repo.stop)

    def build(self):
        return bundle.assemble(self.out, self.wheels)["manifest_sha256"]

    def verify(self, pin):
        return bundle.verify(self.out, expected_manifest_sha256=pin)

    def test_self_contained_and_reproducible(self):
        pin = self.build()
        self.assertEqual(self.verify(pin)["wheels"], 72)
        self.assertEqual({p.relative_to(self.out / "app").as_posix()
                          for p in (self.out / "app").rglob("*") if p.is_file()},
                         {*bundle.cuda.ALLOWLIST, "wdv3_server/standalone.py",
                          "wdv3_server/tenant_series.py"})
        self.assertEqual({p.name for p in self.out.iterdir()},
                         {"app", "wheels", bundle.REQUIREMENTS, bundle.MANIFEST})
        self.assertNotIn(str(self.root).encode(), (self.out / bundle.MANIFEST).read_bytes())
        again = bundle.assemble(self.root / "second", self.wheels,
                                expected_manifest_sha256=pin)
        self.assertEqual(again["manifest_sha256"], pin)
        self.wheels.rename(self.root / "removed")
        (self.repo / bundle.ENTRY).unlink()
        self.assertTrue(self.verify(pin)["ok"])

    def test_series_entry_and_runtime_dependencies(self):
        pin = self.build()
        manifest = json.loads((self.out / bundle.MANIFEST).read_bytes())
        self.assertEqual(manifest["series_entry"], "wdv3_server.tenant_series")
        self.assertNotIn("wdv3_server/tenant_series.py", bundle.cuda.ALLOWLIST)
        for module in ("tenant_series", "standalone", "cuda_service", "runtime",
                       "archive_stream", "contract", "inference", "journal",
                       "manifest", "resident_models"):
            self.assertIn(f"wdv3_server/{module}.py", manifest["sources"])
        self.assertIn("manager/optimizer_contract.py", manifest["sources"])
        self.assertIn("Scripts/low_ram_monitor.py", manifest["sources"])
        self.assertTrue({"torch", "starlette", "uvicorn"} <= manifest["wheels"].keys())
        for module in ("tenant_series", "cuda_preview", "report_preview", "report_preview_route"):
            with self.subTest(module=module):
                rel = f"wdv3_server/{module}.py"
                self.assertIn(rel, manifest["sources"])
                path = self.out / "app" / rel
                path.unlink()
                try:
                    with self.assertRaises(ValueError):
                        self.verify(pin)
                finally:
                    shutil.copyfile(self.repo / rel, path)
        self.assertTrue(self.verify(pin)["ok"])

    def test_missing_entry_or_bad_wheel_never_published(self):
        wheel = next(self.wheels.iterdir())
        wheel.write_bytes(b"substitution")
        with self.assertRaises(ValueError):
            self.build()
        (self.repo / bundle.ENTRY).unlink()
        with self.assertRaises(OSError):
            self.build()
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob(".standalone-*")))

    def test_exact_trees_and_links(self):
        extra = self.wheels / "unused.whl"
        extra.touch()
        with self.assertRaises(ValueError):
            self.build()
        extra.unlink()
        pin = self.build()
        for name in ("app/.env", "wheels/token", "app/manager/profile.json"):
            path = self.out / name
            path.touch()
            with self.assertRaises(ValueError):
                self.verify(pin)
            path.unlink()
        empty = self.out / "app" / "unused"
        empty.mkdir()
        with self.assertRaises(ValueError):
            self.verify(pin)
        empty.rmdir()
        os.link(self.out / "app" / bundle.ENTRY, self.root / "alias")
        with self.assertRaises(ValueError):
            self.verify(pin)

    def test_substitution(self):
        pin = self.build()
        for bad in (None, "", "0" * 64):
            with self.assertRaises(ValueError):
                self.verify(bad)
        for path in (self.out / bundle.REQUIREMENTS, next((self.out / "wheels").iterdir()),
                     self.out / bundle.MANIFEST, self.out / "app" / bundle.ENTRY,
                     self.out / "app" / bundle.SERIES_ENTRY):
            original = path.read_bytes()
            path.write_bytes(b"X" + original[1:])
            with self.assertRaises(ValueError):
                self.verify(pin)
            path.write_bytes(original)
        (self.repo / bundle.ENTRY).write_bytes(b"# changed\n")
        other = self.root / "other"
        bundle.assemble(other, self.wheels)
        with self.assertRaises(ValueError):
            bundle.verify(other, expected_manifest_sha256=pin)

    def test_linked_source_directory_refused_even_with_identical_bytes(self):
        source = self.repo / "wdv3_server"
        moved = self.root / "elsewhere"
        source.rename(moved)
        try:
            source.symlink_to(moved, target_is_directory=True)
        except OSError:
            self.skipTest("directory symlinks unavailable")
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.out.exists())

    def test_lock_rejected_before_copy(self):
        original = json.loads(self.lock.read_bytes())
        for field, value in (("cuda", "12.8"), ("python", "3.12")):
            self.lock.write_text(json.dumps(dict(original, **{field: value})), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.build()
        entry = next(iter(original["wheels"].values()))
        entry[0] = "../" + entry[0]
        self.lock.write_text(json.dumps(original), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.out.exists())

    def test_incompatible_host_refused_before_importing_torch(self):
        with patch.object(bundle.sys, "platform", "win32"), self.assertRaises(ValueError):
            bundle.check_runtime()

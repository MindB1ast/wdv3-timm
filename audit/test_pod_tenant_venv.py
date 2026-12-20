"""Synthetic venv trees only; no interpreter or installation is run."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from audit.pod_tenant_venv import VENV_DIGEST_SOURCE, venv_digest


@unittest.skipUnless(sys.platform == "linux", "Linux descriptor and procfs checks")
class VenvDigestTests(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = base / "venv"
        self.root.mkdir(mode=0o700)
        (self.root / "lib").mkdir(mode=0o700)
        (self.root / "bin").mkdir(mode=0o700)
        self.python = self.root / "bin/python"
        self.python.write_bytes(b"not executable code")
        self.python.chmod(0o700)
        self.cfg = self.root / "pyvenv.cfg"
        self.cfg.write_bytes(b"cfg")
        self.cfg.chmod(0o600)
        self.link = self.root / "lib64"
        self.link.symlink_to("lib")

    def test_exact_source_and_tree_semantics(self):
        scope = {}
        exec(VENV_DIGEST_SOURCE, scope)
        pin = venv_digest(self.root)
        self.assertRegex(pin, r"^[0-9a-f]{64}$")
        self.cfg.unlink()
        self.cfg.write_bytes(b"cfg")
        self.cfg.chmod(0o600)
        self.assertEqual(scope["venv_digest"](self.root), pin)
        self.cfg.write_bytes(b"Cfg")
        self.assertNotEqual(venv_digest(self.root), pin)
        self.cfg.write_bytes(b"cfg")
        self.cfg.chmod(0o640)
        self.assertNotEqual(venv_digest(self.root), pin)
        self.cfg.chmod(0o600)
        extra = self.root / "lib/empty"
        extra.mkdir(mode=0o700)
        added = venv_digest(self.root)
        self.assertNotEqual(added, pin)
        extra = extra.rename(extra.with_name("renamed"))
        self.assertNotEqual(venv_digest(self.root), added)
        extra.rmdir()
        self.link.unlink()
        self.assertNotEqual(venv_digest(self.root), pin)

    def test_aliases_and_special_files(self):
        extra = self.root / "lib/alias"
        for create in (lambda: os.mkfifo(extra), lambda: extra.symlink_to("lib"),
                       lambda: extra.hardlink_to(self.python)):
            create()
            with self.assertRaises(ValueError):
                venv_digest(self.root)
            extra.unlink()
        self.link.unlink()
        for target in ("./lib", "../lib", str(self.root / "lib")):
            self.link.symlink_to(target)
            with self.assertRaises(ValueError):
                venv_digest(self.root)
            self.link.unlink()
        self.python.unlink()
        self.python.symlink_to("/usr/bin/python3")
        with self.assertRaises(ValueError):
            venv_digest(self.root)

    def test_previous_file_changed_during_walk(self):
        original = os.listdir

        def mutate(path):
            entries = original(path)
            if not entries:  # lib follows bin in byte order
                self.python.write_bytes(b"replacement")
            return entries

        with patch.object(os, "listdir", side_effect=mutate), self.assertRaises(ValueError):
            venv_digest(self.root)

    def test_replacement_at_open(self):
        original = os.open

        def replace(path, flags, **kwargs):
            if path == b"python":
                self.python.rename(self.root / "old")
                self.python.write_bytes(b"replacement")
            return original(path, flags, **kwargs)

        with patch.object(os, "open", side_effect=replace), self.assertRaises(ValueError):
            venv_digest(self.root)

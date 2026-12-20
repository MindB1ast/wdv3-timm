"""Synthetic trees and the real installer contract, without importing it."""

import ast
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from audit import pod_tenant_check_bundle as bundle


NAMES = ("pod_cuda_image.py", "pod_cuda_linux.lock", "pod_standalone_bundle.py",
         "pod_standalone_models.py", "pod_tenant_install.py", "remote_package.py")


class InstallerContract(unittest.TestCase):
    def test_real_files_literal(self):
        installer = Path(__file__).with_name("pod_tenant_install.py")
        tree = ast.parse(installer.read_text(encoding="utf-8"))
        values = [ast.literal_eval(node.value) for node in tree.body
                  if isinstance(node, ast.Assign) and len(node.targets) == 1
                  and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "FILES"]
        self.assertEqual(values, [NAMES])
        self.assertEqual(bundle.FILES, NAMES)


class CheckBundle(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        self.source = base / "repo" / "audit"
        self.source.mkdir(parents=True)
        self.root = base / "release"
        self.audit = self.root / "check" / "audit"
        self.record = self.root / "check.sha256"
        self.files = {name: f"# {name}\r\nraise AssertionError\r\n".encode()
                      for name in NAMES}
        self.files["pod_tenant_install.py"] += f"FILES = {NAMES!r}\r\n".encode()
        for name, data in self.files.items():
            (self.source / name).write_bytes(data)
        (self.source / "__init__.py").write_bytes(b"raise AssertionError")
        source = patch.object(bundle, "SOURCE", self.source)
        source.start()
        self.addCleanup(source.stop)

    def test_exact_bytes_order_and_separate_pin(self):
        output = StringIO()
        with redirect_stdout(output):
            bundle.main(["build", str(self.root)])
        expected = b"".join(sha256(data).hexdigest().encode() + b"  audit/" +
                            name.encode() + b"\n" for name, data in self.files.items())
        pin = sha256(expected).hexdigest()
        self.assertEqual(output.getvalue(), pin + "\n")
        self.assertEqual(self.record.read_bytes(), expected)
        self.assertEqual(set(self.root.iterdir()), {self.record, self.audit.parent})
        self.assertEqual(list(self.audit.parent.iterdir()), [self.audit])
        self.assertEqual({p.name: p.read_bytes() for p in self.audit.iterdir()}, self.files)
        for name, data in self.files.items():
            self.assertEqual((self.source / name).read_bytes(), data)
        if os.name == "posix":
            for path in (self.root, self.audit.parent, self.audit):
                self.assertEqual(path.stat().st_mode & 0o777, 0o700)
        bundle.main(["verify", str(self.root), pin])

    def test_verify_requires_original_pin_and_canonical_record(self):
        pin = bundle.build(self.root)
        record = self.record.read_bytes()
        for bad in ("", pin.upper(), pin + "\n", "0" * 64, str(self.record)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bundle.verify(self.root, bad)
        for data in (record.replace(b"\n", b"\r\n"), record.replace(b"audit/", b"../"),
                     b"".join(reversed(record.splitlines(keepends=True)))):
            self.record.write_bytes(data)
            with self.assertRaises(ValueError):
                bundle.verify(self.root, sha256(data).hexdigest())
        (self.audit / NAMES[0]).write_bytes(b"replacement")
        self.record.write_bytes(record)
        with self.assertRaises(ValueError):
            bundle.verify(self.root, pin)
        self.record.write_bytes(record.replace(sha256(self.files[NAMES[0]]).hexdigest().encode(),
                                               sha256(b"replacement").hexdigest().encode()))
        with self.assertRaises(ValueError):
            bundle.verify(self.root, pin)

    def test_existing_or_internal_output_and_contract_drift(self):
        with self.assertRaises(ValueError):
            bundle.build(self.source.parent / "release")
        self.assertFalse((self.source.parent / "release").exists())
        self.root.mkdir()
        with self.assertRaises(FileExistsError):
            bundle.build(self.root)
        self.root.rmdir()
        (self.source / "pod_tenant_install.py").write_text(
            f"FILES = {NAMES[::-1]!r}", encoding="ascii")
        with self.assertRaises(ValueError):
            bundle.build(self.root)
        self.assertFalse(self.root.exists())

    def test_extra_entries_missing_file_and_hardlinks(self):
        pin = bundle.build(self.root)
        for folder in (self.root, self.audit.parent, self.audit):
            extra = folder / "__pycache__"
            extra.mkdir()
            with self.assertRaises(ValueError):
                bundle.verify(self.root, pin)
            extra.rmdir()
        alias = self.root.parent / "alias"
        for path in (self.record, self.audit / NAMES[0]):
            os.link(path, alias)
            with self.assertRaises(ValueError):
                bundle.verify(self.root, pin)
            alias.unlink()
        (self.audit / NAMES[0]).unlink()
        with self.assertRaises(ValueError):
            bundle.verify(self.root, pin)

    def test_invalid_paths_rejected_before_io(self):
        bad = ["release", "C:release", r"\release", r"\\host\share\release",
               "//host/share/release", r"\\?\C:\release", r"\\.\C:\release",
               r"\\?\UNC\host\share\release", str(self.root / ".." / "other"),
               str(self.root) + ":stream", str(self.root / "sub:stream" / "other")]
        if os.name == "nt":
            bad.extend(str(self.root / name) for name in ("NUL", "con.txt", "COM1", "aux .py"))
        with patch.object(Path, "lstat", side_effect=AssertionError("unexpected filesystem access")):
            for path in bad:
                with self.subTest(path=path):
                    with self.assertRaises(ValueError):
                        bundle.build(path)
                    with self.assertRaises(ValueError):
                        bundle.verify(path, "a" * 64)

    @unittest.skipUnless(os.name == "posix", "POSIX staging permissions")
    def test_private_staging_under_shared_ancestor(self):
        shared = self.root.parent / "shared"
        shared.mkdir()
        shared.chmod(0o1777)
        private = shared / "operator"
        private.mkdir(mode=0o700)
        release = private / "release"
        pin = bundle.build(release)
        bundle.verify(release, pin)
        (release / "check").chmod(0o770)
        with self.assertRaises(ValueError):
            bundle.verify(release, pin)

    @unittest.skipUnless(os.name == "nt", "Windows junction")
    def test_junction_without_symlink_privilege(self):
        import _winapi

        target = self.root.parent / "target"
        target.mkdir()
        alias = self.root.parent / "junction"
        _winapi.CreateJunction(str(target), str(alias))
        self.addCleanup(alias.rmdir)
        self.assertTrue(alias.samefile(target))
        with self.assertRaises(ValueError):
            bundle.build(alias / "release")
        self.assertFalse((target / "release").exists())
        pin = bundle.build(target / "release")
        with self.assertRaises(ValueError):
            bundle.verify(alias / "release", pin)
        audit = target / "release" / "check" / "audit"
        moved = target / "moved"
        audit.rename(moved)
        _winapi.CreateJunction(str(moved), str(audit))
        self.addCleanup(audit.rmdir)
        self.assertTrue(audit.samefile(moved))
        with self.assertRaises(ValueError):
            bundle.verify(target / "release", pin)

    def test_linked_source_or_output_parent(self):
        alias = self.root.parent / "alias"
        try:
            alias.symlink_to(self.root.parent, target_is_directory=True)
        except OSError as error:
            self.skipTest(str(error))
        with self.assertRaises(ValueError):
            bundle.build(alias / "release")
        alias.unlink()
        source = self.source / NAMES[0]
        source.rename(alias)
        source.symlink_to(alias)
        with self.assertRaises(ValueError):
            bundle.build(self.root)
        self.assertFalse(self.root.exists())

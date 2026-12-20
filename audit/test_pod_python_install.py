"""Small synthetic packs only; no pip, GPU, downloads or WSL."""

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from audit import pod_python_install as installer


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archive(path, extras=()):
    with tarfile.open(path, "w:gz") as tar:
        for name, kind, target in [
                ("python/bin/python3.11", tarfile.REGTYPE, ""),
                ("python/share/terminfo/a/adm1178", tarfile.REGTYPE, ""),
                *extras]:
            item = tarfile.TarInfo(name)
            item.type = kind
            item.linkname = target
            item.mode = 0o775 if name.endswith("python3.11") else 0o664
            item.size = 1 if item.isfile() else 0
            tar.addfile(item, io.BytesIO(b"x"))


class InstallerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.pack = self.root / "pack"
        self.out = self.root / "new"
        (self.pack / "wheels").mkdir(parents=True)
        (self.pack / "install.py").write_bytes(b"fixture")
        self.wheel = self.pack / "wheels/example_lib-1.0-py3-none-any.whl"
        self.wheel.write_bytes(b"wheel")
        self.lock = self.pack / installer.LOCK
        self.lock.write_bytes(f"example-lib==1.0 --hash=sha256:{digest(b'wheel')}\n".encode())
        self.tar = self.pack / "python.tar.gz"
        archive(self.tar)
        self.files = {p.relative_to(self.pack).as_posix(): digest(p.read_bytes())
                      for p in (self.tar, self.wheel, self.lock, self.pack / "install.py")}
        self.sha = self.write_manifest()

    def write_manifest(self):
        raw = json.dumps({"schema": "wdv3-python-cu126-v1", "release_sha256": "a" * 64,
                          "files": self.files}).encode()
        (self.pack / "manifest.json").write_bytes(raw)
        return digest(raw)

    def test_exact_pack_and_hashes(self):
        with self.assertRaises(ValueError):
            installer.manifest(self.pack, "0" * 64)
        extra = self.pack / "wheels/cache"
        extra.mkdir()
        with self.assertRaises(ValueError):
            installer.manifest(self.pack, self.sha)
        extra.rmdir()
        self.files["wheels/../x.whl"] = "0" * 64
        with self.assertRaises(ValueError):
            installer.manifest(self.pack, self.write_manifest())
        self.wheel.write_bytes(b"tampered")
        self.out.mkdir()
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            installer.stage_pack(self.pack, self.out, self.files)

    def test_pip_instructions_and_unlocked_wheels_rejected(self):
        for i, line in enumerate([b"--find-links https://example.invalid", b"-r other",
                                  b"example-lib @ file:///tmp/x", b"",
                                  b"wrong==1 --hash=sha256:" + b"0" * 64]):
            with self.subTest(line=line):
                self.lock.write_bytes(line)
                self.files[installer.LOCK] = digest(line)
                stage = self.root / str(i)
                stage.mkdir()
                with self.assertRaises(ValueError):
                    installer.stage_pack(self.pack, stage, self.files)

    def test_no_overwrite_or_output_in_pack(self):
        self.out.mkdir()
        sentinel = self.out / "existing"
        sentinel.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            installer.install(self.pack, self.sha, self.out, False)
        self.assertEqual(sentinel.read_bytes(), b"keep")
        with self.assertRaises(ValueError):
            installer.install(self.pack, self.sha, self.pack / "new", False)

    def test_unsafe_archive_members(self):
        for i, entry in enumerate([
                ("python/../../outside", tarfile.REGTYPE, ""),
                ("/absolute", tarfile.REGTYPE, ""),
                ("python/bin/python3.11", tarfile.REGTYPE, ""),
                ("python/fifo", tarfile.FIFOTYPE, ""),
                ("python/link", tarfile.LNKTYPE, "python/bin/python3.11"),
                ("python/bin/link", tarfile.SYMTYPE, "../../outside"),
                ("python/bin/link", tarfile.SYMTYPE, "/tmp"),
        ]):
            with self.subTest(entry=entry):
                archive(self.tar, [entry])
                with self.assertRaises(ValueError):
                    installer.unpack(self.tar, self.root / str(i))
        self.assertFalse((self.root / "outside").exists())

    @unittest.skipUnless(os.name == "posix", "Linux symlinks and permissions")
    def test_real_link_shapes_and_modes(self):
        archive(self.tar, [
            ("python/bin/python3", tarfile.SYMTYPE, "python3.11"),
            ("python/bin/python", tarfile.SYMTYPE, "python3"),
            ("python/share/terminfo/1/1178", tarfile.SYMTYPE, "../a/adm1178"),
        ])
        exe = installer.unpack(self.tar, self.out)
        self.assertEqual(exe.stat().st_mode & 0o7777, 0o700)
        self.assertEqual((exe.parent / "python").resolve(), exe)
        term = self.out / "python/share/terminfo/1/1178"
        self.assertEqual(os.readlink(term), "../a/adm1178")
        self.assertEqual(term.stat().st_mode & 0o7777, 0o600)

    @unittest.skipUnless(os.name == "posix", "Linux filesystem")
    def test_link_parent_and_pack_symlink_refused(self):
        archive(self.tar, [("python/alias", tarfile.SYMTYPE, "bin"),
                           ("python/alias/new", tarfile.REGTYPE, "")])
        with self.assertRaises(FileExistsError):
            installer.unpack(self.tar, self.out)
        self.assertFalse((self.out / "python/bin/new").exists())
        self.files["python.tar.gz"] = digest(self.tar.read_bytes())
        self.wheel.unlink()
        self.wheel.symlink_to(self.lock)
        with self.assertRaisesRegex(ValueError, "regular pack file"):
            installer.stage_pack(self.pack, self.out, self.files)

    @patch.dict(os.environ, {"PIP_INDEX_URL": "bad", "PYTHONPATH": "bad"})
    @patch.object(installer.subprocess, "run")
    def test_offline_steps(self, run):
        installer.setup(self.root / "python", self.out, self.pack, True)
        create, install, check, probe = run.call_args_list
        self.assertIn("--copies", create.args[0])
        for flag in ("--no-index", "--no-cache-dir", "--no-deps", "--require-hashes"):
            self.assertIn(flag, install.args[0])
        self.assertEqual(check.args[0][-2:], ["pip", "check"])
        self.assertEqual(probe.args[0][-1], "cuda")
        for call in run.call_args_list:
            self.assertTrue(call.kwargs["check"])
            env = call.kwargs["env"]
            self.assertEqual(env["PIP_CONFIG_FILE"], os.devnull)
            self.assertNotIn("PYTHONPATH", env)
            self.assertNotIn("PIP_INDEX_URL", env)

    @unittest.skipUnless(os.name == "posix", "Linux filesystem")
    @patch.object(installer.subprocess, "run")
    def test_no_cuda_fallback_and_cleanup(self, run):
        run.side_effect = [None, None, None, subprocess.CalledProcessError(1, "cuda")]
        with self.assertRaises(subprocess.CalledProcessError):
            installer.install(self.pack, self.sha, self.out, True)
        self.assertFalse(self.out.exists())
        run.side_effect = None
        report = installer.install(self.pack, self.sha, self.out, False)
        self.assertEqual(report["cuda_smoke"], "unverified")
        self.assertEqual(run.call_args.args[0][-1], "imports")
        self.assertEqual({p.name for p in self.out.iterdir()}, {"python"})

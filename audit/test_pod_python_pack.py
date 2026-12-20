"""Byte fixtures only; no Python distribution, CUDA or installation needed."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from audit import pod_python_pack as pack
from audit import pod_standalone_bundle as standalone


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PythonPackTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.release = root / "release"
        self.output = root / "pack"
        self.runtime = root / "runtime"
        self.runtime.write_bytes(b"runtime")
        installer = root / "installer.py"
        installer.write_bytes(b"# installer\r\n")
        self.enterContext(patch.object(pack, "INSTALLER", installer))
        self.wheels = self.release / "wheels"
        self.wheels.mkdir(parents=True)
        pins, _ = standalone._policy()
        for name, pin in pins.items():
            path = self.wheels / pin["file"]
            path.write_bytes(name.encode())
            pin["sha256"] = digest(path)
        self.enterContext(patch.object(standalone.cuda, "_pins", return_value=pins))
        self.pins, lock = standalone._policy()
        self.lock = self.release / standalone.REQUIREMENTS
        self.lock.write_bytes(lock)
        self.manifest = self.release / standalone.MANIFEST
        self.manifest.write_bytes(standalone._manifest({}, pins, lock))
        self.args = dict(release=self.release, release_sha256=digest(self.manifest),
                         runtime=self.runtime, runtime_sha256=digest(self.runtime), output=self.output)

    def test_cli_external_hashes_and_exact_portable_tree(self):
        argv = []
        for key, value in self.args.items():
            argv.extend(["--" + key.replace("_", "-"), str(value)])
        with redirect_stdout(io.StringIO()) as stdout:
            pack.main(argv)
        result = json.loads(stdout.getvalue())
        manifest = self.output / "manifest.json"
        expected = {"install.py": digest(pack.INSTALLER), "python.tar.gz": digest(self.runtime),
                    "requirements-cuda.lock": digest(self.lock)}
        expected.update({f"wheels/{p.name}": digest(p) for p in self.wheels.iterdir()})
        self.assertEqual(json.loads(manifest.read_bytes()), {
            "schema": "wdv3-python-cu126-v1", "release_sha256": digest(self.manifest),
            "files": expected})
        paths = {p.relative_to(self.output).as_posix(): p for p in self.output.rglob("*") if p.is_file()}
        self.assertEqual({k: digest(v) for k, v in paths.items()}, {**expected, "manifest.json": digest(manifest)})
        self.assertEqual(result["manifest_sha256"], digest(manifest))
        self.assertEqual(result["install_sha256"], expected["install.py"])
        self.assertEqual((result["wheels"], result["files"]), (72, 76))
        self.assertEqual(result["bytes"], sum(p.stat().st_size for p in paths.values()))

    def rejected(self):
        with self.assertRaises((ValueError, OSError)):
            pack.pack(**self.args)
        self.assertFalse(self.output.exists())

    def test_hash_mismatches_leave_no_pack(self):
        for path in (self.manifest, self.runtime, self.lock, self.wheels / self.pins["torch"]["file"]):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(original + b"!")
                self.rejected()
                path.write_bytes(original)

    def test_inventory(self):
        extra = self.wheels / "extra.whl"
        extra.touch()
        self.rejected()
        extra.unlink()
        next(self.wheels.iterdir()).unlink()
        self.rejected()

    def test_rehashed_release_cannot_override_lock_or_torch(self):
        self.lock.write_bytes(b"torch==2.7.1\n")
        self.manifest.write_bytes(standalone._manifest({}, self.pins, self.lock.read_bytes()))
        self.args["release_sha256"] = digest(self.manifest)
        self.rejected()
        pin = self.pins["torch"]
        pin["file"] = pin["file"].replace(pin["version"], "2.7.1")
        pin["version"] = "2.7.1"
        with self.assertRaisesRegex(ValueError, "torch"):
            pack.pack(**self.args)

    def test_no_overwrite_or_output_in_release(self):
        self.output.mkdir()
        marker = self.output / "install.py"
        marker.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            pack.pack(**self.args)
        self.assertEqual(marker.read_bytes(), b"keep")
        self.output = self.args["output"] = self.release / "new"
        self.rejected()

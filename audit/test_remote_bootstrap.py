import ast
from contextlib import redirect_stdout
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import zipfile

from audit import remote_bootstrap as local
from audit import remote_bootstrap_linux as linux


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.data = local.plan()
        self.python = self.home / self.data["python"]
        self.root = self.python.parent.parent

    def test_cli_and_standalone_payload_match_nonrecursive_digest(self):
        output = subprocess.check_output([sys.executable, "-B", "-m", "audit.remote_bootstrap"])
        self.assertEqual(json.loads(output), self.data)
        payload = local.script()
        compile(payload, "<stdin>", "exec")
        self.assertEqual(ast.literal_eval(ast.parse(payload).body[-1].value.args[0]), self.data)
        inputs = self.data.copy()
        key = inputs.pop("recipe_sha256")
        self.assertEqual(inputs.pop("python"), f".wdv3-env/{key}/bin/python")
        canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(canonical).hexdigest(), key)
        read = Path.read_bytes
        for name in ("remote_package_linux.lock", "remote_bootstrap.py", "remote_bootstrap_linux.py"):
            with patch.object(Path, "read_bytes", lambda p: read(p) + b"\n" * (p.name == name)):
                self.assertNotEqual(local.plan()["recipe_sha256"], key)

    def test_lock_rejects_source_injection_and_wrong_cuda(self):
        read = Path.read_bytes
        for pin in (b"2.7.1+cpu", b"2.7.2+cu126", b"2.7.1 --extra-index-url https://invalid"):
            with patch.object(Path, "read_bytes", lambda p: read(p).replace(b"2.7.1+cu126", pin)):
                with self.assertRaises(ValueError):
                    local.plan()

    def test_uv_verified_before_exact_member_extraction(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr(f"uv-{self.data['uv_version']}.data/scripts/uv", b"fixture")
            archive.writestr("../outside", b"unused")
        wheel = stream.getvalue()
        target = self.home / "uv"
        with self.assertRaisesRegex(SystemExit, "checksum"):
            linux._extract_uv(self.data, wheel, target)
        self.assertFalse(target.exists())
        self.data["uv_sha256"] = hashlib.sha256(wheel).hexdigest()
        linux._extract_uv(self.data, wheel, target)
        self.assertEqual(target.read_bytes(), b"fixture")
        self.assertEqual(list(self.home.iterdir()), [target])

    def test_only_pinned_binary_install_and_isolated_commands(self):
        with patch.object(linux, "_download_uv"), patch.object(linux, "_run") as run:
            linux._install(self.data, self.root, self.home, {})
        create, cuda, install, check = [call.args[0] for call in run.call_args_list]
        self.assertIn("--managed-python", create)
        self.assertIn(self.data["python_version"], create)
        self.assertIn(str(self.root), create)
        self.assertIn("--offline", check)
        self.assertIn("--no-deps", install)
        self.assertIn(":all:", install)
        self.assertIn("--no-config", install)
        self.assertIn("https://pypi.org/simple", install)
        self.assertIn("--no-index", cuda)
        self.assertIn("--require-hashes", cuda)
        specs = Path(cuda[-1]).read_text().splitlines()
        for name, version in self.data["versions"].items():
            if name in ("torch", "torchvision"):
                self.assertNotIn(f"{name}=={version}", install)
                spec, = [s for s in specs if s.startswith(name + " @ ")]
                self.assertIn("https://download-r2.pytorch.org/whl/cu126/", spec)
                self.assertRegex(spec, r"%2Bcu126-cp311-.* --hash=sha256:[0-9a-f]{64}$")
            else:
                self.assertIn(f"{name}=={version}", install)

    def test_probe_rejects_bad_version_cpu_and_wrong_result(self):
        torch = MagicMock(__version__=self.data["versions"]["torch"])
        vision = SimpleNamespace(__version__=self.data["versions"]["torchvision"])
        torch.version.cuda = "12.6"
        torch.cuda.device_count.return_value = 1
        x = torch.arange.return_value.reshape.return_value
        x.device.type = "cuda"
        item = x.flip.return_value.__mul__.return_value.sum.return_value.item
        item.return_value = 1200
        file = MagicMock(suffix=".py")
        versions = self.data["versions"].copy()

        def distribution(name):
            return SimpleNamespace(version=versions[name], files=[file],
                                   locate_file=lambda _: self.root)

        with (patch.dict(sys.modules, torch=torch, torchvision=vision),
              patch.object(sys, "argv", ["-c", json.dumps(self.data)]),
              patch.object(sys, "prefix", str(self.root)),
              patch.object(sys, "base_prefix", str(self.root / ".managed/test")),
              patch.object(sys, "executable", str(self.python)),
              patch.object(Path, "cwd", return_value=self.home),
              patch.object(linux.platform, "python_version", return_value=self.data["python_version"]),
              patch.object(importlib.metadata, "distribution", distribution),
              patch.object(importlib, "import_module", return_value=SimpleNamespace(
                  __file__=str(self.root / "fixture.py"))) as imported):
            exec(linux._PROBE, {})
            imported.assert_any_call("PIL")
            imported.assert_any_call("simple_parsing")
            torch.cuda.synchronize.assert_called_once()
            item.return_value = 0
            with self.assertRaisesRegex(SystemExit, "25"):
                exec(linux._PROBE, {})
            torch.cuda.is_available.return_value = False
            with self.assertRaisesRegex(SystemExit, "24"):
                exec(linux._PROBE, {})
            versions["pandas"] = "0.1"
            with self.assertRaisesRegex(SystemExit, "22"):
                exec(linux._PROBE, {})

    def test_reuse_rechecks_interpreter_and_never_reinstalls(self):
        def fake_install(data, root, work, env):
            self.python.parent.mkdir()
            self.python.touch()
            (root / ".managed").mkdir()
            (root / "pyvenv.cfg").touch()
            self.assertNotIn("UV_INDEX", env)
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")

        base = self.root.parent
        base.mkdir()
        resolve = Path.resolve
        def fake_link(p):
            return self.root / ".managed/python" if p == self.python else resolve(p)

        with (patch.object(linux, "_environment_base", return_value=base),
              patch.object(linux, "_install", side_effect=fake_install) as install,
              patch.object(Path, "resolve", fake_link),
              patch.object(linux, "_run") as probe):
            self.assertFalse(linux._prepare(self.data)["reused"])
            self.assertTrue(linux._prepare(self.data)["reused"])
            probe.side_effect = SystemExit("CUDA failed")
            with self.assertRaisesRegex(SystemExit, "CUDA"):
                linux._prepare(self.data)
            self.assertEqual(probe.call_count, 3)
            self.python.unlink()
            with self.assertRaisesRegex(SystemExit, "interpreter"):
                linux._prepare(self.data)
            install.assert_called_once()

    def test_partial_install_blocks_retry_and_does_not_leak_details(self):
        base = self.root.parent
        base.mkdir()
        output = io.StringIO()
        with (patch.object(linux, "_environment_base", return_value=base),
              patch.object(linux, "_install", side_effect=OSError("private")) as install,
              patch.object(linux.sys, "platform", "linux"),
              patch.object(linux.sys, "flags", isolated=True),
              patch.object(linux.platform, "machine", return_value="x86_64"),
              patch.object(Path, "home", return_value=Path.cwd()),
              patch.object(linux.os, "umask"), patch.object(linux, "signal"),
              redirect_stdout(output)):
            with self.assertRaisesRegex(SystemExit, "^bootstrap I/O or installation error$"):
                linux.main(self.data)
            with self.assertRaisesRegex(SystemExit, "incomplete"):
                linux.main(self.data)
            install.assert_called_once()
        self.assertEqual(output.getvalue(), "")
        self.assertFalse((self.root / ".ready").exists())


if __name__ == "__main__":
    unittest.main()

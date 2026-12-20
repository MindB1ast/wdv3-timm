"""Opt-in import smoke test for an independently pinned standalone release."""

import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import unittest

from audit import pod_standalone_bundle as bundle


_PROBE = """
import importlib
from pathlib import Path
import sys

app, checkout, *libraries = map(Path, sys.argv[1:])
sys.path.extend(map(str, libraries))
assert checkout not in {Path(p).resolve() for p in sys.path}, sys.path

backends = {"torch", "torchvision", "timm", "ultralytics", "safetensors",
            "onnxruntime", "transformers", "segment_anything"}
attempts = []

def guard(event, args):
    if event == "import" and args[0].partition(".")[0] in backends:
        attempts.append(args[0])
        raise ImportError(args[0])
    if event == "open" and isinstance(args[0], str) and args[0].lower().endswith(
            (".pt", ".pth", ".safetensors", ".onnx", ".ckpt", ".bin")):
        attempts.append(args[0])
        raise RuntimeError("model file opened during import")

sys.addaudithook(guard)
import fastapi
assert Path(fastapi.__file__).resolve() in {
    p / "fastapi" / "__init__.py" for p in libraries
}, fastapi.__file__

sys.path.insert(0, str(app))
for name in ("standalone", "tenant_series", "cuda_preview", "report_preview",
             "report_preview_route"):
    importlib.import_module("wdv3_server." + name)

for name, module in sys.modules.copy().items():
    if name.partition(".")[0] in {"wdv3_server", "Scripts", "manager"}:
        path = app.joinpath(*name.split("."))
        if name == "manager":  # namespace package
            assert list(map(Path, module.__path__)) == [path], module.__path__
            continue
        expected = path / "__init__.py" if "." not in name else path.with_suffix(".py")
        assert Path(module.__file__).resolve() == expected, (name, module.__file__)
        assert Path(module.__spec__.origin).resolve() == expected, module.__spec__
assert not attempts, attempts
assert not backends.intersection(sys.modules), backends.intersection(sys.modules)
"""


class ReleaseImportTests(unittest.TestCase):
    def test_pinned_standalone_imports(self):
        directory = os.environ.get("WDV3_RELEASE_DIR")
        pin = os.environ.get("WDV3_RELEASE_SHA256")
        if directory is None and pin is None:
            self.skipTest("set WDV3_RELEASE_DIR and independent WDV3_RELEASE_SHA256")
        self.assertTrue(directory and pin, "both release directory and independent pin required")
        release = Path(directory).absolute()
        bundle.verify(release, expected_manifest_sha256=pin)

        # -S bypasses .pth/editable hooks. Get the venv paths from the parent:
        # CPython 3.11 does not activate the venv under -S.
        libraries = dict.fromkeys(Path(sysconfig.get_path(key)).resolve()
                                  for key in ("purelib", "platlib"))
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as cwd:
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-B", "-c", _PROBE,
                 release.resolve() / "app", bundle.cuda.REPO_ROOT, *libraries],
                cwd=cwd, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

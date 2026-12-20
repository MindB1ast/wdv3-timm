import ast
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audit import build_manager


def local_imports(source):
    packages = {"manager", "Scripts", "wdv3_server", "audit"}
    for node in ast.walk(ast.parse(source.read_bytes(), filename=str(source))):
        if isinstance(node, ast.Import):
            names = [item.name for item in node.names]
        elif isinstance(node, ast.ImportFrom):
            package = source.parent.name if node.level == 1 else ""
            base = ".".join(filter(None, (package, node.module)))
            if base in packages:
                names = [f"{base}.{item.name}" for item in node.names]
            else:
                names = [base]
        else:
            continue
        for name in names:
            if name.partition(".")[0] in packages and "." in name:
                yield node.lineno, Path(*name.split(".")).with_suffix(".py")


class PackagingTest(unittest.TestCase):
    def test_linux_tar_omits_build_owner(self):
        original = tarfile.TarFile.gettarinfo

        def with_owner(*args, **kwargs):
            member = original(*args, **kwargs)
            member.uid, member.gid = 1234, 5678
            member.uname, member.gname = "builder", "build-team"
            return member

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "WDV3-Manager"
            folder.mkdir()
            (folder / "start_manager.sh").write_bytes(b"#!/bin/sh\n")
            output = folder.with_suffix(".tar.gz")
            with patch.object(sys, "platform", "linux"), patch.object(
                tarfile.TarFile, "gettarinfo", with_owner
            ):
                build_manager.package(folder, output)
            with tarfile.open(output, "r:gz") as archive:
                self.assertEqual(archive.getnames(), [folder.name, f"{folder.name}/start_manager.sh"])
                for member in archive:
                    self.assertEqual((member.uid, member.gid, member.uname, member.gname),
                                     (0, 0, "", ""), member.name)

    def test_packaged_local_imports_including_deferred_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "WDV3-Manager"
            build_manager.application(folder)
            missing = []
            for package in ("manager", "Scripts", "wdv3_server", "audit"):
                for source in (folder / package).glob("*.py"):
                    for line, dependency in local_imports(source):
                        if not (folder / dependency).is_file():
                            missing.append(f"{source.relative_to(folder)}:{line} -> {dependency}")
            self.assertEqual(missing, [])
            # Linux launches this sibling by filename, invisible to import checks.
            self.assertTrue((folder / "manager/pod_supervisor.py").is_file())
            # Invoked via python -m rather than imported by Manager.
            for name in ("region_worker", "optimizer_queue_worker", "optimizer_evaluation_worker"):
                self.assertTrue((folder / "Scripts" / f"{name}.py").is_file(), name)

    def test_portable_tagging_without_ml_or_operator_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "WDV3-Manager"
            folder.mkdir()
            build_manager.application(folder)
            for path in folder.rglob("*"):
                if not path.is_file():
                    continue
                relative = path.relative_to(folder)
                self.assertNotEqual(path.name, "tag-execution.json")
                if relative.parts[0] in {"Scripts", "manager", "wdv3_server"}:
                    if relative.parts[:2] == ("manager", "dist"):
                        self.assertIn(path.suffix, {".html", ".js", ".css"}, relative)
                    elif relative.as_posix() != "Scripts/tagger_models.json":
                        self.assertEqual(path.suffix, ".py", relative)
                else:
                    self.assertIn(path.suffix, {".py", ".md", ".txt", ".json", ".bat", ".sh"}, relative)
            code = """
import sys
from pathlib import Path

blocked = {"torch", "torchvision", "timm", "ultralytics", "transformers", "numpy", "cv2",
           "huggingface_hub", "huggingface_hub.utils"}
sys.modules.update(dict.fromkeys(blocked))
from manager.__main__ import bundle, create_app
from manager.tag_execution import execute, profiles
from manager.tag_jobs import TagJobs
from manager.pod_local import LocalServer
from manager.pod_loopback import LoopbackTransport
from manager import pod_preparation
from Scripts.low_ram_monitor import LowRamMonitor
from Scripts.optimizer_graph import build_graph
from Scripts.tagger_catalog import model_choices, resolve_model_id
from wdv3_server import standalone, app, uploads
from wdv3_server.inference import version_pin, V2
from wdv3_server.manifest import Memory

bundle()
assert callable(build_graph) and model_choices()
try:
    resolve_model_id("vit")
except ModuleNotFoundError as error:
    assert error.name in {"huggingface_hub", "huggingface_hub.utils"}
else:
    raise AssertionError("Model resolution bypassed the missing Hub validator")
jobs = create_app(Path.cwd().parent / "test-data").state.tag_jobs
assert isinstance(jobs, TagJobs)
assert profiles(jobs.catalog) == []
settings = dict(wd_models={}, yolo_models={}, device="cpu")
assert version_pin(settings, Memory(1, 0), schema=V2)
for name, module in sys.modules.copy().items():
    if name.startswith(("manager.", "Scripts.", "wdv3_server.")):
        assert Path(module.__file__).resolve().is_relative_to(Path.cwd()), name
"""
            out = subprocess.run(
                [sys.executable, "-EsB", "-c", code],
                cwd=folder, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(out.returncode, 0, (out.stdout + out.stderr)[-2000:])

    def test_modules_listed_and_importable_without_mcp(self):
        # Every packaged manager module exists in the source tree.
        for name in build_manager.MODULES:
            self.assertTrue((Path(__file__).resolve().parents[1] / "manager" / f"{name}.py").is_file(), name)
        for required in (
            "dot_research_visual",
            "dot_research_visual_api",
            "dot_research_protocol",
            "dot_research_sender",
            "dot_research_snapshots",
            "dot_research_history",
            "dot_research_deltas",
            "dot_research_pilot",
            "dot_research_review_queue",
            "dot_research_visual_gate",
        ):
            self.assertIn(required, build_manager.MODULES)
        # The external visual MCP process is intentionally NOT packaged:
        # it runs from the repo with the MCP venv, never inside Manager.
        self.assertNotIn("dot_research_visual_mcp", build_manager.MODULES)
        self.assertNotIn("dot_research_visual_broker", build_manager.MODULES)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "WDV3-Manager"
            folder.mkdir()
            build_manager.application(folder)
            for name in ("dot_research_visual", "dot_research_visual_api", "dot_research_sender"):
                self.assertTrue((folder / "manager" / f"{name}.py").is_file(), name)
            # Import the packaged Manager API in this interpreter (which
            # must be the dependency-complete Manager venv, without mcp
            # client/server packages required at import time).
            code = (
                "import sys;"
                "assert 'mcp' not in sys.modules;"
                "from manager.api import create_app;"
                "import manager.dot_research_sender, manager.dot_research_visual_api;"
                "assert 'mcp' not in sys.modules, 'mcp leaked into Manager import';"
                "print('packaged_import_ok')"
            )
            out = subprocess.run(
                [sys.executable, "-EsB", "-c", code],
                cwd=folder, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(out.returncode, 0, (out.stdout + out.stderr)[-2000:])
            self.assertIn("packaged_import_ok", out.stdout)


if __name__ == "__main__":
    unittest.main()

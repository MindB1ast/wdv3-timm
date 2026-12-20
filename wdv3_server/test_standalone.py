"""Ordinary bootstrap tests. No weights are loaded and no jobs are submitted."""
import asyncio
import io
import json
import os
import queue
import secrets
import stat
import subprocess
import sys
import threading
import unittest
from contextlib import ExitStack
from dataclasses import asdict
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from Scripts.low_ram_monitor import (
    REASON_CANCELLED, REASON_LAUNCH_FAILED, REASON_PRIVATE_LIMIT, REASON_RESERVE,
    REASON_RSS_LIMIT, REASON_TELEMETRY, REASON_TIMEOUT, LowRamRefusal,
)
from manager.optimizer_contract import validate_profile
from . import standalone
from .archive_stream import V2
from .contract import digest
from .manifest import MIB, RESERVE, Memory, Original
from .test_cuda_service import CSV, PROFILE, WD_CONFIG, fake_torch


class StandaloneTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        wd = self.root / "vit"
        wd.mkdir()
        (wd / "selected_tags.csv").write_bytes(CSV)
        (wd / "config.json").write_text(json.dumps(WD_CONFIG), encoding="utf-8")
        (wd / "model.safetensors").write_bytes(b"fixture")
        self.token = secrets.token_hex(32)
        self.config = dict(session_id="a" * 32, generation=1, device="cpu",
                           directory=str(self.root / "session"), wd_models=str(self.root),
                           yolo_models=str(self.root), workspace=dict(ram=MIB, vram=0),
                           entries=[asdict(Original(f"{i:032x}", "b" * 64, 10, "jpg", 2, 2))
                                    for i in range(17)], profile=validate_profile(PROFILE))

    def line(self, **changes):
        return (json.dumps(dict(token=self.token, config=dict(self.config, **changes))) + "\n").encode()

    def settings(self, config):
        with ExitStack() as lifetime:
            return standalone._settings(config, config["profile"], self.root, lifetime)

    def cpu_probes(self):
        torch = fake_torch(False)
        torch.empty = lambda n, device: SimpleNamespace(device=SimpleNamespace(type=device))
        self.enterContext(patch.dict(sys.modules, torch=torch))
        self.enterContext(patch.object(standalone.runtime, "available", return_value=Memory(2 << 30, 0)))
        self.enterContext(patch.object(standalone.LowRamMonitor, "preflight"))

    def test_strict_envelope_and_placement(self):
        def parse(line, mode="local"):
            return standalone.read_bootstrap(io.BytesIO(line), mode)

        valid = self.line()
        self.assertEqual(parse(valid), (self.token, self.config))
        maximum = valid.rjust(4 * MIB, b" ")
        self.assertEqual(parse(maximum), (self.token, self.config))
        for line in (b"", valid[:-1], b" " + maximum,
                     valid.replace(self.token.encode(), b""),
                     valid.replace(b'"ram":', b'"ram": 1, "ram":'),
                     self.line(hooks={}), self.line(role="search"), self.line(directory="."),
                     self.line(generation=True), self.line(device="auto"), self.line(entries=[]),
                     self.line(workspace=dict(ram=1, vram=1))):
            with self.assertRaises(ValueError):
                parse(line)
        cuda = self.line(device="cuda", workspace=dict(ram=1, vram=1))
        with patch.object(sys, "platform", "linux"):
            self.assertEqual(parse(cuda, "remote")[1]["device"], "cuda")
            with self.assertRaises(ValueError):
                parse(valid, "remote")
        with patch.object(sys, "platform", "win32"), self.assertRaises(ValueError):
            parse(cuda, "remote")

    def test_links_in_every_wd_input_refused_before_copy(self):
        outside = self.root / "other"
        outside.write_bytes(b"not a resource")
        for name in standalone._WD_FILES:
            with self.subTest(name=name):
                path = self.root / "vit" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                previous = path.read_bytes() if path.exists() else None
                path.unlink(missing_ok=True)
                os.link(outside, path)
                try:
                    with patch("shutil.copyfileobj") as copy, self.assertRaises(ValueError):
                        self.settings(self.config)
                    copy.assert_not_called()
                finally:
                    path.unlink()
                    if previous is not None:
                        path.write_bytes(previous)

    def test_parent_link_and_dangling_optional_file(self):
        wd = self.root / "vit"
        for link, target, folder in ((wd / ".cache", self.root, True),
                                     (wd / "preprocess.json", self.root / "missing", False),
                                     (self.root / "alias", wd, True)):
            try:
                link.symlink_to(target, target_is_directory=folder)
            except OSError as exc:
                if getattr(exc, "winerror", None) == 1314:
                    self.skipTest("symlink privilege unavailable")
                raise
            config = dict(self.config)
            if link.name == "alias":
                config["wd_models"] = str(link)
            with self.assertRaises(ValueError):
                self.settings(config)
            link.unlink()

    def test_windows_reparse_attribute_even_without_symlink_mode(self):
        info = SimpleNamespace(st_mode=stat.S_IFREG,
                               st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        with patch.object(Path, "lstat", return_value=info), self.assertRaises(ValueError):
            standalone._plain(self.root / "vit" / "config.json")

    def test_swap_between_validation_and_open_refused_before_read(self):
        target = self.root / "vit" / "config.json"
        replacement = self.root / "replacement"
        replacement.write_bytes(target.read_bytes())
        original_open = os.open

        def swap(path, flags, *args, **kwargs):
            if path == target:
                replacement.replace(target)
            return original_open(path, flags, *args, **kwargs)

        with patch("os.open", side_effect=swap), patch("shutil.copyfileobj") as copy:
            with self.assertRaises(ValueError):
                self.settings(self.config)
            copy.assert_not_called()

    def test_windows_ctime_difference_only_between_views(self):
        # Simulate the Windows 3.12 lstat/fstat split on either test platform.
        original = standalone.runtime.check_file

        def descriptor(root, stream, path):
            info = original(root, stream, path)
            return SimpleNamespace(st_mode=info.st_mode, st_nlink=info.st_nlink,
                                   st_dev=info.st_dev, st_ino=info.st_ino,
                                   st_size=info.st_size, st_mtime_ns=info.st_mtime_ns,
                                   st_ctime_ns=path.lstat().st_ctime_ns + 1)

        with patch.object(standalone.runtime, "check_file", side_effect=descriptor):
            with patch.object(standalone, "_WINDOWS", True), ExitStack() as lifetime:
                options = standalone._settings(self.config, self.config["profile"], self.root, lifetime)
                self.assertEqual((options["wd_models"]["vit"] / "selected_tags.csv").read_bytes(), CSV)
            with patch.object(standalone, "_WINDOWS", False), self.assertRaises(ValueError):
                self.settings(self.config)

    def test_windows_rejects_cross_view_size_or_mtime_mismatch(self):
        source = standalone._source
        for field in (2, 3):
            def mismatch(root, path):
                values = list(source(root, path))
                values[field] += 1
                return tuple(values)

            with self.subTest(field=field), patch.object(standalone, "_WINDOWS", True), \
                    patch.object(standalone, "_source", side_effect=mismatch), \
                    patch("shutil.copyfileobj") as copy:
                with self.assertRaises(ValueError):
                    self.settings(self.config)
                copy.assert_not_called()

    def test_windows_each_view_still_pins_ctime_through_copy(self):
        original_source = standalone._source
        original_check = standalone.runtime.check_file
        copy = standalone.shutil.copyfileobj
        for view in ("path", "descriptor"):
            copied = False

            def after_copy(*args, **kwargs):
                nonlocal copied
                copy(*args, **kwargs)
                copied = True

            def source(root, path):
                identity = original_source(root, path)
                if copied and view == "path":
                    return (*identity[:-1], identity[-1] + 1)
                return identity

            def check(root, stream, path):
                info = original_check(root, stream, path)
                if copied and view == "descriptor":
                    return SimpleNamespace(st_mode=info.st_mode, st_nlink=info.st_nlink,
                                           st_dev=info.st_dev, st_ino=info.st_ino,
                                           st_size=info.st_size, st_mtime_ns=info.st_mtime_ns,
                                           st_ctime_ns=info.st_ctime_ns + 1)
                return info

            with self.subTest(view=view), patch.object(standalone, "_WINDOWS", True), \
                    patch.object(standalone, "_source", side_effect=source), \
                    patch.object(standalone.runtime, "check_file", side_effect=check), \
                    patch("shutil.copyfileobj", side_effect=after_copy):
                with self.assertRaises(ValueError):
                    self.settings(self.config)
                self.assertTrue(copied)

    def test_build_failure_cleans_partial_snapshot_only(self):
        self.cpu_probes()
        directory = Path(self.config["directory"])
        for stage in ("shutil.copyfileobj", "wdv3_server.inference.create_tag_app"):
            with self.subTest(stage=stage), patch(stage, side_effect=OSError("failure")):
                session = directory.with_name(stage)
                with self.assertRaisesRegex(OSError, "failure"):
                    standalone.build_app(self.token, dict(self.config, directory=str(session)))
                self.assertTrue(session.is_dir())
                self.assertFalse((session / "models").exists())
                if stage.endswith("create_tag_app"):
                    self.assertTrue((session / "journal.sqlite").is_file())
                self.assertEqual((self.root / "vit" / "selected_tags.csv").read_bytes(), CSV)

    def test_existing_or_replaced_models_never_removed(self):
        self.cpu_probes()
        session = Path(self.config["directory"])
        models = session / "models"
        models.mkdir(parents=True)
        with patch.object(standalone._Snapshot, "_remove") as remove:
            with self.assertRaises(FileExistsError):
                standalone.build_app(self.token, self.config)
            with ExitStack() as lifetime, self.assertRaises(FileExistsError):
                standalone._Snapshot(session, lifetime)
            models.rmdir()
            remove.assert_not_called()
        with self.assertRaises(ValueError), ExitStack() as lifetime:
            standalone._Snapshot(session, lifetime)
            models.rename(session / "displaced")
            models.mkdir()
            (models / "foreign").write_bytes(b"keep")
        self.assertEqual((models / "foreign").read_bytes(), b"keep")

    def test_cleanup_refuses_replaced_file_even_with_same_bytes(self):
        target = self.root / "models" / "wd" / "config.json"
        with self.assertRaises(ValueError), ExitStack() as lifetime:
            standalone._settings(self.config, self.config["profile"], self.root, lifetime)
            target.rename(target.with_name("original"))
            target.write_bytes(target.with_name("original").read_bytes())
        self.assertTrue(target.is_file())
        self.assertTrue(target.with_name("original").is_file())

    def test_cleanup_only_removes_registered_files_and_empty_directories(self):
        wd = self.root / "models" / "wd"
        with self.assertRaises(OSError), ExitStack() as lifetime:
            standalone._settings(self.config, self.config["profile"], self.root, lifetime)
            (wd / "unrelated").write_bytes(b"keep")
            (wd / "empty").mkdir()
        self.assertFalse((wd / "selected_tags.csv").exists())
        self.assertEqual((wd / "unrelated").read_bytes(), b"keep")
        self.assertTrue((wd / "empty").is_dir())

    @unittest.skipUnless(sys.platform == "linux", "Linux descriptor-relative removal")
    def test_swap_parent_after_verification_cannot_redirect_unlink(self):
        models = self.root / "models"
        displaced = self.root / "displaced"
        unlink = os.unlink
        swapped = []

        def intercept(name, *, dir_fd):
            if not swapped:
                models.rename(displaced)
                (models / "wd").mkdir(parents=True)
                foreign = models / "wd" / name
                foreign.write_bytes(b"keep")
                (models / "wd" / "model.safetensors").write_bytes(b"foreign")
                swapped.append(foreign)
            return unlink(name, dir_fd=dir_fd)

        with patch("os.unlink", side_effect=intercept), self.assertRaises(ValueError), \
                ExitStack() as lifetime:
            standalone._settings(self.config, self.config["profile"], self.root, lifetime)
        self.assertEqual(swapped[0].read_bytes(), b"keep")
        self.assertEqual((models / "wd" / "model.safetensors").read_bytes(), b"foreign")
        self.assertFalse((displaced / "wd" / swapped[0].name).exists())

    @unittest.skipUnless(sys.platform == "linux", "Linux descriptor-relative removal")
    def test_linux_rechecks_leaf_swapped_after_verification(self):
        rename = standalone._rename_exclusive
        for is_dir in (False, True):
            session = self.root / str(is_dir)
            session.mkdir()
            models = session / "models"
            target = models if is_dir else models / "file"
            displaced = session / "ours"

            def swap(parent, source, destination):
                if source == target.name:
                    target.rename(displaced)
                    if is_dir:
                        target.mkdir()
                    else:
                        target.write_bytes(b"foreign")
                rename(parent, source, destination)

            with self.subTest(is_dir=is_dir), patch.object(standalone, "_rename_exclusive", swap), \
                    self.assertRaises(ValueError), ExitStack() as lifetime:
                snapshot = standalone._Snapshot(session, lifetime)
                if not is_dir:
                    with snapshot.create(target) as out:
                        out.write(b"owned")
            if is_dir:
                self.assertTrue(target.is_dir())
            else:
                self.assertEqual(target.read_bytes(), b"foreign")
                self.assertEqual(displaced.read_bytes(), b"owned")

    @unittest.skipUnless(os.name == "nt", "Windows handle-based removal")
    def test_windows_delete_handle_prevents_last_moment_replacement(self):
        path = self.root / "models" / "file"
        delete = standalone._windows_delete
        blocked = []

        def intercept(fd):
            if path.exists():
                with self.assertRaises(OSError):
                    path.rename(self.root / "displaced")
                blocked.append(path)
            delete(fd)

        with patch.object(standalone, "_windows_delete", side_effect=intercept), \
                ExitStack() as lifetime:
            snapshot = standalone._Snapshot(self.root, lifetime)
            with snapshot.create(path) as out:
                out.write(b"owned")
        self.assertEqual(blocked, [path])
        self.assertFalse(path.exists())

    def test_cleanup_failure_overrides_pause_and_keeps_exception_chain(self):
        self.cpu_probes()
        primary = LowRamRefusal(REASON_RESERVE, self.token, {"path": str(self.root)})
        with patch("wdv3_server.inference.create_tag_app", side_effect=primary), \
                patch.object(standalone._Snapshot, "_remove", side_effect=OSError("secondary")) as cleanup:
            with self.assertRaisesRegex(RuntimeError, "snapshot cleanup failed") as caught:
                standalone.build_app(self.token, self.config)
            cleanup.assert_called_once()
            self.assertTrue(cleanup.call_args.args[0].is_relative_to(
                Path(self.config["directory"]) / "models"))
        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertEqual(standalone._failure_reason(caught.exception), b"startup or runtime")

    def test_cleanup_failure_never_sends_resource_refusal(self):
        self.cpu_probes()
        for i, primary in enumerate((LowRamRefusal(REASON_RESERVE, self.token, {}),
                                     MemoryError(self.token), standalone.CudaUnavailable(self.token))):
            with self.subTest(error=type(primary)), patch.dict(os.environ), \
                    patch("wdv3_server.inference.create_tag_app", side_effect=primary), \
                    patch.object(standalone._Snapshot, "_remove", side_effect=OSError(self.token)) as cleanup:
                output, errors = io.BytesIO(), io.BytesIO()
                line = self.line(directory=str(self.root / f"failed-{i}"))
                self.assertEqual(standalone._run("local", io.BytesIO(line), output, errors), 2)
                cleanup.assert_called_once()
                self.assertEqual(output.getvalue(), b"")
                self.assertEqual(errors.getvalue(), b"standalone: startup or runtime refused\n")

    def test_low_ram_requires_a_memory_reason(self):
        for reason in (REASON_RESERVE, REASON_RSS_LIMIT, REASON_PRIVATE_LIMIT):
            self.assertEqual(standalone._failure_reason(LowRamRefusal(reason, self.token, {})), b"low_ram")
        for reason in (REASON_TELEMETRY, REASON_CANCELLED, REASON_TIMEOUT, REASON_LAUNCH_FAILED, "unknown"):
            error = LowRamRefusal(reason, self.token, {})
            with self.subTest(reason=reason), patch.dict(os.environ), \
                    patch.object(standalone, "build_app", side_effect=error):
                output, errors = io.BytesIO(), io.BytesIO()
                self.assertEqual(standalone._run("local", io.BytesIO(self.line()), output, errors), 2)
                self.assertEqual(output.getvalue(), b"")
                self.assertEqual(errors.getvalue(), b"standalone: startup or runtime refused\n")
        self.assertEqual(standalone._failure_reason(ValueError("CUDA unavailable " + self.token)),
                         b"startup or runtime")

    def test_real_plan_live_admission_and_exclusive_directory(self):
        torch = fake_torch(False)
        torch.empty = lambda n, device: SimpleNamespace(device=SimpleNamespace(type=device))
        free = Memory(RESERVE + MIB, 0)
        with patch.dict(sys.modules, torch=torch), \
                patch.object(standalone.runtime, "available", return_value=free) as probe, \
                patch("wdv3_server.inference.create_tag_app") as factory:
            app, ready = standalone.build_app(self.token, self.config)
            self.enterContext(app.state.model_cleanup)
            options = factory.call_args.kwargs
            plan = options["spec"].plan
            self.assertEqual((plan.role, plan.partition, plan.ends), ("tag", "ordinary", (16, 17)))
            self.assertEqual(plan.profiles_sha256, digest([self.config["profile"]]))
            self.assertEqual(options["schema"], V2)
            self.assertNotIn("hooks", options)
            self.assertEqual(options["grants"]["plans"], [ready["plan_sha256"]])
            self.assertEqual(plan.sha256, ready["plan_sha256"])
            self.assertTrue(options["path"].is_file())
            bound = options["settings"]["wd_models"]["vit"] / "selected_tags.csv"
            original = self.root / "vit" / "selected_tags.csv"
            self.assertFalse(bound.samefile(original))
            original.write_bytes(b"changed")
            self.assertEqual(bound.read_bytes(), CSV)
            with self.assertRaises(FileExistsError):
                standalone.build_app(self.token, self.config)
            probe.return_value = Memory(free.ram - 1, 0)
            with self.assertRaises(MemoryError):
                options["available"]().admit(options["workspace"])
            with self.assertRaises(MemoryError):
                standalone.build_app(self.token, self.config)

    def test_unavailable_cuda_never_reaches_journal(self):
        config = dict(self.config, device="cuda", workspace=dict(ram=1, vram=1))
        with patch.dict(sys.modules, torch=fake_torch(False)), \
                patch.object(standalone.runtime, "available", return_value=Memory(2 << 30, 0)):
            with self.assertRaises(standalone.CudaUnavailable) as caught:
                standalone.build_app(self.token, config)
            self.assertEqual(standalone._failure_reason(caught.exception), b"cuda_unavailable")
        self.assertFalse(Path(config["directory"]).exists())

    def test_remote_fixed_loopback_and_failed_startup(self):
        class FakeServer:
            started = False

            def __init__(self, config):
                self.config = config

            def run(self):
                if self.started:
                    address = self.config["host"], self.config["port"]
                    sock = SimpleNamespace(getsockname=lambda: address)
                    self.servers = [SimpleNamespace(sockets=[sock])]
                    asyncio.run(self.main_loop())

            async def main_loop(self):
                pass

        output = io.BytesIO()
        module = SimpleNamespace(Server=FakeServer, Config=lambda app, **kwargs: kwargs)
        with patch.dict(sys.modules, uvicorn=module):
            with self.assertRaises(ValueError):
                standalone._serve("remote", None, {}, io.BytesIO(), output)
            self.assertEqual(output.getvalue(), b"")
            FakeServer.started = True
            standalone._serve("remote", None, {}, io.BytesIO(), output)
        self.assertEqual(json.loads(output.getvalue())["port"], 8189)

    def test_cli_refusal_does_not_echo_bootstrap(self):
        result = subprocess.run([sys.executable, "-B", "-m", "wdv3_server.standalone", "local"],
                                input=self.line(hooks={}), capture_output=True, timeout=15)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b"")
        self.assertNotIn(self.token.encode(), result.stderr)

    def test_local_pre_ready_refusal_is_one_safe_frame_before_stderr(self):
        events = []

        class Output(io.BytesIO):
            def flush(self):
                events.append(("stdout", self.getvalue()))
                super().flush()

        class Errors(io.BytesIO):
            def write(self, data):
                events.append(("stderr", data))
                return super().write(data)

        for error, code in ((LowRamRefusal(REASON_RESERVE, self.token, {}), b"low_ram"),
                            (MemoryError(self.token), b"memory"),
                            (standalone.CudaUnavailable(self.token), b"cuda_unavailable")):
            with self.subTest(code=code), patch.dict(os.environ), \
                    patch.object(standalone, "build_app", side_effect=error):
                events.clear()
                output, errors = Output(), Errors()
                status = standalone._run("local", io.BytesIO(self.line()), output, errors)
                self.assertEqual(status, 2)
                expected = b'{"refused":"' + code + b'"}\n'
                self.assertEqual(output.getvalue(), expected)
                self.assertEqual(events, [("stdout", expected),
                                          ("stderr", b"standalone: " + code + b" refused\n")])

    def test_no_resource_frame_for_remote_or_unclassified_failure(self):
        line = self.line(device="cuda", workspace=dict(ram=1, vram=1))
        for mode, error in (("remote", MemoryError(self.token)),
                            ("local", RuntimeError("low_ram " + self.token))):
            with self.subTest(mode=mode), patch.dict(os.environ), patch.object(sys, "platform", "linux"), \
                    patch.object(standalone, "build_app", side_effect=error) as build:
                output, errors = io.BytesIO(), io.BytesIO()
                self.assertEqual(standalone._run(mode, io.BytesIO(line), output, errors), 2)
                build.assert_called_once()
                self.assertEqual(output.getvalue(), b"")
                self.assertNotIn(self.token.encode(), errors.getvalue())

    def test_no_second_frame_after_ready_or_partial_write(self):
        for data in (b'{"pid":123}\n', b'{"pid":'):
            def serve(mode, app, identity, control, output):
                output.write(data)
                output.flush()
                raise MemoryError(self.token)

            app = SimpleNamespace(state=SimpleNamespace(model_cleanup=ExitStack()))
            with self.subTest(data=data), patch.dict(os.environ), \
                    patch.object(standalone, "build_app", return_value=(app, {})), \
                    patch.object(standalone, "_serve", side_effect=serve):
                output, errors = io.BytesIO(), io.BytesIO()
                self.assertEqual(standalone._run("local", io.BytesIO(self.line()), output, errors), 2)
                self.assertEqual(output.getvalue(), data)
                self.assertEqual(errors.getvalue(), b"standalone: memory refused\n")

    def test_loopback_lifespan_auth_and_eof(self):
        # Exercise the actual module, uvicorn listener and journal with a noisy
        # CPU device probe. No model runtime is needed to serve health.
        script = """
import builtins, os, runpy, sys
from types import SimpleNamespace
from wdv3_server import runtime
from wdv3_server.manifest import Memory
runtime.available = lambda: Memory(2 << 30, 0)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == "torch" and os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("CPU bootstrap exposed CUDA")
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
def empty(n, device):
    os.write(1, b'native library output')
    print('library diagnostic', file=sys.stderr, flush=True)
    return SimpleNamespace(device=SimpleNamespace(type=device))
sys.modules['torch'] = SimpleNamespace(empty=empty)
runpy.run_module('wdv3_server.standalone', run_name='__main__')
"""
        with subprocess.Popen([sys.executable, "-B", "-c", script, "local"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as child:
            try:
                child.stdin.write(self.line())
                child.stdin.flush()
                lines = queue.Queue()
                threading.Thread(target=lambda: lines.put(child.stdout.readline()),
                                 daemon=True).start()
                line = lines.get(timeout=30)
                ready = json.loads(line)
                self.assertEqual(set(ready), {"pid", "port", "session_id", "generation",
                                              "journal_id", "plan_sha256", "device", "versions_sha256"})
                self.assertEqual(ready["device"], "cpu")
                for token, status in ((None, 401), ("0" * 64, 401), (self.token, 200)):
                    conn = HTTPConnection("127.0.0.1", ready["port"], timeout=5)
                    try:
                        headers = {"Authorization": "Bearer " + token} if token else {}
                        conn.request("GET", "/v1/health", headers=headers)
                        response = conn.getresponse()
                        self.assertEqual(response.status, status)
                        body = response.read()
                        if status == 200:
                            self.assertEqual(json.loads(body)["journal_id"], ready["journal_id"])
                    finally:
                        conn.close()
            finally:
                child.stdin.close()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    raise
            self.assertEqual(child.returncode, 0)
            self.assertFalse((Path(self.config["directory"]) / "models").exists())
            self.assertEqual(child.stdout.read(), b"")
            self.assertEqual(child.stderr.read(), b"")
            self.assertNotIn(self.token.encode(), line)
            self.assertNotIn(self.token, " ".join(child.args))

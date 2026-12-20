"""Offline profile checks with a four-byte synthetic tensor and no Manager DB."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from audit import pod_local_profile as cli
from manager.tag_execution import _authority, _settings
from wdv3_server.archive_stream import V2
from wdv3_server.inference import CPU_VIT_SCRATCH, version_pin
from wdv3_server.manifest import Memory


class LocalProfileTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.data = root / "data"
        self.wd = root / "taggers" / "wd-vit-tagger-v3"
        self.wd.mkdir(parents=True)
        self.yolo = root / "yolo"
        self.yolo.mkdir()
        self.enterContext(patch.object(cli, "MODELS", root))
        self.run_pin = self.enterContext(patch.object(cli.subprocess, "run"))
        self.run_pin.return_value = SimpleNamespace(returncode=0, stdout=b"a"*64 + b"\n")
        self.prompt = self.enterContext(patch.object(cli.getpass, "getpass"))
        self.output = StringIO()
        self.enterContext(redirect_stdout(self.output))
        self.enterContext(redirect_stderr(self.output))
        self.labels = self.wd / "selected_tags.csv"
        self.labels.write_bytes(b"name,category\nbow,0\n")
        self.weights = self.wd / "model.safetensors"
        header = json.dumps(dict(w=dict(dtype="F32", shape=[1], data_offsets=[0, 4]))).encode()
        self.weights.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
        cfg = dict(architecture="vit_base_patch16_224", num_classes=1, pretrained_cfg=dict(
            input_size=[3, 448, 448], mean=[.5]*3, std=[.5]*3, interpolation="bicubic"))
        (self.wd / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        self.save = ["--save", str(self.data), "--operator-key"]

    def reject(self, args):
        with self.assertRaises(SystemExit) as error:
            cli.main(args)
        self.assertEqual(error.exception.code, 2)

    def test_preview_and_manager_round_trip(self):
        cli.main([])
        preview = json.loads(self.output.getvalue())
        self.assertFalse(self.data.exists())
        self.prompt.assert_not_called()
        token = "Test_Secret-" * 4
        self.prompt.return_value = token
        cli.main([*self.save, "--wd-models", str(self.wd), "--yolo-models", str(self.yolo)])
        catalog = SimpleNamespace(data=self.data)
        row = _settings(catalog)["full-vit"]
        self.assertEqual([row], preview["profiles"])
        self.assertEqual(row["local"]["python"], sys.executable)
        self.assertEqual(row["profile"]["tagger"]["weights_sha256"], sha256(self.weights.read_bytes()).hexdigest())
        self.assertEqual(row["profile"]["tagger"]["labels_sha256"], sha256(self.labels.read_bytes()).hexdigest())
        workspace = Memory(CPU_VIT_SCRATCH + 4, 0)
        cpu = row["local"]["devices"]["cpu"]
        self.assertEqual(Memory(**cpu["workspace"]), workspace)
        self.assertEqual(cpu["versions_sha256"], "a"*64)
        digest = sha256(token.encode()).hexdigest()
        self.assertEqual(_authority(catalog), ("standalone", digest))
        self.assertNotIn(digest, self.output.getvalue())
        self.assertNotIn(token, self.output.getvalue())
        for path in self.data.iterdir():
            self.assertNotIn(token.encode(), path.read_bytes())
            if os.name == "posix":
                self.assertEqual(path.stat().st_mode & 0o077, 0)

    def test_clean_pin_invocation(self):
        with patch.dict(os.environ, {"PYTHONPATH": "foreign", "PYTHONHOME": "foreign",
                                     "PATH": "foreign", "SECRET": "foreign"}):
            cli.main(["--preview"])
        self.run_pin.assert_called_once()
        command, = self.run_pin.call_args.args
        options = self.run_pin.call_args.kwargs
        self.assertEqual(command[:4], [sys.executable, "-B", "-s", "-c"])
        self.assertEqual(command[-2:], [str(self.wd), str(CPU_VIT_SCRATCH + 4)])
        self.assertEqual(options["cwd"], cli.ROOT)
        self.assertEqual(options["stdin"], cli.subprocess.DEVNULL)
        env = options["env"]
        self.assertEqual(env["PYTHONNOUSERSITE"], "1")
        self.assertEqual(env["PYTHONUTF8"], "1")
        self.assertFalse({"SECRET", "PYTHONHOME", "PYTHONPATH"} & env.keys())
        system = Path(env.get("SystemRoot", r"C:\Windows")) / "System32"
        self.assertEqual(env["PATH"], os.pathsep.join(
            (str(Path(sys.executable).parent), str(system) if os.name == "nt" else os.defpath)))

    def test_worker_v2(self):
        workspace = Memory(CPU_VIT_SCRATCH + 4, 0)
        settings = dict(wd_models={"vit": self.wd}, yolo_models={}, device="cpu")
        flags = SimpleNamespace(no_user_site=1, utf8_mode=1)
        worker = SimpleNamespace(flags=flags, argv=["-c", str(self.wd), str(workspace.ram)])
        with patch.object(cli, "sys", worker), patch("importlib.metadata.version", return_value="1"):
            expected = version_pin(settings, workspace, schema=V2)
            cli._pin_worker()
            flags.no_user_site = 0
            with self.assertRaises(ValueError):
                cli._pin_worker()
        self.assertEqual(self.output.getvalue(), expected + "\n")

    def test_incompatible_python_no_fallback(self):
        for code, output in ((1, b"a"*64 + b"\n"), (0, b"bad\n"), (0, b"log\n" + b"a"*64 + b"\n")):
            self.run_pin.return_value = SimpleNamespace(returncode=code, stdout=output)
            self.reject(self.save)
        self.run_pin.side_effect = cli.subprocess.TimeoutExpired("python", 180)
        self.reject(["--preview"])
        self.prompt.assert_not_called()
        self.assertFalse(self.data.exists())

    def test_replaced_key_and_config_survive_write_failure(self):
        self.prompt.return_value = "x"*43
        key = self.data / "tag-operator.sha256"
        config = self.data / "tag-execution.json"
        fdopen = os.fdopen

        def fail_second_open(fd, *args, **kwargs):
            if not config.exists():
                return fdopen(fd, *args, **kwargs)
            os.close(fd)
            for path in (key, config):
                path.rename(path.with_suffix(".original"))
                path.write_bytes(b"foreign")
            raise OSError("write failed")

        with patch.object(os, "fdopen", side_effect=fail_second_open):
            self.reject(self.save)
        for path in (key, config):
            self.assertEqual(path.read_bytes(), b"foreign")

    def test_existing_files(self):
        self.data.mkdir()
        for name in ("tag-execution.json", "tag-operator.sha256", "optimizer-access.json"):
            with self.subTest(name=name):
                path = self.data / name
                path.write_bytes(b"keep")
                self.reject(self.save)
                self.assertEqual(list(self.data.iterdir()), [path])
                self.assertEqual(path.read_bytes(), b"keep")
                path.unlink()
        self.prompt.assert_not_called()
        cli.main(self.save[:-1])
        self.assertEqual(list(self.data.iterdir()), [self.data / "tag-execution.json"])
        self.reject(self.save[:-1])

    def test_bad_key(self):
        self.prompt.return_value = "bad secret"
        self.reject(self.save)
        self.assertNotIn("bad secret", self.output.getvalue())
        self.assertFalse(self.data.exists())

    def test_invalid_inputs_before_prompt(self):
        self.reject([*self.save, "--wd-models", str(self.wd / "..")])
        self.reject([*self.save, "--yolo-models", str(self.data)])
        with patch.object(cli, "file_digest", return_value="0" * 64):
            self.reject(self.save)
        self.labels.write_bytes(b"name,category\nbow,0\nhat,0\n")
        self.reject(self.save)
        self.labels.write_bytes(b"name,category\nbow,0\n")
        self.weights.write_bytes(self.weights.read_bytes().replace(b"F32", b"F16"))
        self.reject(self.save)
        self.weights.unlink()
        self.reject(self.save)
        self.prompt.assert_not_called()
        self.assertFalse(self.data.exists())

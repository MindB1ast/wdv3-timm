"""Synthetic and opt-in pinned R3 tests; no CUDA, installation or imports from staging."""

from contextlib import ExitStack, redirect_stdout
from hashlib import sha256
from importlib.metadata import PackageNotFoundError
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from audit import pod_standalone_bundle as bundle, pod_standalone_models as models
from audit import pod_tenant_version as operator
from Scripts import optimizer_versions
from wdv3_server import inference, standalone
from wdv3_server.archive_stream import V2
from wdv3_server.manifest import Memory


@unittest.skipUnless(os.environ.get("WDV3_REAL_TENANT_VERSION") == "1", "opt-in local R3")
class ReleaseVersionTests(unittest.TestCase):
    def test_pinned_r3_workspace(self):
        env = os.environ
        report = operator.expected_versions(
            env["CODE_DIR"], env["MODELS_DIR"], standalone_sha256=env["CODE"],
            models_sha256=env["MODELS"], ram=1073741824, vram=2147483648)
        # Operator baseline wdv3-version-r3-414781ba0ba94b7bac4b84c060166252.log.
        self.assertEqual(report["expected_versions_sha256"], {
            "Full": "9d42cfa52c34d32c55b9af9c31869d669453c0530b375554f309107760c8779f",
            "Full+Person+Face": "c867a397e52cfe5318e2480bd96f173a4faf2ec94298520fb9e79272a6d6319d",
        })


class TenantVersionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.code = self.root / "standalone"
        self.data = self.root / "models"
        repo = self.root / "repo"
        for name in bundle.SOURCES:
            path = repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"raise AssertionError({name!r})\n".encode())
        self.logic = (optimizer_versions, operator.optimizer_contract, operator.metric_math,
                      operator.contract, operator.archive_stream)
        for module in self.logic:
            path = repo / Path(module.__file__).relative_to(operator.CHECKOUT)
            path.write_bytes(Path(module.__file__).read_bytes().replace(b"\r\n", b"\n"))
            self.enterContext(patch.object(module, "__file__", str(path)))
        self.enterContext(patch.object(operator, "CHECKOUT", repo))

        wheels = self.root / "wheelhouse"
        wheels.mkdir()
        self.pins, _ = bundle._policy()
        for dist, pin in self.pins.items():
            path = wheels / pin["file"]
            version = pin["version"]
            with ZipFile(path, "w") as wheel:
                wheel.writestr(f"{dist}-{version}.dist-info/METADATA",
                               f"Name: {dist}\nVersion: {version}\n\n")
            pin["sha256"] = sha256(path.read_bytes()).hexdigest()
        lock = bundle.cuda._load_lock()[0]
        for requirement, entry in lock["wheels"].items():
            dist = requirement.split("==")[0].lower().replace("_", "-")
            entry[1] = self.pins[dist]["sha256"]
        (repo / "audit").mkdir()
        (repo / "audit" / bundle.cuda.LOCK_NAME).write_bytes(json.dumps(lock).encode())
        self.enterContext(patch.object(bundle.cuda, "REPO_ROOT", repo))
        code_pin = bundle.assemble(self.code, wheels)["manifest_sha256"]
        for module in self.logic:
            path = Path(module.__file__)
            path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))

        source = self.root / "source"
        wd = source / "taggers" / models.CA
        wd.mkdir(parents=True)
        (wd / "model.safetensors").write_bytes(b"fixture")
        (wd / "selected_tags.csv").write_bytes(b"name,category\ncat,0\n")
        (wd / "config.json").write_bytes(
            b'{"architecture":"caformer_b36","pretrained_cfg":{"input_size":[3,448,448]}}')
        (wd / "preprocess.json").write_bytes(b'{"test":["resize"]}')
        (wd / "tagger-source.json").write_bytes(json.dumps(dict(repo_id=models.CA)).encode())
        cache = wd / models.CACHE
        cache.parent.mkdir(parents=True)
        cache.write_bytes(b"a" * 40 + b"\n")
        (source / "yolo").mkdir()
        for role, name in models.YOLO.items():
            (source / "yolo" / name).write_bytes(role.encode())
        self.enterContext(patch.dict(models.CA_PINS, {
            name: sha256((wd / name).read_bytes()).hexdigest() for name in models.CA_PINS}))
        data_pin = models.preview(source, model="caformer")["manifest_sha256"]
        models.assemble(source, self.data, model="caformer", expected_manifest_sha256=data_pin)
        self.enterContext(patch.object(operator, "R3", (code_pin, data_pin)))
        self.args = dict(standalone=self.code, models_dir=self.data, standalone_sha256=code_pin,
                         models_sha256=data_pin, ram=12345678, vram=98765432)

    def test_native_v2_both_snapshots(self):
        def installed(name):
            if name == "transformers":
                raise PackageNotFoundError(name)
            return self.pins[name.lower()]["version"]

        with patch("importlib.metadata.version", side_effect=AssertionError):
            expected = operator.expected_versions(**self.args)["expected_versions_sha256"]
        self.assertNotEqual(expected["Full"], expected["Full+Person+Face"])
        config = dict(device="cuda", wd_models=self.data / "wd", yolo_models=self.data / "yolo")
        workspace = Memory(self.args["ram"], self.args["vram"])
        app = self.code / "app"
        # Redirect only the native functions' file reads. The functions themselves
        # are imported from the trusted checkout, never the synthetic app.
        with patch.object(inference, "__file__", str(app / "wdv3_server/inference.py")), \
                patch.object(optimizer_versions, "_ROOT", app), \
                patch("importlib.metadata.version", side_effect=installed):
            for mode, enabled in (("Full", False), ("Full+Person+Face", True)):
                profile = dict(tagger=dict(model=models.CA), detectors=[
                    dict(enabled=enabled, model_path=name) for name in models.YOLO.values()])
                session = self.root / mode
                session.mkdir()
                with self.subTest(mode=mode), ExitStack() as lifetime:
                    settings = standalone._settings(config, profile, session, lifetime)
                    self.assertEqual(expected[mode], inference.version_pin(settings, workspace, schema=V2))

    def test_reject_drift(self):
        for key, value in (("ram", True), ("ram", 0), ("vram", -1), ("vram", 0),
                           ("standalone_sha256", "0"*64), ("models_sha256", "0"*64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                operator.expected_versions(**{**self.args, key: value})
        for path in (self.code / "app/Scripts/model.py", self.code / bundle.REQUIREMENTS,
                     self.code / "wheels" / self.pins["torch"]["file"],
                     self.data / "wd" / models.CA / "selected_tags.csv",
                     self.data / "yolo" / models.YOLO["face"]):
            original = path.read_bytes()
            path.write_bytes(original + b"!")
            with self.subTest(name=path.name), self.assertRaises(ValueError):
                operator.expected_versions(**self.args)
            path.write_bytes(original)

    def test_checkout_accepts_crlf_but_refuses_source_drift(self):
        self.assertTrue(operator.expected_versions(**self.args)["ok"])
        for module in self.logic:
            path = Path(module.__file__)
            original = path.read_bytes()
            path.write_bytes(original + b"# drift\r\n")
            with self.subTest(module=module.__name__), self.assertRaises(operator.CheckoutDrift):
                operator.expected_versions(**self.args)
            path.write_bytes(original)

    def test_metadata_must_match_lock_even_with_matching_wheel_hash(self):
        pin = self.pins["torch"]
        wheels = self.root / "wheelhouse"
        path = wheels / pin["file"]
        lock_path = bundle.cuda.REPO_ROOT / "audit" / bundle.cuda.LOCK_NAME
        lock = json.loads(lock_path.read_bytes())
        for index, headers in enumerate(("Name: other\nVersion: " + pin["version"],
                                         "Name: torch\nVersion: 0",
                                         "Name: torch\nVersion: " + pin["version"] + "\nVersion: 0")):
            with ZipFile(path, "w") as wheel:
                wheel.writestr(f"torch-{pin['version']}.dist-info/METADATA", headers + "\n\n")
            lock["wheels"]["torch==" + pin["version"]][1] = sha256(path.read_bytes()).hexdigest()
            lock_path.write_bytes(json.dumps(lock).encode())
            # Rebuild requirements and manifest, then explicitly trust even the
            # substituted synthetic release. Only the metadata check should fail.
            changed = self.root / f"changed-{index}"
            new_pin = bundle.assemble(changed, wheels)["manifest_sha256"]
            args = dict(self.args, standalone=changed, standalone_sha256=new_pin)
            with self.subTest(index=index), patch.object(operator, "R3", (new_pin, args["models_sha256"])):
                with self.assertRaisesRegex(ValueError, "engine lock mismatch"):
                    operator.expected_versions(**args)

    def test_cli_aggregates_only(self):
        argv = ["--standalone", str(self.code), "--models", str(self.data),
                "--standalone-sha256", operator.R3[0], "--models-sha256", operator.R3[1],
                "--ram", "12345678", "--vram", "98765432"]
        for args, status in ((argv, 0), (argv[:-2], 1), (argv + ["private-value"], 1)):
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(operator.main(args), status)
            text = output.getvalue()
            self.assertNotIn(self.root.name, text)
            self.assertNotIn("private-value", text)
            report = json.loads(text)
            if status:
                self.assertEqual(report, {"ok": False})
            else:
                self.assertEqual(set(report["expected_versions_sha256"]), {"Full", "Full+Person+Face"})

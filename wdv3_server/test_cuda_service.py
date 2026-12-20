"""Light synthetic tests for the CUDA service entry point.

No CUDA, no torch, no network, no Docker and no real models: torch
is faked in sys.modules and CUDA/platform probes are patched seams.
Mostly the tag/search factories are mocked, but one test exercises
the real factories and Journal through the ASGI lifespan (skipped
when FastAPI is absent, e.g. outside ``.venv-manager``). Importing
``cuda_service`` itself must stay free of heavy modules.
"""
import asyncio
import hashlib
from contextlib import closing
import importlib.util
import json
import sqlite3
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from .archive_stream import V2
from .contract import PROTOCOL, digest
from .manifest import LIMITS, Memory, Original, schedule
from .resident_models import ResidentModels
from . import cuda_service

PIN = "b" * 64
CSV = b"name,category\nbow,0\nhero,4\nsafe,9\n"
PROFILE = dict(schema_version=1, name="ready", tagger=dict(model="vit"),
               detectors=[], full=dict(gen_threshold=.6, char_threshold=.7))
WD_CONFIG = dict(
    architecture="vit_base_patch16_224", num_classes=3,
    tags=["bow", "hero", "safe"],
    pretrained_cfg=dict(input_size=[3, 224, 224], mean=[0, 0, 0],
                        std=[0, 0, 0], interpolation="bilinear"))


async def asgi_get(app, token):
    """One in-memory ASGI GET (no sockets, no httpx) -> (status, json)."""
    messages = []
    scope = dict(type="http", http_version="1.1", method="GET", scheme="http",
                 path="/v1/health", raw_path=b"/v1/health", query_string=b"",
                 root_path="",
                 headers=[(b"authorization", ("Bearer " + token).encode())],
                 client=("127.0.0.1", 12345), server=("127.0.0.1", 8189))

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        messages.append(message)

    await app(scope, receive, send)
    status = next(m["status"] for m in messages if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in messages
                    if m["type"] == "http.response.body")
    return status, json.loads(body)


def fake_torch(available, info=(111, 222)):
    module = ModuleType("torch")
    module.cuda = SimpleNamespace(
        is_available=lambda: available, mem_get_info=lambda: info)
    return module


class CudaServiceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.wd = self.root / "wd"
        self.wd.mkdir()
        (self.wd / "model.safetensors").write_bytes(b"fixture-weights")
        (self.wd / "selected_tags.csv").write_bytes(CSV)
        (self.wd / "config.json").write_text(json.dumps(WD_CONFIG))
        self.yolo = self.root / "person.pt"
        self.yolo.write_text("fixture")
        self.volume = self.root
        self.entry = Original("a" * 32, hashlib.sha256(b"img").hexdigest(),
                              100, "png", 10, 10)
        self.plan = self.plan_for("tag", (PROFILE,))
        self.isolation_calls = 0
        self.env_commitment = hashlib.sha256(b"env-a").hexdigest()

    def plan_for(self, role, profiles):
        from .contract import Plan

        return Plan(PROTOCOL, "a" * 32, 1, role,
                    "ordinary" if role == "tag" else "search",
                    None if role == "tag" else "c" * 64,
                    (self.entry.commitment,), schedule((self.entry,)),
                    digest(list(profiles)), LIMITS, PIN,
                    hashlib.sha256(CSV).hexdigest())

    def raw_config(self, role="tag", *, serve=True, **over):
        plan = self.plan if role == "tag" else self.plan_for(role, (PROFILE,))
        config = dict(
            role=role, plan=asdict(plan), entries=[asdict(self.entry)],
            profiles=[dict(PROFILE)],
            grants=dict(protocol=PROTOCOL, session_id=plan.session_id,
                        generation=plan.generation, role=role,
                        plans=[plan.sha256]),
            directory=str(self.root / "archive"),
            workspace=dict(ram=1 << 30, vram=1 << 30),
            settings=dict(wd_models={"vit": str(self.wd)},
                          yolo_models={"person.pt": str(self.yolo)},
                          device="cuda"),
            cdn_pins={},
            ssh_user="poduser",
            host_pin="host.example ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAItest",
            volume=str(self.volume))
        if serve:
            config.update(token="t" * 64, journal_id="d" * 32)
        config.update(over)
        return config

    def patch_seams(self):
        def isolation(validated, journal_path):
            self.isolation_calls += 1
            return SimpleNamespace(node="fake-node",
                                   commitment=self.env_commitment)

        return (patch.object(cuda_service, "_version_pin", return_value=PIN),
                patch.object(cuda_service, "_check_isolation", isolation),
                patch.object(cuda_service, "available_memory",
                             lambda: Memory(8 << 30, 4 << 30)))

    def test_import_is_light(self):
        import subprocess

        expected = Path(__file__).resolve().with_name("cuda_service.py").resolve()
        probe = (
            "import sys\n"
            "from pathlib import Path\n"
            "expected = Path(sys.argv[1])\n"
            "sys.path.insert(0, str(expected.parents[1]))\n"
            "from wdv3_server import cuda_service\n"
            "actual = Path(cuda_service.__file__).resolve()\n"
            "if actual != expected:\n"
            "    raise AssertionError(f'Imported {actual}, expected {expected}')\n"
            "blocked = ('torch', 'PIL', 'numpy', 'fastapi', 'uvicorn',\n"
            "           'Scripts', 'wdv3_server.inference')\n"
            "prefixes = tuple(name + '.' for name in blocked)\n"
            "for name in sys.modules:\n"
            "    if name in blocked or name.startswith(prefixes):\n"
            "        raise AssertionError(f'Unexpected import: {name}')\n"
            "if 'hooks' in vars(cuda_service):\n"
            "    raise AssertionError('Unexpected cuda_service.hooks')\n"
        )
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", probe, str(expected)],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_validate_ok_normalizes(self):
        version = Mock(return_value=PIN)
        with patch.object(cuda_service, "_version_pin", version):
            validated = cuda_service.validate_config(self.raw_config(),
                                                     action="serve")
        self.assertEqual(validated["settings"]["device"], "cuda")
        self.assertIsInstance(validated["settings"]["wd_models"]["vit"], Path)
        self.assertEqual(validated["workspace"], Memory(1 << 30, 1 << 30))
        self.assertEqual(version.call_args.args[0]["device"], "cuda")

    def test_validate_rejects_bad_configs(self):
        cases = {
            "role evaluate": self.raw_config(role="tag") | {"role": "evaluate"},
            "serve without token": {k: v for k, v in
                                    self.raw_config().items() if k != "token"},
            "token on init": self.raw_config(serve=False) | {"token": "t" * 64},
            "hooks key": self.raw_config() | {"hooks": {}},
            "cpu device": self.raw_config(settings=dict(
                wd_models={"vit": str(self.wd)}, yolo_models={}, device="cpu")),
            "sam settings extra": self.raw_config(settings=dict(
                wd_models={"vit": str(self.wd)}, yolo_models={},
                device="cuda", sam_models={})),
            "missing wd weights": self.raw_config(settings=dict(
                wd_models={"vit": str(self.root / "nope")},
                yolo_models={}, device="cuda")),
            "missing yolo file": self.raw_config(settings=dict(
                wd_models={"vit": str(self.wd)},
                yolo_models={"person.pt": str(self.root / "gone.pt")},
                device="cuda")),
            "zero vram workspace": self.raw_config(
                workspace=dict(ram=1 << 30, vram=0)),
            "relative directory": self.raw_config(directory="archive"),
            "wrong grants": self.raw_config(grants=dict(
                protocol=PROTOCOL, session_id="a" * 32, generation=1,
                role="tag", plans=["0" * 64])),
            "cdn pins mismatch": self.raw_config(entries=[
                dict(asdict(self.entry), ref="e" * 32, cdn_md5="f" * 32,
                     image_sha256=self.entry.image_sha256)]),
            "tag two profiles": self.raw_config(profiles=[PROFILE, PROFILE]),
            "schema key (v1 switch)": self.raw_config() | {"schema": "v1"},
            "models_root key (never from client JSON)": self.raw_config() | {
                "models_root": "/tmp"},
            "resident key (never from client JSON)": self.raw_config() | {
                "resident": {"role": "tag", "device": "cuda"}},
        }
        for name, config in cases.items():
            with self.subTest(case=name):
                with patch.object(cuda_service, "_version_pin",
                                  return_value=PIN):
                    with self.assertRaises(ValueError):
                        cuda_service.validate_config(config, action=(
                            "init" if "token" not in config else "serve"))

    def test_models_physical_helper_ok_traversal_and_symlink(self):
        root = self.root / "models-root"
        wd = root / "vit"
        wd.mkdir(parents=True)
        (wd / "model.safetensors").write_bytes(b"w")
        (wd / "selected_tags.csv").write_bytes(CSV)
        (wd / "config.json").write_text(json.dumps(WD_CONFIG))
        (root / "person.pt").write_bytes(b"y")
        settings = dict(wd_models={"vit": "/models/vit"},
                        yolo_models={"person.pt": "/models/person.pt"})
        cuda_service._check_models_physical(settings, str(root))
        traversal = dict(settings, wd_models={"vit": "/models/../outside"})
        with self.assertRaises(ValueError):
            cuda_service._check_models_physical(traversal, str(root))
        outside = self.root / "outside.txt"
        outside.write_text("outside\n", encoding="utf-8")
        (wd / "config.json").unlink()
        try:
            (wd / "config.json").symlink_to(outside)
        except OSError:
            self.skipTest("no symlink privilege on this host")
        with self.assertRaises(ValueError):
            cuda_service._check_models_physical(settings, str(root))

    def test_models_physical_symlink_refused_in_validate_before_reads(self):
        # /models placement profile: a nested symlink in the wd folder
        # refuses validate_config before profiles/weights are read.
        root = self.root / "models-root"
        wd = root / "vit"
        wd.mkdir(parents=True)
        (wd / "model.safetensors").write_bytes(b"w")
        (wd / "selected_tags.csv").write_bytes(CSV)
        outside = self.root / "outside.txt"
        outside.write_text("outside\n", encoding="utf-8")
        try:
            (wd / "config.json").symlink_to(outside)
        except OSError:
            self.skipTest("no symlink privilege on this host")
        raw = self.raw_config(settings=dict(
            wd_models={"vit": "/models/vit"}, yolo_models={}, device="cuda"))
        with patch.object(cuda_service, "MODELS_PLACEMENT_ROOT", str(root)), \
                patch.object(cuda_service, "_version_pin", return_value=PIN):
            with self.assertRaises(ValueError):
                cuda_service.validate_config(raw, action="serve")

    def test_models_physical_refusal_before_any_model_reads(self):
        # /models placement profile missing physically: init and serve
        # both refuse in the physical check, before _check_profiles has
        # read (or hashed) any model/metadata file at all.
        root = self.root / "models-root"
        root.mkdir()  # no vit/ inside: /models/vit cannot resolve
        settings = dict(wd_models={"vit": "/models/vit"}, yolo_models={},
                        device="cuda")
        reads = []
        real_sha = cuda_service._file_sha256

        def counting_sha(path):
            reads.append(Path(path).name)
            return real_sha(path)

        journal = self.root / "jobs.sqlite"
        with patch.object(cuda_service, "MODELS_PLACEMENT_ROOT", str(root)), \
                patch.object(cuda_service, "_file_sha256",
                             side_effect=counting_sha), \
                patch.object(cuda_service, "_version_pin", return_value=PIN):
            serve_raw = self.raw_config(settings=settings)
            with self.assertRaises(ValueError):
                cuda_service.validate_config(serve_raw, action="serve")
            self.assertEqual(reads, [])
            init_raw = self.raw_config(serve=False, settings=settings)
            with self.assertRaises(ValueError):
                cuda_service.init_journal(init_raw, journal)
            self.assertEqual(reads, [])
        self.assertFalse(journal.exists())
        self.assertFalse(journal.with_name(journal.name + ".bindings").exists())

    def test_validate_rejects_wrong_version_pin(self):
        with patch.object(cuda_service, "_version_pin", return_value="0" * 64):
            with self.assertRaises(ValueError):
                cuda_service.validate_config(self.raw_config(), action="serve")

    def test_cuda_free_vram_fails_closed_without_cuda(self):
        with patch.dict(sys.modules, {"torch": fake_torch(False)}):
            with self.assertRaises(ValueError):
                cuda_service._cuda_free_vram()
        with patch.dict(sys.modules, {"torch": fake_torch(True, (111, 222))}):
            self.assertEqual(cuda_service._cuda_free_vram(), 111)

    def test_available_memory_combines_ram_and_vram(self):
        with patch.object(cuda_service, "_cuda_free_vram", return_value=999), \
                patch("wdv3_server.runtime.available",
                      return_value=Memory(555, 0)):
            self.assertEqual(cuda_service.available_memory(), Memory(555, 999))

    def test_build_spec_single_plan(self):
        with patch.object(cuda_service, "_version_pin", return_value=PIN):
            validated = cuda_service.validate_config(self.raw_config(),
                                                     action="serve")
        spec = cuda_service.build_spec(validated)
        self.assertEqual(spec.plan.role, "tag")
        self.assertEqual(len(spec.profiles), 1)

    def init_journal(self, role="tag", journal=None):
        journal = journal or (self.root / role / "jobs.sqlite")
        journal.parent.mkdir(parents=True, exist_ok=True)
        seams = self.patch_seams()
        for seam in seams:
            seam.start()
        self.addCleanup(lambda: [s.stop() for s in reversed(seams)])
        journal_id = cuda_service.init_journal(
            self.raw_config(role=role, serve=False), journal)
        return journal, journal_id

    def test_init_then_build_tag_and_search_apps(self):
        for role, factory_name in (("tag", "create_tag_app"),
                                   ("search", "create_search_app")):
            with self.subTest(role=role):
                journal, journal_id = self.init_journal(role)
                self.assertEqual(len(journal_id), 32)
                self.assertTrue(journal.is_file())
                fake_app = SimpleNamespace(state=SimpleNamespace())
                raw = self.raw_config(role=role)
                raw["journal_id"] = journal_id
                with patch(f"wdv3_server.inference.{factory_name}",
                           return_value=fake_app) as factory:
                    app = cuda_service.build_app(raw, journal)
                self.assertIs(app, fake_app)
                kwargs = factory.call_args.kwargs
                self.assertEqual(kwargs["schema"], V2)  # mandatory v2
                self.assertEqual(kwargs["settings"]["device"], "cuda")
                self.assertNotIn("hooks", kwargs)
                # One-shot path unchanged: no resident kwarg at all.
                self.assertNotIn("resident", kwargs)
                self.assertIs(kwargs["available"], cuda_service.available_memory)
                if role == "search":
                    probe = kwargs["environment_probe"]
                    self.assertTrue(callable(probe))
                    before = self.isolation_calls
                    probe()
                    self.assertEqual(self.isolation_calls, before + 1)
                else:
                    self.assertNotIn("environment_probe", kwargs)

    def test_build_threads_one_resident_owner_into_two_slot_apps(self):
        # One caller-owned ResidentModels, two journals (slots) of the
        # same role: the identical owner object reaches both factories.
        owner = ResidentModels(role="tag", device="cuda")
        apps = []
        with patch("wdv3_server.inference.create_tag_app") as factory:
            factory.side_effect = lambda **kwargs: apps.append(kwargs) or SimpleNamespace(
                state=SimpleNamespace())
            for slot in ("slot-a", "slot-b"):
                journal = self.root / slot / "jobs.sqlite"
                _, journal_id = self.init_journal("tag", journal)
                raw = self.raw_config(role="tag")
                raw["journal_id"] = journal_id
                app = cuda_service.build_app(raw, journal, resident=owner)
                self.assertIsNotNone(app)
        self.assertEqual(factory.call_count, 2)
        for kwargs in apps:
            self.assertIs(kwargs["resident"], owner)
            self.assertNotIn("hooks", kwargs)
        # Building apps neither opens a portion nor closes the owner:
        # lifetime stays with the caller.
        snapshot = owner.snapshot()
        self.assertFalse(snapshot["closed"])
        self.assertFalse(snapshot["active"])
        owner.close()

    def test_build_refuses_mismatched_resident_owner(self):
        journal, journal_id = self.init_journal()
        raw = self.raw_config()
        raw["journal_id"] = journal_id
        closed = ResidentModels(role="tag", device="cuda")
        closed.close()
        cases = {
            "wrong role": ResidentModels(role="search", device="cuda"),
            "wrong device": ResidentModels(role="tag", device="cpu"),
            "closed owner": closed,
            "not a ResidentModels": SimpleNamespace(
                role="tag", device="cuda", snapshot=lambda: {"closed": False}),
        }
        for name, owner in cases.items():
            with self.subTest(case=name):
                with patch("wdv3_server.inference.create_tag_app") as factory:
                    with self.assertRaises(ValueError):
                        cuda_service.build_app(raw, journal, resident=owner)
                factory.assert_not_called()

    def test_build_refuses_without_cuda_no_factory_call(self):
        journal, journal_id = self.init_journal()
        raw = self.raw_config()
        raw["journal_id"] = journal_id
        with patch.object(cuda_service, "available_memory",
                          side_effect=ValueError("CUDA unavailable")), \
                patch("wdv3_server.inference.create_tag_app") as factory:
            with self.assertRaises(ValueError):
                cuda_service.build_app(raw, journal)
        factory.assert_not_called()

    def test_init_refuses_existing_journal(self):
        journal, _ = self.init_journal()
        with self.assertRaises((OSError, ValueError)):
            cuda_service.init_journal(self.raw_config(serve=False), journal)

    def test_profile_wd_and_detector_preflight_rejects(self):
        def with_profile(**changes):
            profile = dict(PROFILE)
            profile.update(changes)
            return self.raw_config(profiles=[profile])

        def detector(**changes):
            base = dict(name="person", kind="yolo", model_path="person.pt",
                        confidence=.3, classes=[0])
            return dict(base, **changes)

        sam = dict(name="thing", kind="sam", prompt="x", confidence=.5,
                   mask_threshold=.5, min_mask_area_px=10, max_regions=5)
        cases = {
            "missing char_threshold": with_profile(
                full=dict(gen_threshold=.6)),
            "enabled sam detector": with_profile(detectors=[sam]),
            "yolo dog detector": with_profile(detectors=[detector(name="dog")]),
            "unbound yolo model": with_profile(
                detectors=[detector(model_path="missing.pt")]),
            "detector hash mismatch": with_profile(
                detectors=[detector(model_sha256="0" * 64)]),
        }
        # WD folder variants: no config.json / wrong architecture family.
        for name in ("noconfig", "wrongarch"):
            folder = self.root / name
            folder.mkdir()
            (folder / "model.safetensors").write_bytes(b"w")
            (folder / "selected_tags.csv").write_bytes(CSV)
            if name == "wrongarch":
                bad = dict(WD_CONFIG, architecture="swinv2_base_patch4_224")
                (folder / "config.json").write_text(json.dumps(bad))
            cases[f"wd {name}"] = self.raw_config(settings=dict(
                wd_models={"vit": str(folder)}, yolo_models={}, device="cuda"))
        # Vocabulary pin mismatch against the actual CSV.
        from .contract import Plan
        vocab_config = self.raw_config()
        vocab_config["plan"] = dict(vocab_config["plan"],
                                    vocabulary_sha256="0" * 64)
        changed = Plan(**dict(vocab_config["plan"],
                              inputs=tuple(vocab_config["plan"]["inputs"]),
                              ends=tuple(vocab_config["plan"]["ends"])))
        vocab_config["grants"]["plans"] = [changed.sha256]
        cases["vocabulary mismatch"] = vocab_config
        for name, config in cases.items():
            with self.subTest(case=name):
                with patch.object(cuda_service, "_version_pin",
                                  return_value=PIN):
                    with self.assertRaises(ValueError):
                        cuda_service.validate_config(config, action="serve")
        # A disabled bad detector is skipped by the calculators: allowed.
        ok = with_profile(detectors=[dict(sam, enabled=False)])
        with patch.object(cuda_service, "_version_pin", return_value=PIN):
            cuda_service.validate_config(ok, action="serve")

    def test_stock_21_column_dictionary_accepted_and_negatives(self):
        # The reviewed stock dictionary carries 21 columns; extra fields
        # are accepted byte-for-byte, name/category must stay unambiguous.
        header = ["tag_id", "name", "category"] + [f"c{i}" for i in range(4, 22)]
        rows = [["1", "bow", "0"], ["2", "hero", "4"], ["3", "safe", "9"]]
        counter = [0]

        def folder_with(csv_text, config=None):
            counter[0] += 1
            folder = self.root / f"wd21-{counter[0]}"
            folder.mkdir()
            (folder / "model.safetensors").write_bytes(b"w")
            (folder / "selected_tags.csv").write_bytes(csv_text.encode())
            cfg = dict(WD_CONFIG)
            cfg.update(tags=["bow", "hero", "safe"], num_classes=3)
            if config:
                cfg.update(config)
            (folder / "config.json").write_text(json.dumps(cfg))
            return folder

        def csv_of(head, body):
            lines = [",".join(head)] + [",".join(
                row + ["x"] * (len(head) - len(row))) for row in body]
            return "\n".join(lines) + "\n"

        def config_for(folder, csv_text):
            plan = self.plan_for("tag", (PROFILE,))
            from dataclasses import replace as _replace
            plan = _replace(plan, vocabulary_sha256=hashlib.sha256(
                csv_text.encode()).hexdigest())
            config = self.raw_config(
                plan=asdict(plan),
                grants=dict(protocol=PROTOCOL, session_id=plan.session_id,
                            generation=plan.generation, role="tag",
                            plans=[plan.sha256]),
                settings=dict(wd_models={"vit": str(folder)},
                              yolo_models={}, device="cuda"))
            return config

        good_csv = csv_of(header, rows)
        with patch.object(cuda_service, "_version_pin", return_value=PIN):
            cuda_service.validate_config(
                config_for(folder_with(good_csv), good_csv), action="serve")
        negatives = {
            "duplicate fieldname": csv_of(["tag_id", "name", "name"] + header[3:], rows),
            "missing category": csv_of(["tag_id", "name"] + header[3:],
                                       [[r[0], r[1]] for r in rows]),
            "duplicate names": csv_of(header, [rows[0], rows[0], rows[2]]),
            "bad category": csv_of(header, [rows[0], ["2", "hero", "7"], rows[2]]),
            "extra field": csv_of(header, rows) + "4,extra,0," + ",".join(["x"] * 19) + "\n",
            "missing value": "\n".join(
                csv_of(header, rows).splitlines()[:-1]
                + [",".join(csv_of(header, rows).splitlines()[-1].split(",")[:-1])]) + "\n",
        }
        for name, csv_text in negatives.items():
            with self.subTest(case=name):
                folder = folder_with(csv_text)
                with patch.object(cuda_service, "_version_pin", return_value=PIN):
                    with self.assertRaises(ValueError):
                        cuda_service.validate_config(
                            config_for(folder, csv_text), action="serve")
        with self.subTest(case="config tags order"):
            folder = folder_with(good_csv, dict(tags=["hero", "bow", "safe"]))
            with patch.object(cuda_service, "_version_pin", return_value=PIN):
                with self.assertRaises(ValueError):
                    cuda_service.validate_config(
                        config_for(folder, good_csv), action="serve")

    def test_real_caformer_metadata_preflight(self):
        repo_root = Path(__file__).resolve().parents[1]
        wd = repo_root / "models/taggers/animetimm/caformer_b36.dbv4-full"
        person = repo_root / "models/yolo/person_yolov8s-seg.pt"
        face = repo_root / "models/yolo/face_yolov9c.pt"
        if not (wd.is_dir() and person.is_file() and face.is_file()):
            self.skipTest("real CAFormer delivery not present")

        def sha(path):
            with path.open("rb") as stream:  # streamed, never loaded
                return hashlib.file_digest(stream, "sha256").hexdigest()

        revision = (wd / ".cache/huggingface/download/config.json.metadata"
                    ).read_text().splitlines()[0].strip()
        labels_sha = sha(wd / "selected_tags.csv")

        def profile_with(rev):
            return dict(
                schema_version=1, name="ready",
                tagger=dict(model="animetimm/caformer_b36.dbv4-full",
                            weights_sha256=sha(wd / "model.safetensors"),
                            labels_sha256=labels_sha,
                            preprocess={"revision": rev} if rev else {}),
                full=dict(gen_threshold=.6, char_threshold=.7),
                detectors=[
                    dict(name="person", kind="yolo",
                         model_path="person_yolov8s-seg.pt", confidence=.3,
                         classes=[0], model_sha256=sha(person)),
                    dict(name="face", kind="yolo",
                         model_path="face_yolov9c.pt", confidence=.3,
                         classes=[0], model_sha256=sha(face))])

        def config_for(profile):
            from .contract import Plan
            plan = Plan(PROTOCOL, "a" * 32, 1, "tag", "ordinary", None,
                        (self.entry.commitment,), schedule((self.entry,)),
                        digest([profile]), LIMITS, PIN, labels_sha)
            return self.raw_config(
                plan=asdict(plan), profiles=[profile],
                grants=dict(protocol=PROTOCOL, session_id=plan.session_id,
                            generation=plan.generation, role="tag",
                            plans=[plan.sha256]),
                settings=dict(
                    wd_models={"animetimm/caformer_b36.dbv4-full": str(wd)},
                    yolo_models={"person_yolov8s-seg.pt": str(person),
                                 "face_yolov9c.pt": str(face)},
                    device="cuda"))

        with patch.object(cuda_service, "_version_pin", return_value=PIN):
            cuda_service.validate_config(config_for(profile_with(revision)),
                                         action="serve")
            wrong = "0" * 40 if revision != "0" * 40 else "1" * 40
            with self.assertRaises(ValueError):
                cuda_service.validate_config(config_for(profile_with(wrong)),
                                             action="serve")
            with self.assertRaises(ValueError):  # unpinned despite cache record
                cuda_service.validate_config(config_for(profile_with(None)),
                                             action="serve")

    def test_caformer_clean_delivery_metadata_pin_and_fingerprint(self):
        # Temp-only delivery: metadata files + a minimal revision record,
        # tiny placeholder weights (never the real model), no torch.
        from .contract import Plan

        wd_repo = "animetimm/caformer_b36.dbv4-full"
        revision = "a" * 40
        ops = [dict(type="pad_to_size", size=[384, 384],
                    background_color="white", interpolation="bilinear"),
               dict(type="resize", size=[384, 384]),
               dict(type="center_crop", size=[384, 384]),
               dict(type="maybe_to_tensor"),
               dict(type="normalize", mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5])]
        csv_bytes = b"name,category\nbow,0\nsafe,9\n"
        source_bytes = json.dumps({"repo_id": wd_repo}, indent=2).replace(
            "\n", "\r\n").encode()  # exact reviewed delivery bytes
        body = dict(repo_id=wd_repo, input_size=[3, 384, 384],
                    color_order="RGB", source="preprocess.json:test",
                    operations_json=json.dumps(
                        ops, sort_keys=True, separators=(",", ":"),
                        allow_nan=False),
                    dtype="float32", layout="CHW", batch_layout="NCHW",
                    pixel_range=[0.0, 1.0], schema_version=1,
                    revision=revision)
        fingerprint = hashlib.sha256(json.dumps(
            body, sort_keys=True, separators=(",", ":"),
            allow_nan=False).encode()).hexdigest()
        counter = [0]

        def build(fp=None):
            counter[0] += 1
            folder = self.root / f"clean-caformer-{counter[0]}"
            (folder / ".cache/huggingface/download").mkdir(parents=True)
            (folder / "model.safetensors").write_bytes(b"tiny-placeholder")
            (folder / "selected_tags.csv").write_bytes(csv_bytes)
            (folder / "config.json").write_text(json.dumps(dict(
                architecture="caformer_b36", num_classes=2,
                tags=["bow", "safe"],
                pretrained_cfg=dict(input_size=[3, 384, 384],
                                    mean=[0.5, 0.5, 0.5],
                                    std=[0.5, 0.5, 0.5],
                                    interpolation="bicubic"))))
            (folder / "preprocess.json").write_text(json.dumps(
                dict(pre=[ops[0]], test=ops, val=ops)))
            (folder / "tagger-source.json").write_bytes(source_bytes)
            (folder / ".cache/huggingface/download/config.json.metadata"
             ).write_bytes(revision.encode() + b"\n")
            pin = dict(repo_id=wd_repo, input_size=[3, 384, 384],
                       color_order="RGB", source="preprocess.json:test",
                       operations=ops, dtype="float32", layout="CHW",
                       batch_layout="NCHW", pixel_range=[0.0, 1.0],
                       schema_version=1, revision=revision,
                       fingerprint=fp or fingerprint)
            profile = dict(
                schema_version=1, name="ready",
                tagger=dict(model=wd_repo,
                            weights_sha256=hashlib.sha256(b"tiny-placeholder").hexdigest(),
                            labels_sha256=hashlib.sha256(csv_bytes).hexdigest(),
                            preprocess=pin),
                full=dict(gen_threshold=.6, char_threshold=.7), detectors=[])
            plan = Plan(PROTOCOL, "a" * 32, 1, "tag", "ordinary", None,
                        (self.entry.commitment,), schedule((self.entry,)),
                        digest([profile]), LIMITS, PIN,
                        hashlib.sha256(csv_bytes).hexdigest())
            config = self.raw_config(
                plan=asdict(plan), profiles=[profile],
                grants=dict(protocol=PROTOCOL, session_id=plan.session_id,
                            generation=plan.generation, role="tag",
                            plans=[plan.sha256]),
                settings=dict(wd_models={wd_repo: str(folder)},
                              yolo_models={}, device="cuda"))
            return config, folder

        with patch.object(cuda_service, "_version_pin", return_value=PIN):
            config, _ = build()
            cuda_service.validate_config(config, action="serve")
            with self.subTest(case="wrong fingerprint"):
                bad, _ = build(fp="0" * 64)
                with self.assertRaises(ValueError):
                    cuda_service.validate_config(bad, action="serve")
            for name in ("config.json", "preprocess.json",
                         "tagger-source.json", "selected_tags.csv"):
                with self.subTest(case=f"metadata lost: {name}"):
                    config, folder = build()
                    (folder / name).unlink()
                    with self.assertRaises(ValueError):
                        cuda_service.validate_config(config, action="serve")
            with self.subTest(case="tagger-source substituted bytes"):
                config, folder = build()
                (folder / "tagger-source.json").write_bytes(
                    json.dumps({"repo_id": wd_repo}).encode())
                with self.assertRaises(ValueError):
                    cuda_service.validate_config(config, action="serve")

    def test_workspace_admit_refuses_before_factory(self):
        journal, journal_id = self.init_journal()
        raw = self.raw_config()
        raw["journal_id"] = journal_id
        short = Memory((768 << 20) + (1 << 30) - 1, 1 << 30)
        with patch.object(cuda_service, "available_memory", lambda: short), \
                patch("wdv3_server.inference.create_tag_app") as factory:
            with self.assertRaises(MemoryError):
                cuda_service.build_app(raw, journal)
        factory.assert_not_called()

    def test_environment_binding_mismatch_and_tamper_refuse(self):
        journal, journal_id = self.init_journal()
        raw = self.raw_config()
        raw["journal_id"] = journal_id
        # Environment changed between init and serve (boot/volume/node).
        self.env_commitment = hashlib.sha256(b"env-b").hexdigest()
        with patch("wdv3_server.inference.create_tag_app") as factory:
            with self.assertRaises(ValueError):
                cuda_service.build_app(raw, journal)
        factory.assert_not_called()
        self.env_commitment = hashlib.sha256(b"env-a").hexdigest()
        # Tampered binding sidecar refuses even with the right environment.
        binding = journal.with_name(journal.name + ".cuda-environment")
        data = json.loads(binding.read_text())
        data["environment_sha256"] = "0" * 64
        binding.write_text(json.dumps(data))
        with patch("wdv3_server.inference.create_tag_app") as factory:
            with self.assertRaises(ValueError):
                cuda_service.build_app(raw, journal)
        factory.assert_not_called()

    def test_isolation_probe_checks_journal_and_archive_storage(self):
        calls = []

        def fake_same(parent, child):
            calls.append((parent, child))
            if str(child).endswith("archive"):
                raise ValueError("wrong storage")
            return ()

        validated = dict(ssh_user="u", host_pin="h ssh-ed25519 AAAA",
                         volume=self.root, directory=self.root / "archive")
        env = SimpleNamespace(commitment="a" * 64)
        with patch("wdv3_server.runtime.observe_environment",
                   return_value=env), \
                patch("wdv3_server.runtime.same_storage", side_effect=fake_same):
            with self.assertRaises(ValueError):
                cuda_service._check_isolation(validated, self.root / "tag" / "jobs.sqlite")
        self.assertEqual([str(c) for _, c in calls],
                         [str(self.root / "tag"), str(self.root / "archive")])

    def test_real_factories_lifespan_health_and_wrong_journal(self):
        if importlib.util.find_spec("fastapi") is None:
            self.skipTest("real factory lifespan test needs .venv-manager (FastAPI)")
        for role in ("tag", "search"):
            with self.subTest(role=role):
                journal, journal_id = self.init_journal(role)
                raw = self.raw_config(role=role)
                raw["journal_id"] = journal_id
                # Real factories accept the caller-owned resident through
                # inference_adapter's own role/device/closed validation.
                owner = ResidentModels(role=role, device="cuda")
                app = cuda_service.build_app(raw, journal, resident=owner)

                async def run_health():
                    async with app.router.lifespan_context(app):
                        return await asgi_get(app, raw["token"])

                status, body = asyncio.run(run_health())
                self.assertEqual(status, 200)
                self.assertEqual(body["journal_id"], journal_id)
                self.assertEqual(body["protocol"], "pod-compute-v1")
                self.assertTrue(body["ready"])
                snapshot = owner.snapshot()
                self.assertFalse(snapshot["closed"])
                self.assertFalse(snapshot["active"])
                # Wrong journal identity is refused at lifespan startup,
                # the single Journal.serve() opening owned by the lifespan.
                bindings = journal.with_name(journal.name + ".bindings")
                with closing(sqlite3.connect(bindings)) as db, db:
                    db.execute("UPDATE identity SET journal=?", ("f" * 32,))
                app2 = cuda_service.build_app(raw, journal)

                async def enter():
                    async with app2.router.lifespan_context(app2):
                        pass

                with self.assertRaises(RuntimeError):
                    asyncio.run(enter())
                owner.close()

    def test_serve_is_loopback_only(self):
        captured = {}
        fake_uvicorn = ModuleType("uvicorn")
        fake_uvicorn.run = lambda app, **kw: captured.update(kw)
        with patch.dict(sys.modules, {"uvicorn": fake_uvicorn}):
            cuda_service._serve(object())
        self.assertEqual(captured, dict(host="127.0.0.1", port=8189, workers=1,
                                        access_log=False, proxy_headers=False))

    def test_main_serve_and_refusal(self):
        journal, journal_id = self.init_journal()
        raw = self.raw_config()
        raw["journal_id"] = journal_id
        config_path = self.root / "pod.json"
        config_path.write_text(json.dumps(raw))
        served = []
        with patch.object(cuda_service, "_serve", served.append), \
                patch("wdv3_server.inference.create_tag_app",
                      return_value=SimpleNamespace(state=SimpleNamespace())):
            self.assertEqual(cuda_service.main(
                ["serve", str(config_path), str(journal)]), 0)
        self.assertEqual(len(served), 1)
        bad = self.raw_config()
        del bad["token"]
        config_path.write_text(json.dumps(bad))
        with patch.object(cuda_service, "_serve", served.append):
            self.assertEqual(cuda_service.main(
                ["serve", str(config_path), str(journal)]), 2)
        self.assertEqual(len(served), 1)  # refused before serving


if __name__ == "__main__":
    unittest.main()

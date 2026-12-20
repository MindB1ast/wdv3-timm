"""Ordinary V2 tag with synthetic tensors, model bindings and forwards only."""
import hashlib
import io
import sys
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from Scripts.low_ram_monitor import LowRamMonitor
from .archive_stream import PodRecords, V1, V2
from .contract import PROTOCOL, Plan, digest
from .inference import Inference, cpu_vit_workspace, create_tag_app, inference_adapter, version_pin
from .manifest import LIMITS, RESERVE, Memory, Original, schedule


class CpuTagTest(unittest.TestCase):
    def setUp(self):
        LowRamMonitor().preflight()
        from PIL import Image
        from Scripts import optimizer_executor

        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.archive = self.root / "archive"
        wd = self.root / "vit"
        wd.mkdir()
        weights = wd / "model.safetensors"
        weights.write_bytes(b"fixture")
        self.labels = wd / "selected_tags.csv"
        self.labels.write_bytes(b"name,category\nbow,0\nlow,0\nhero,4\nsafe,9\n")
        self.settings = dict(device="cpu", wd_models={"vit": wd}, yolo_models={})
        detectors = []
        for name in ("person", "face"):
            path = self.root / (name + ".pt")
            path.write_bytes(name.encode())
            self.settings["yolo_models"][path.name] = path
            detectors.append(dict(name=name, model_path=path.name, classes=[0],
                                  kind="yolo", confidence=.3))
        profile = dict(schema_version=1, name="ready", tagger=dict(model="vit"),
                       detectors=detectors, full=dict(gen_threshold=.6, char_threshold=.7))
        self.binding = dict(model_id="vit", local_path=str(wd), compute=dict(device="cpu"),
                            files={"weights": str(weights), "selected_tags.csv": str(self.labels)})
        self.enterContext(patch.object(optimizer_executor, "_preflight_wd", return_value=(
            self.binding, dict(general={"bow", "low"}, character={"hero"}, ratings={"safe"}))))
        with Image.new("RGB", (10, 10), "green") as image, io.BytesIO() as stream:
            image.save(stream, "PNG")
            self.data = stream.getvalue()
        self.entry = Original("1"*32, hashlib.sha256(self.data).hexdigest(),
                              len(self.data), "png", 10, 10)
        self.workspace = Memory(1024, 0)
        self.free = Memory(2 << 30, 0)
        self.plan = Plan(PROTOCOL, "a"*32, 1, "tag", "ordinary", None,
                         (self.entry.commitment,), schedule((self.entry,)), digest([profile]), LIMITS,
                         version_pin(self.settings, self.workspace, schema=V2),
                         hashlib.sha256(self.labels.read_bytes()).hexdigest())
        self.spec = Inference(self.plan, (self.entry,), (profile,))
        self.events = []
        self.upload = Mock(side_effect=lambda ref: io.BytesIO(self.data))
        self.options = dict(settings=self.settings, workspace=self.workspace, schema=V2,
                            directory=self.archive, available=lambda: self.free)

    def adapter(self, spec=None, **options):
        return inference_adapter(spec or self.spec, upload=self.upload, event=self.events.append,
                                 **(self.options | options))

    def test_device_contract(self):
        cuda = dict(self.settings, device="cuda")
        for schema in (V1, V2):
            self.assertNotEqual(version_pin(cuda, Memory(1024, 1), schema=schema),
                                self.plan.versions_sha256)
        for device, workspace, schema in (
            ("auto", self.workspace, V2), ("cpu", self.workspace, V1),
            ("cpu", Memory(1, 1), V2), ("cpu", Memory(0, 0), V2),
            ("cuda", self.workspace, V2), ("cuda", Memory(0, 1), V1),
        ):
            with self.subTest(device=device, workspace=workspace, schema=schema), self.assertRaises(ValueError):
                version_pin(dict(self.settings, device=device), workspace, schema=schema)
        with self.assertRaises(ValueError):
            version_pin(dict(wd_models={}, yolo_models={}), self.workspace, schema=V2)
        search = replace(self.plan, role="search", partition="search", split_sha256="b"*64)
        with self.assertRaises(ValueError):
            self.adapter(replace(self.spec, plan=search))
        with self.assertRaises(ValueError):
            self.adapter(schema=V1)
        execute, _ = self.adapter(settings=cuda, workspace=Memory(1024, 1),
                                  available=lambda: Memory(2 << 30, 2 << 30))
        with self.assertRaises(ValueError):
            execute(self.plan, self.fail, lambda: False)
        self.upload.assert_not_called()

    def test_cuda_workspace_rejects_zero_free_vram(self):
        cuda = dict(self.settings, device="cuda")
        workspace = Memory(1024, 1)
        plan = replace(self.plan, versions_sha256=version_pin(cuda, workspace, schema=V2))
        execute, _ = self.adapter(replace(self.spec, plan=plan), settings=cuda, workspace=workspace)
        with self.assertRaises(MemoryError):
            execute(plan, self.fail, lambda: False)
        self.upload.assert_not_called()
        self.assertFalse(list(self.archive.iterdir()))

    def test_cpu_buffers_reserve_and_overlap(self):
        from .inference_core import admission

        sizes = [(8, 7)] * 2
        cost = admission(self.entry, sizes, 4, self.workspace, device="cpu")
        gpu = admission(self.entry, sizes, 4, Memory(1024, 1), device="cuda")
        self.assertEqual(cost, Memory(gpu.ram + 2 * 8 * 7 * 12, 0))
        self.assertEqual(gpu.vram, 1 + 2 * 8 * 7 * 12)
        self.assertEqual(RESERVE, 768 << 20)
        Memory(RESERVE + cost.ram, 0).admit(cost)
        with self.assertRaises(MemoryError):
            Memory(RESERVE + cost.ram - 1, 0).admit(cost)
        with self.assertRaises(ValueError):
            admission(self.entry, [(10000, 4000)] * 2 + [(1, 1)], 4, self.workspace, device="cpu")

    def test_probe_never_falls_back(self):
        from .inference_core import _probe_device

        torch = Mock()
        torch.empty.return_value.device.type = "cpu"
        with patch.dict(sys.modules, torch=torch):
            _probe_device("cpu")
            torch.cuda.is_available.assert_not_called()
            torch.empty.assert_called_once_with(1, device="cpu")
            torch.empty.reset_mock()
            torch.cuda.is_available.return_value = False
            with self.assertRaises(RuntimeError):
                _probe_device("cuda")
            torch.empty.assert_not_called()
            torch.cuda.is_available.return_value = True
            with self.assertRaises(RuntimeError):
                _probe_device("cuda")
            torch.empty.assert_called_once_with(1, device="cuda")

    def synthetic(self):
        class Device:
            def __init__(self, name):
                self.type = name

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

        self.calls = []
        self.actual = {"wd": "cpu", "yolo": "cpu"}
        self.torch = SimpleNamespace(empty=lambda size, device: SimpleNamespace(
            device=Device(device)), device=Device)

        def network(kind):
            net = Mock()
            net.eval.return_value = net

            def register(callback):
                net.check = callback
                return Mock()

            def forward(device):
                self.calls.append((kind, device))
                net.check(net, (SimpleNamespace(device=SimpleNamespace(type=self.actual[kind])),))

            net.register_forward_pre_hook = register
            net.forward = forward
            return net

        def tagger(model, transform, labels, device):
            def scores(images):
                model.forward(device.type)
                return [dict(general=dict(bow=.8, low=.01), character=dict(hero=.75),
                             ratings=dict(safe=.94)) for _ in images]
            return SimpleNamespace(model=model, device=device, score_batch=scores)

        def detector(path, root, *, allow_download):
            net = network("yolo")

            def predict(image, *, device, **kwargs):
                net.forward(device)
                box = SimpleNamespace(cls=[0], conf=[.9], xyxy=[SimpleNamespace(
                    tolist=lambda: [int(Path(path).stem == "face"), 1, 8, 8])])
                return [SimpleNamespace(boxes=[box])]
            return Mock(model=net, side_effect=predict)

        self.net = network("wd")
        self.loader = Mock(return_value=(self.net, None, None, None))
        self.staged = Mock(return_value=(self.net, None, None, None))
        self.enterContext(patch.dict(sys.modules, {
            "torch": self.torch,
            "_wdv3_backend.Scripts.tagger_resources": SimpleNamespace(
                load_tagger=self.loader, load_tagger_low_ram=self.staged),
            "_wdv3_backend.Scripts.region_tagging": SimpleNamespace(RegionTagger=tagger),
            "_wdv3_backend.Scripts.model": SimpleNamespace(load_yolo_model=detector),
        }))

    def test_native_dispatch_caption_and_manager_archive(self):
        from manager.pod_archive_check import dictionary, validate

        self.synthetic()
        execute, accept = self.adapter()
        receipt = accept(self.plan, execute(self.plan, self.events.append, lambda: False))
        self.assertEqual(self.calls, [("yolo", "cpu")] * 2 + [("wd", "cpu")] * 3)
        self.staged.assert_not_called()
        path = self.archive / (self.plan.sha256 + ".jsonl")
        labels = dictionary(self.labels, self.plan.vocabulary_sha256)

        def admit(size):
            self.free.admit(Memory(size, 0))

        with path.open("rb") as stream:
            self.assertEqual([r["end"] for r in validate(stream, self.spec, labels, admit,
                                                         schema=V2, scratch=self.root)], [1])
        _, row, _ = PodRecords(path, self.spec, receipt["sha256"], receipt["size"], admit).records()
        self.assertEqual(self.events, [dict(event="caption", ref=self.entry.ref, caption=row["caption"]), 1])
        self.assertEqual(row["raw"]["frames"][0]["full_image"]["general"]["low"], .01)

    def full(self, workspace, count=1):
        profiles = (dict(self.spec.profiles[0], detectors=[]),)
        entries = tuple(replace(self.entry, ref=f"{i+1:032x}") for i in range(count))
        plan = replace(self.plan, profiles_sha256=digest(profiles),
                       inputs=tuple(e.commitment for e in entries), ends=schedule(entries),
                       versions_sha256=version_pin(self.settings, workspace, schema=V2))
        return Inference(plan, entries, profiles)

    def test_full_only_single_forward(self):
        from manager.pod_archive_check import dictionary, validate

        self.synthetic()
        spec = self.full(self.workspace)
        execute, accept = self.adapter(spec)
        accept(spec.plan, execute(spec.plan, self.events.append, lambda: False))
        self.staged.assert_called_once()
        self.assertIs(self.staged.call_args.kwargs["allow_download"], False)
        self.loader.assert_not_called()
        self.assertEqual(self.calls, [("wd", "cpu")])
        self.assertEqual(self.events[0]["event"], "caption")
        labels = dictionary(self.labels, spec.plan.vocabulary_sha256)
        with (self.archive / (spec.plan.sha256 + ".jsonl")).open("rb") as stream:
            # Manager compares result options with policy_options(profile) exactly.
            self.assertEqual([r["end"] for r in validate(stream, spec, labels, lambda _: None,
                                                         schema=V2, scratch=self.root)], [1])

    def test_staged_failure_and_missing_forward_never_fall_back(self):
        self.synthetic()
        spec = self.full(self.workspace)
        self.staged.side_effect = RuntimeError("unsupported backend")
        with self.assertRaisesRegex(RuntimeError, "unsupported backend"):
            self.adapter(spec)[0](spec.plan, self.fail, lambda: False)
        self.staged.side_effect = None
        self.net.forward = Mock()  # fabricated scores without a real forward pre-hook
        with self.assertRaises(ValueError):
            self.adapter(spec)[0](spec.plan, self.fail, lambda: False)
        self.loader.assert_not_called()
        self.assertFalse(self.events)
        self.assertFalse(list(self.archive.iterdir()))

    def staged_budget(self, platform, *, short=0):
        from . import inference_core

        self.synthetic()
        self.enterContext(patch.object(inference_core, "sys", SimpleNamespace(platform=platform)))
        self.torch.float32 = "fp32"
        self.torch.nn = SimpleNamespace(Parameter=SimpleNamespace)
        size = 8 << 20
        self.param = SimpleNamespace(device=self.torch.device("cpu"), dtype="fp32", is_meta=False,
                                     is_contiguous=lambda: True, element_size=lambda: 4,
                                     numel=lambda: size // 4, data_ptr=lambda: 4096)
        self.net.parameters.return_value = [self.param]
        workspace = cpu_vit_workspace(dict(data_bytes=size, dtypes={"F32": 1}))
        self.assertEqual(workspace, Memory(size + (128 << 20), 0))
        spec = self.full(workspace, count=2)
        cost = inference_core.admission(self.entry, [], 4, workspace, device="cpu")

        def available():
            used = size + short if self.staged.called else 0
            return Memory(RESERVE + cost.ram - used, 0)

        return spec.plan, self.adapter(spec, workspace=workspace, available=available)

    def test_pread_charged_once_across_frames(self):
        plan, (execute, accept) = self.staged_budget("win32")
        accept(plan, execute(plan, self.events.append, lambda: False))
        self.staged.assert_called_once()
        self.loader.assert_not_called()
        self.assertEqual(self.calls, [("wd", "cpu")] * 2)

    def test_pread_cannot_spend_scratch_or_reserve(self):
        plan, (execute, _) = self.staged_budget("win32", short=1)
        with self.assertRaises(MemoryError):
            execute(plan, self.fail, lambda: False)
        self.staged.assert_called_once()
        self.assertFalse(self.calls)

    def test_mmap_keeps_full_cost(self):
        plan, (execute, _) = self.staged_budget("linux")
        with self.assertRaises(MemoryError):
            execute(plan, self.fail, lambda: False)
        self.staged.assert_called_once()
        self.assertFalse(self.calls)

    def test_pread_still_checks_forward_device(self):
        plan, (execute, _) = self.staged_budget("win32")
        self.actual["wd"] = "cuda"
        with self.assertRaises(ValueError):
            execute(plan, self.fail, lambda: False)
        self.assertEqual(self.calls, [("wd", "cpu")])
        self.assertFalse(self.events)
        self.assertFalse(list(self.archive.iterdir()))

    def test_credit_requires_live_unchanged_storage(self):
        plan, (execute, _) = self.staged_budget("win32")

        def replace_storage(done):
            self.param.data_ptr = lambda: 8192

        with self.assertRaises(MemoryError):
            execute(plan, replace_storage, lambda: False)
        self.assertEqual(self.calls, [("wd", "cpu")])
        self.assertFalse(list(self.archive.iterdir()))

    def test_no_credit_for_ambiguous_or_non_fp32_parameters(self):
        from .inference_core import _cpu_parameter_ranges

        self.staged_budget("win32")
        for change in (dict(dtype="bf16"), dict(is_meta=True), dict(device=self.torch.device("cuda")),
                       dict(is_contiguous=lambda: False), dict(data_ptr=lambda: 0)):
            with self.subTest(change=change), patch.multiple(self.param, **change):
                self.assertFalse(_cpu_parameter_ranges(self.net))
        self.net.parameters.return_value = [self.param, self.param]
        self.assertFalse(_cpu_parameter_ranges(self.net))

    def test_cuda_full_keeps_original_loader(self):
        self.synthetic()
        self.torch.cuda = SimpleNamespace(is_available=lambda: True)
        self.binding["compute"]["device"] = self.actual["wd"] = "cuda"
        settings = dict(self.settings, device="cuda")
        workspace = Memory(1024, 1024)
        spec = self.full(self.workspace)
        plan = replace(spec.plan, versions_sha256=version_pin(settings, workspace, schema=V2))
        execute, accept = self.adapter(replace(spec, plan=plan), settings=settings,
                                       workspace=workspace, available=lambda: Memory(2 << 30, 2 << 30))
        accept(plan, execute(plan, self.events.append, lambda: False))
        self.loader.assert_called_once()
        self.staged.assert_not_called()
        self.assertEqual(self.calls, [("wd", "cuda")])

    def test_cuda_plan_rejects_cpu_forward(self):
        self.synthetic()
        self.torch.cuda = SimpleNamespace(is_available=lambda: True)
        self.binding["compute"]["device"] = "cuda"
        settings = dict(self.settings, device="cuda")
        workspace = Memory(1024, 1024)
        pin = version_pin(settings, workspace, schema=V2)
        plan = replace(self.plan, versions_sha256=pin)
        execute, _ = self.adapter(replace(self.spec, plan=plan), settings=settings,
                                  workspace=workspace, available=lambda: Memory(2 << 30, 2 << 30))
        with self.assertRaises(ValueError):
            execute(plan, self.fail, lambda: False)
        self.assertEqual(self.calls, [("yolo", "cuda")])
        self.assertFalse(self.events)
        self.assertFalse(list(self.archive.iterdir()))

    def test_wrong_device_or_binding_never_publishes(self):
        self.synthetic()
        for kind in ("wd", "yolo"):
            self.actual[kind] = "cuda"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.adapter()[0](self.plan, self.fail, lambda: False)
            self.actual[kind] = "cpu"
        self.calls.clear()
        self.binding["compute"]["device"] = "cuda"
        with self.assertRaises(ValueError):
            self.adapter()[0](self.plan, self.fail, lambda: False)
        self.assertFalse(self.calls)
        self.assertFalse(self.events)
        self.assertFalse(list(self.archive.iterdir()))

    def test_pressure_between_detectors_stops_before_wd(self):
        self.synthetic()

        def available():
            return Memory(RESERVE - 1, 0) if self.calls else self.free

        with self.assertRaises(MemoryError):
            self.adapter(available=available)[0](self.plan, self.fail, lambda: False)
        self.assertEqual(self.calls, [("yolo", "cpu")])
        self.assertFalse(self.events)
        self.assertFalse(list(self.archive.iterdir()))

    @unittest.skipUnless(find_spec("fastapi"), "FastAPI required")
    def test_tag_factory_without_model_import(self):
        grants = dict(protocol=PROTOCOL, session_id=self.plan.session_id, generation=1,
                      role="tag", plans=[self.plan.sha256])
        with patch.dict(sys.modules, torch=None):
            app = create_tag_app(spec=self.spec, path=self.root / "jobs.db", token="t"*32,
                                 journal_id="1"*32, grants=grants, **self.options)
        self.assertIn("/v1/jobs/{job}/first-caption", {route.path for route in app.routes})

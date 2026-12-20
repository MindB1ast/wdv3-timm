"""Final-slot operator handoff through real CUDA service and ASGI factories."""
import asyncio
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from . import cuda_service as service, lifecycle_cuda as cuda, report_preview as wire
from .contract import Plan, digest
from .cuda_preview import PreviewBinding
from .lifecycle import Resident
from .manifest import Memory, Original
from .test_cuda_service import CSV, WD_CONFIG
from .test_lifecycle_cuda import template


@unittest.skipUnless(find_spec("fastapi"), "requires FastAPI")
class CudaPreview(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        wd = root / "vit"
        wd.mkdir()
        (wd / "model.safetensors").write_bytes(b"fixture")
        (wd / "selected_tags.csv").write_bytes(CSV)
        (wd / "config.json").write_text(json.dumps(WD_CONFIG))
        config = self.config = template("search")
        limits = config["limits"]
        self.env = SimpleNamespace(node=limits["node"], commitment=limits["environment"])
        self.enterContext(patch.object(cuda, "MODELS_ROOT", root))
        self.enterContext(patch.object(service, "_version_pin", return_value=digest("versions")))
        self.enterContext(patch.object(service, "_check_isolation", return_value=self.env))
        self.enterContext(patch.object(service, "available_memory", return_value=Memory(4 << 30, 2 << 30)))

        # Map the pod's two mounts to the temporary tree at the service boundary.
        def local(slot):
            return dict(slot, directory=str(root / slot["grants"]["plans"][0] / "export"),
                        volume=str(root), settings=dict(slot["settings"], wd_models={"vit": str(wd)}))

        build = service.build_app

        def mounted(slot, journal, **options):
            self.assertEqual(journal.as_posix(), f"/state/{slot['grants']['plans'][0]}/jobs.sqlite")
            return build(local(slot), root / journal.parent.name / journal.name, **options)

        self.enterContext(patch.object(service, "build_app", mounted))
        for i, slot in enumerate(config["slots"]):
            slot["settings"]["wd_models"] = {"vit": "/models/vit"}
            slot["profiles"][0]["tagger"]["model"] = "vit"
            slot["profiles"][0]["full"]["gen_threshold"] = .5 if i else .6
            entry = slot["entries"][0]
            entry.update(width=10, height=8)
            inputs = tuple(Original(**e).commitment for e in slot["entries"])
            limits["search_inputs_sha256"] = digest(inputs)
            plan = replace(Plan(**slot["plan"]), inputs=inputs, profiles_sha256=digest(slot["profiles"]),
                           vocabulary_sha256=sha256(CSV).hexdigest())
            slot.update(plan=asdict(plan), directory=f"/state/{plan.sha256}/export")
            slot["grants"]["plans"] = [plan.sha256]
            raw = local(slot)
            del raw["token"], raw["journal_id"]
            slot["journal_id"] = service.init_journal(raw, root / plan.sha256 / "jobs.sqlite")

        frame = wire.Frame(entry["ref"], digest("frame"), entry["image_sha256"], digest("pixels"), 10, 8)
        selection = wire.BeforeReplay(plan.sha256, plan.split_sha256, digest("id"), digest("split"),
                                      digest("search"), (frame,))
        self.approval = PreviewBinding(
            selection=selection, plan_sha256=plan.sha256, journal_id=slot["journal_id"],
            node=limits["node"], environment=limits["environment"],
            token_sha256=sha256(slot["token"].encode("ascii")).hexdigest(),
            preview_token=digest("preview"), key=b"p" * 32)

    def backend(self, approval):
        backend = cuda.CudaInference(self.config, preview=approval)
        self.addCleanup(backend.close)
        backend.warm()
        return backend

    def test_only_final_search_and_permanent_close(self):
        from . import report_preview_route as route

        early = self.approval.selection
        replay = wire.Selection(early.plan_sha256, early.sealed_manifest_sha256, early.run_id_sha256,
                                early.split_sha256, early.search_sha256, digest("manifest"),
                                digest("run"), early.frames)
        with patch.object(route, "create_search_app", wraps=route.create_search_app) as factory:
            for selection in (None, early, replay):
                approval = replace(self.approval, selection=selection) if selection else None
                backend = self.backend(approval)
                for i, plan in enumerate(backend.plans):
                    factory.reset_mock()
                    app = backend.app(i, plan)
                    enabled = bool(selection and i == 1)
                    self.assertEqual(any(r.path.endswith("/report-preview") for r in app.routes), enabled)
                    self.assertEqual(factory.call_count, int(enabled))
                    if enabled:
                        options = factory.call_args.kwargs
                        self.assertIs(options["resident"], backend.owner)
                        self.assertEqual(options["selection"], selection)
                        self.assertEqual(options["key"], approval.key)
                        self.assertEqual(options["preview_token"], approval.preview_token)
                        self.assertFalse(options["revoked"].is_set())
                        with self.assertRaises(ValueError):
                            backend.app(i, plan)
                backend.close()
                if approval:
                    self.assertTrue(options["revoked"].is_set())
                    with self.assertRaises(ValueError):
                        cuda.CudaInference(self.config, preview=approval)

    def test_failed_factory_consumes_approval(self):
        from . import report_preview_route as route

        backend = self.backend(self.approval)
        with patch.object(route, "create_search_app", side_effect=RuntimeError("factory")) as factory:
            with self.assertRaisesRegex(RuntimeError, "factory"):
                backend.app(1, backend.plans[1])
            with self.assertRaises(ValueError):
                backend.app(1, backend.plans[1])
            factory.assert_called_once()

    def test_revoke_even_when_cleanup_is_unsafe(self):
        from . import report_preview_route as route

        for case in ("uncertain", "series", "slot"):
            with self.subTest(case=case):
                backend = self.backend(replace(self.approval))
                resident = Resident(backend, self.config["binding"], self.config["deadline"])
                with patch.object(route, "create_search_app", wraps=route.create_search_app) as factory:
                    resident.active = backend.app(1, backend.plans[1])
                revoked = factory.call_args.kwargs["revoked"]
                self.assertFalse(revoked.is_set())
                resident.uncertain = case == "uncertain"
                context = resident.context = AsyncMock()
                context.__aexit__.side_effect = RuntimeError("join failed")
                with patch.object(backend, "close") as cleanup:
                    if case == "uncertain":
                        asyncio.run(resident.close())
                        context.__aexit__.assert_not_awaited()
                    else:
                        with self.assertRaisesRegex(RuntimeError, "join failed"):
                            asyncio.run(resident.close_slot() if case == "slot" else resident.close())
                        context.__aexit__.assert_awaited_once()
                    cleanup.assert_not_called()
                self.assertTrue(revoked.is_set())
                self.assertTrue(resident.uncertain)
                self.assertFalse(resident.closed)

    def test_refuse_source_hashes_as_either_preview_secret(self):
        with self.assertRaises(ValueError):
            replace(self.approval, preview_token=self.approval.token_sha256)
        with self.assertRaises(ValueError):
            replace(self.approval, key=bytes.fromhex(self.approval.token_sha256))

        control = self.config["control_key"]
        sources = {"control_ascii": control.encode("ascii"), "control_bytes": bytes.fromhex(control),
                   "other_bearer": self.config["slots"][0]["token"].encode("ascii")}
        for source, raw in sources.items():
            pin = sha256(raw).digest()
            for field, value in (("preview_token", pin.hex()), ("key", pin)):
                with self.subTest(source=source, field=field):
                    approval = replace(self.approval, **{field: value})
                    with self.assertRaises(ValueError):
                        cuda.CudaInference(self.config, preview=approval)

    def test_refuse_untrusted_or_cross_slot_binding(self):
        first = self.config["slots"][0]
        other = first["grants"]["plans"][0]
        for change in (dict(node=digest(1)), dict(environment=digest(2)),
                       dict(journal_id=first["journal_id"]), dict(token_sha256=digest(3)),
                       dict(plan_sha256=other, selection=replace(self.approval.selection, plan_sha256=other)),
                       dict(preview_token=first["token"]), dict(key=bytes.fromhex(self.config["control_key"])),
                       dict(key=bytes.fromhex(self.approval.preview_token)), dict(selection={})):
            with self.subTest(fields=list(change)), self.assertRaises(ValueError):
                cuda.CudaInference(self.config, preview=replace(self.approval, **change))
        with self.assertRaises(ValueError):
            cuda.CudaInference(template(), preview=self.approval)
        with self.assertRaises(ValueError):
            cuda.CudaInference(self.config, preview=first["plan"])
        with self.assertRaises(ValueError):
            cuda.CudaInference(dict(self.config, preview=self.approval))
        with self.assertRaises(ValueError):
            service.validate_config(dict(first, preview=self.approval), action="serve")

    def test_recheck_live_node_and_bearer_and_selected_frame(self):
        backend = self.backend(self.approval)
        plan = backend.plans[-1]
        with patch.object(self.env, "node", digest("other")), self.assertRaises(ValueError):
            backend.app(1, plan)
        with patch.dict(backend.slots[-1], token=digest("other")), self.assertRaises(ValueError):
            backend.app(1, plan)
        early = self.approval.selection
        wrong = replace(early.frames[0], image_sha256=digest("other"))
        backend = self.backend(replace(self.approval, selection=replace(early, frames=(wrong,))))
        with self.assertRaises(ValueError):
            backend.app(1, plan)

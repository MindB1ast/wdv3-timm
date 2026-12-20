import asyncio
import copy
from hashlib import sha256
from importlib import import_module
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from audit.test_comfy_nodes import PACKAGE
from audit.publish_workflows import publish
from Scripts.artifact_store import ArtifactStore, StoreError
from Scripts.inference_plan import file_digest
from Scripts.optimizer_executor import CandidateExecutor
from Scripts.optimizer_export import compare_export, export_candidate, read_export


_WIDGETS = {
    "WDV3CalculationStore": ("dataset_root", "store_path", "mode", "refresh"),
    "WDV3DatasetFiles": ("recursive", "start", "limit"),
    "WDV3LoadConfig": ("preset",),
    "WDV3PlanCalculations": ("image_mapping_json",),
    "WDV3ComputeMissingEvidence": (),
    "WDV3ApplyFilters": (),
    "WDV3ExportReport": ("output_directory", "prefix", "save_json", "save_html", "save_txt"),
}
_ui = import_module(PACKAGE.__name__ + ".comfy_ui_nodes")
_runtime = import_module(PACKAGE.__name__ + ".comfy_persistent_runtime")


def _run_editor_graph(graph, presets):
    import execution
    import nodes

    prompt = {}
    links = {link[0]: link for link in graph["links"]}
    for node in graph["nodes"]:
        args = dict(zip(_WIDGETS[node["type"]], node["widgets_values"], strict=True))
        for index, port in enumerate(node["inputs"]):
            if port["link"] is not None:
                _, source, slot, target, target_slot, type_ = links[port["link"]]
                assert (target, target_slot, type_) == (node["id"], index, port["type"])
                args[port["name"]] = [str(source), slot]
        prompt[str(node["id"])] = dict(class_type=node["type"], inputs=args)
    server = SimpleNamespace(client_id=None, send_sync=lambda *args: None)
    with (patch.object(_ui, "preset_files", return_value=presets),
          patch.dict(nodes.NODE_CLASS_MAPPINGS, PACKAGE.NODE_CLASS_MAPPINGS)):
        executor = execution.PromptExecutor(server, cache_args={"ram": 0, "ram_inactive": 0})
        checked = asyncio.run(execution.validate_prompt("optimizer-parity", prompt, None))
        if not checked[0]:
            raise ValueError(checked)
        executor.execute(prompt, "optimizer-parity", extra_data={}, execute_outputs=checked[2])
        if not executor.success:
            raise ValueError(executor.status_messages)
        return Path(executor.history_result["outputs"]["11"]["text"][0])


class OptimizerExportTests(unittest.TestCase):
    def setUp(self):
        from comfy.cli_args import args

        # The interrupt check imports comfy.model_management before the YOLO hook.
        self.enterContext(patch.object(args, "cpu", True))
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        dataset = root / "controlled"
        dataset.mkdir()
        image_path = dataset / "fixture.png"
        with Image.new("RGB", (10, 10), "white") as image:
            image.paste("black", (0, 0, 4, 4))
            image.save(image_path)
        self.frames = [{"id": image_path.name, "image_sha256": file_digest(image_path)}]
        self.store = ArtifactStore(dataset, root / "cache")
        self.wd = root / "wd"
        self.wd.mkdir()
        (self.wd / "model.safetensors").write_bytes(b"fixture weights")
        (self.wd / "config.json").write_text(json.dumps({
            "num_classes": 4,
            "pretrained_cfg": {"input_size": [3, 32, 32], "mean": [0.5] * 3,
                               "std": [0.5] * 3, "interpolation": "bilinear"},
        }))
        (self.wd / "selected_tags.csv").write_text("name,category\nbow,0\nribbon,0\nblur,0\nsafe,9\n")
        self.yolo = root / "body.pt"
        self.yolo.write_bytes(b"detector weights")
        self.sam = root / "sam"
        self.sam.mkdir()
        for name in ("model.safetensors", "config.json", "processor_config.json",
                     "tokenizer_config.json", "tokenizer.json"):
            (self.sam / name).write_bytes(b"SAM fixture")
        self.profile = {
            "schema_version": 1, "name": "parity", "tagger": {"model": "vit"},
            "full": {"gen_threshold": 0.6, "char_threshold": 0.7,
                     "remove_tags_regex": ["^blur$"], "add_tags": ["portrait"]},
            "detectors": [
                dict(name="body", kind="yolo", model_path=str(self.yolo), confidence=0.3,
                     classes=[0], rules={"only_from_source": ["ribbon"]}),
                dict(name="hair", kind="sam", prompt="bow", confidence=0.5,
                     mask_threshold=0.5, min_mask_area_px=1, max_regions=5,
                     view=dict(mode="mask", padding_unit="fraction", padding_value=0.25),
                     rules=dict(region_gen_threshold=0.3, allowed_tags=["bow"])),
            ],
        }
        with Image.new("L", (10, 10), 0) as mask:
            mask.paste(255, (2, 2, 6, 6))
            mask.putpixel((4, 4), 0)
            buffer = BytesIO()
            mask.save(buffer, format="PNG")
        mask_ref = self.store.put_blob(buffer.getvalue())

        def wd(images):
            return [dict(general=dict(bow=0.5, ribbon=0.8, blur=0.7), character={},
                         ratings={"safe": 0.9}) for image in images]

        self.bindings = dict(wd_models={"vit": self.wd}, sam_models={"hair": self.sam})
        executor = CandidateExecutor(
            self.store, **self.bindings, yolo_models={str(self.yolo): self.yolo},
            hooks=dict(wd=wd, yolo=lambda *_: {"regions": [{"bbox": [0, 0, 4, 4], "class_id": 0}]},
                       sam=lambda *_: {"regions": [{"bbox": [2, 2, 6, 6], "mask_blob": mask_ref}]}))
        self.python = executor.run(self.profile, self.frames)
        self.assertTrue(self.python["complete"], self.python["issues"])
        self.directory = root / "package"
        self.manifest = export_candidate(
            self.directory, profile=self.profile, executor=executor, dataset_root=dataset,
            store_path=self.store.root, output_directory=root / "reports",
            previous={"version_id": 1, "digest": "a" * 64})
        self.graph = json.loads((self.directory / "workflow.json").read_bytes())
        self.preset_file = self.directory / self.manifest["preset"]
        self.preset = "Saved: " + self.preset_file.stem
        self.root = root

    def replay(self, preset_file=None, graph=None):
        with (patch.object(_runtime.PersistentCalculator, "_wd_scores",
                           side_effect=AssertionError("ComfyUI replay may not run WD")),
              patch.object(_runtime.PersistentCalculator, "_geometry",
                           side_effect=AssertionError("ComfyUI replay may not run detectors"))):
            return _run_editor_graph(graph or self.graph, {self.preset: preset_file or self.preset_file})

    def test_roundtrip_portable_profile_and_comfy_result(self):
        self.assertEqual(read_export(self.directory), self.manifest)
        portable = json.loads((self.directory / "profile.json").read_bytes())
        example = Path(__file__).resolve().parents[1] / "examples/optimizer-parity-profile.json"
        self.assertEqual(portable, json.loads(example.read_bytes()))
        self.assertNotIn(str(self.root), json.dumps(portable))
        worker = CandidateExecutor(self.store, **self.bindings, yolo_models={"yolo:body": self.yolo})
        migrated = worker.run(portable, self.frames, mode="reuse_only")
        self.assertTrue(migrated["complete"], migrated["issues"])
        report = self.replay()
        for python in (self.python, migrated):
            pin = file_digest(self.directory / "manifest.json")
            comparison = compare_export(self.directory, python, report, manifest_sha256=pin)
            self.assertTrue(comparison["matched"], comparison)
            self.assertEqual(comparison["report_sha256"], file_digest(report))
        self.assertEqual(report.name, "report.json")
        self.assertFalse(any(report.parent.rglob("*.txt")))
        detail = json.loads(report.read_bytes())["frames"][0]
        self.assertEqual(detail["merged_tags"]["provenance"]["bow"]["source"], "hair:0")
        self.assertEqual(detail["merged_tags"]["provenance"]["ribbon"]["source"], "body:0")
        self.assertTrue(any(d["tag"] == "blur" and d["reason"] == "global_remove"
                            for d in detail["decisions"]))
        self.assertTrue((report.parent / detail["detectors"]["hair"][0]["mask_asset"]).is_file())

    def test_negative_changed_rule_result_geometry_mask_and_profile(self):
        changed = json.loads(self.preset_file.read_bytes())
        changed["options"]["remove_tags_regex"] = ["^ribbon$"]
        path = self.root / "different-preset.json"
        path.write_text(json.dumps(changed))
        report = self.replay(path)
        result = compare_export(self.directory, self.python, report)
        self.assertFalse(result["matched"])
        self.assertEqual({issue["field"] for issue in result["issues"]}, {"tags", "rules"})

        report = self.replay()
        original = report.read_bytes()
        payload = json.loads(original)
        row = payload["frames"][0]["detectors"]["hair"][0]
        row["bbox"][0] += 1
        report.write_text(json.dumps(payload))
        self.assertEqual(compare_export(self.directory, self.python, report)["issues"][0]["field"], "regions")
        report.write_bytes(original)
        (report.parent / row["mask_asset"]).unlink()
        self.assertFalse(compare_export(self.directory, self.python, report)["matched"])

        changed_python = copy.deepcopy(self.python)
        changed_python["plan"]["profile_digest"] = sha256(b"wrong candidate").hexdigest()
        self.assertFalse(compare_export(self.directory, changed_python, report)["matched"])
        self.assertFalse(compare_export(self.directory, dict(self.python, complete=False), report)["matched"])
        self.assertFalse(compare_export(self.directory, self.python, report,
                                        manifest_sha256="b" * 64)["matched"])
        (self.directory / "workflow.json").write_text("{}")
        with self.assertRaisesRegex(StoreError, "changed"):
            read_export(self.directory)

    def test_change_geometry_invalidates_evidence_on_real_comfy_path(self):
        changed = json.loads(self.preset_file.read_bytes())
        changed["inference"]["sources"][1]["prompt"] = "ribbon"
        path = self.root / "different-geometry.json"
        path.write_text(json.dumps(changed))
        with self.assertLogs(level="ERROR"), self.assertRaisesRegex(ValueError, "sam_geometry"):
            self.replay(path)

    def test_publisher_preserves_existing_edited_graph(self):
        workflows = self.root / "workflows"
        folder = workflows / "WDV3 Tests"
        folder.mkdir(parents=True)
        existing = folder / "WDV3 Optimizer Parity.json"
        edited = dict(self.graph, extra={"user_edit": True})
        existing.write_text(json.dumps(edited))
        uploaded, = publish(workflows, [(self.directory / "workflow.json", existing.stem)])
        self.assertNotEqual(uploaded, existing)
        self.assertEqual(json.loads(existing.read_bytes()), edited)
        self.assertEqual(json.loads(uploaded.read_bytes()), self.graph)

"""In-memory checks only: no workflow files, stores, inference or downloads."""
from copy import deepcopy
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from manager.optimizer_contract import validate_profile
from manager.optimizer_planner import policy_options
from Scripts.artifact_store import StoreError, sha256
from Scripts.optimizer_export import compare_export, export_candidate, portable_profile, verify_cohort_inputs
from Scripts.optimizer_graph import build_graph
from Scripts.optimizer_parity import frame_signature, search_digest


def profile():
    return dict(
        schema_version=1, name="example", metadata={"private": "do-not-export"},
        tagger=dict(model="animetimm/caformer_b36.dbv4-full", weights_sha256="a" * 64,
                    labels_sha256="b" * 64, preprocess={"size": 384}),
        full=dict(gen_threshold=.42, char_threshold=.81, remove_tags=["text", "watermark"],
                  add_tags=["highres"], remove_tags_regex=[r"x{1,3}", r"\d+_lines"]),
        detectors=[
            dict(name="person", kind="yolo", model_path="person_yolov8s-seg.pt", classes=[0, 3],
                 confidence=.33, model_sha256="c" * 64,
                 rules=dict(region_gen_threshold=0, remove_tags_from_full=["coat"],
                            remove_tags_from_region=["solo"], exclude_from_region=["hat"],
                            add_tags_to_region={"shirt": .731}, full_image_only_tags=["sky"],
                            remove_tags_from_region_regex=[".*_background"])),
            dict(name="face", kind="yolo", model_path="face_yolov9c.pt", classes=[0],
                 confidence=.51, wd_view=dict(padding_unit="percent", padding_value=12.5,
                                             background_rgb=[2, 15, 255]),
                 rules=dict(region_char_threshold=.67, only_from_source=["blue eyes"],
                            allowed_tags=["smile"], allowed_tags_regex=[".*_eyes", r"dot{1,2}"])),
        ])


class GraphTests(unittest.TestCase):
    def test_self_contained_connected_workflow(self):
        source = profile()
        original = deepcopy(source)
        raw = json.dumps(build_graph(source, dataset_root="search", output_directory="out"))
        self.assertEqual(source, original)
        self.assertNotIn("do-not-export", raw)
        self.assertNotIn("WDV3LoadConfig", raw)
        graph = json.loads(raw)
        nodes = {n["id"]: n for n in graph["nodes"]}
        self.assertEqual(len(nodes), len(graph["nodes"]))
        for number, src, out, dst, slot, kind in graph["links"]:
            port = nodes[src]["outputs"][out]
            target = nodes[dst]["inputs"][slot]
            self.assertIn(number, port["links"])
            self.assertEqual((number, kind, kind), (target["link"], target["type"], port["type"]))
            self.assertLess(nodes[src]["order"], nodes[dst]["order"])
        reachable = set()
        for node in reversed(graph["nodes"]):
            if node["type"] == "WDV3ExportReport" or node["id"] in reachable:
                reachable.add(node["id"])
                reachable.update(row[1] for row in graph["links"] if row[3] == node["id"])
        self.assertEqual(reachable, set(nodes))
        values = {n["type"]: n["widgets_values"] for n in nodes.values()}
        self.assertEqual(values["WDV3CalculationStore"], ["search", "", "reuse", ""])
        self.assertEqual(values["WDV3ExportReport"], ["out", "optimizer", True, False, True])
        self.assertEqual(values["WDV3ModelLoader"][1:3], ["cpu", False])
        self.assertIn(source["tagger"]["model"], values["WDV3ModelLoader"])
        self.assertEqual(values["WDV3ProfileInference"][:5],
                         [.42, .81, "text, watermark", "x{1,3}\n\\d+_lines", "highres"])
        rules = [n["widgets_values"] for n in nodes.values() if n["type"] == "WDV3RegionRules"]
        self.assertEqual(rules[0][:6], [0, .81, "coat", "solo", "shirt:0.731", "hat"])
        self.assertEqual(rules[1][6:9], ["blue_eyes", "smile", ""])
        self.assertEqual(rules[1][-4:], [True, "percent", 12.5, "#020FFF"])

    def test_portable_bindings_and_disabled_detector(self):
        source = profile()
        source["detectors"][0]["enabled"] = False
        portable, bindings = portable_profile(source)
        with self.assertRaisesRegex(ValueError, "yolo_models"):
            build_graph(portable)
        without_person = build_graph(portable, yolo_models={"yolo:face": bindings["yolo:face"]})
        disabled = next(n for n in without_person["nodes"] if n["type"] == "WDV3ProfileYOLO")
        self.assertEqual(disabled["widgets_values"][:3], [False, "person", ""])
        graph = build_graph(portable, yolo_models=bindings, wd_local_path="wd", device="cuda")
        detectors = [n["widgets_values"] for n in graph["nodes"] if n["type"] == "WDV3ProfileYOLO"]
        self.assertEqual(detectors[0][:5], [False, "person", "person_yolov8s-seg.pt", .33, "0, 3"])
        self.assertEqual(detectors[1][:5], [True, "face", "face_yolov9c.pt", .51, "0"])
        self.assertNotIn("yolo:", json.dumps(graph))

    def test_reject_lossy_projection(self):
        source = profile()
        source["detectors"].append(dict(name="extra", kind="sam", prompt="hat", confidence=.2,
                                        mask_threshold=.5, min_mask_area_px=1, max_regions=5))
        with self.assertRaisesRegex(ValueError, "YOLO"):
            build_graph(source)
        source["detectors"].pop()
        source["detectors"][1]["wd_view"]["padding_value"] = 20000
        with self.assertRaisesRegex(ValueError, "padding"):
            build_graph(source)

    @unittest.skipUnless(find_spec("comfy_api"), "requires ComfyUI V3 schemas")
    def test_registered_widgets_reconstruct_executor_inputs(self):
        from audit.test_comfy_nodes import PACKAGE
        from Scripts.optimizer_executor import CandidateExecutor
        from wdv3_comfy_test import comfy_optimizer_nodes as adapter

        source = validate_profile(profile())
        graph = json.loads(json.dumps(build_graph(source, search_pin="f" * 64)))
        outputs = {}
        wd = SimpleNamespace(directory=Path("wd"), device="cpu", model_id=source["tagger"]["model"],
                             metadata={"profile": {"size": 384}})

        def checksum(path):
            return {"model.safetensors": "a", "selected_tags.csv": "b"}.get(path.name, "c") * 64

        for node in graph["nodes"]:
            kind = node["type"]
            cls = PACKAGE.NODE_CLASS_MAPPINGS[kind]
            schema = cls.INPUT_TYPES()
            fields = {k: v for group in ("required", "optional")
                      for k, v in schema.get(group, {}).items()}
            slots = {s["name"]: s for s in node["inputs"]}
            for name, slot in slots.items():
                self.assertEqual(fields[name][0], slot["type"])
            widgets = [name for name in fields if name not in slots]
            kwargs = dict(zip(widgets, node["widgets_values"], strict=True))
            if kind == "WDV3ModelLoader":
                outputs[node["id"]] = (wd,)
            if kind not in ("WDV3ProfileInference", "WDV3ProfileYOLO", "WDV3RegionRules"):
                continue
            for name, slot in slots.items():
                if slot["link"] is not None:
                    _, src, out, *_ = graph["links"][slot["link"] - 1]
                    kwargs[name] = outputs[src][out]
            with patch.object(Path, "is_file", return_value=True), \
                    patch.object(Path, "resolve", lambda path, **kwargs: path.absolute()), \
                    patch.object(adapter, "detector_path", side_effect=Path), \
                    patch.object(adapter, "file_digest", side_effect=checksum):
                outputs[node["id"]] = cls.execute(**kwargs)
                if kind == "WDV3ProfileInference":
                    inference, options = outputs[node["id"]][0], outputs[node["id"]][1]
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        cls.execute(**dict(kwargs, weights_sha256="0" * 64))
        self.assertEqual(dict(options), policy_options(source))
        executor = CandidateExecutor(None, wd_models={wd.model_id: wd.directory},
                                     yolo_models={d["model_path"]: d["model_path"]
                                                  for d in source["detectors"]})
        labels = SimpleNamespace(names=[], general=[], character=[], rating=[])
        with patch.object(Path, "is_file", return_value=True), \
                patch.object(Path, "resolve", lambda path, **kwargs: path.absolute()), \
                patch("Scripts.optimizer_executor.file_digest", side_effect=checksum), \
                patch("Scripts.tagger_preprocessing.transform_metadata", return_value=wd.metadata["profile"]), \
                patch("Scripts.tagger_resources.load_tagger_metadata",
                      return_value=(labels, None, wd.directory.absolute())):
            self.assertEqual(inference, executor.inference_settings(source))


class CohortExportTests(unittest.TestCase):
    """Virtual search tree and byte-for-byte package; never publish a fixture."""

    def setUp(self):
        from PIL import Image

        self.root = Path("search").absolute()
        self.weights = Path("physical.pt").absolute()
        self.image = self.root / "one.png"
        stream = BytesIO()
        with Image.new("RGB", (2, 2), "white") as image:
            image.save(stream, format="PNG")
        self.files = {self.image: stream.getvalue(), self.weights: b"actual yolo bytes"}
        self.frames = [dict(id="one.png", image_sha256=sha256(self.files[self.image]))]
        self.source = profile()
        self.source["detectors"][0]["model_sha256"] = sha256(self.files[self.weights])
        self.source["detectors"][1]["enabled"] = False
        self.executor = SimpleNamespace(
            store=SimpleNamespace(dataset_root=self.root, root=Path("python-store").absolute()),
            yolo_models={"person_yolov8s-seg.pt": self.weights}, device="cpu",
            inference_settings=lambda _: {"wd": {"local_path": "wd"}})
        self.package = Path("package").absolute()
        self.kwargs = dict(profile=self.source, executor=self.executor, dataset_root=self.root,
                           store_path="graph-store", output_directory="reports",
                           previous={"version_id": 1, "digest": "e" * 64},
                           mode="cohort_final", search_frames=self.frames)

        def write(path, content, *, create_only):
            self.assertTrue(create_only)
            self.assertNotIn(path, self.files)
            self.files[path] = content

        def read(path, mode):
            self.assertEqual(mode, "rb")
            return BytesIO(self.files[Path(path)])

        self.enterContext(patch.object(Path, "resolve", lambda path, **kwargs: path.absolute()))
        self.enterContext(patch.object(Path, "is_dir", lambda path: path == self.root))
        self.enterContext(patch.object(Path, "is_file", lambda path: path in self.files))
        self.enterContext(patch.object(Path, "is_symlink", return_value=False))
        self.enterContext(patch.object(Path, "is_junction", return_value=False, create=True))
        self.enterContext(patch.object(Path, "iterdir", lambda path: (p for p in self.files if p.parent == path)))
        self.enterContext(patch.object(Path, "mkdir"))
        self.enterContext(patch("Scripts.optimizer_export.atomic_write", side_effect=write))
        self.enterContext(patch("Scripts.inference_plan.open", side_effect=read, create=True))

    def test_exact_inputs_only(self):
        with self.assertRaisesRegex(StoreError, "nonempty"):
            verify_cohort_inputs(self.root, [])
        with self.assertRaisesRegex(StoreError, "duplicate"):
            verify_cohort_inputs(self.root, self.frames * 2)
        with self.assertRaisesRegex(StoreError, "Missing"):
            verify_cohort_inputs(self.root, self.frames + [dict(self.frames[0], id="two.png")])
        with self.assertRaisesRegex(StoreError, "SHA-256"):
            verify_cohort_inputs(self.root, [dict(self.frames[0], image_sha256="0" * 64)])
        self.files[self.root / "unrelated.txt"] = b"extra"
        with self.assertRaisesRegex(StoreError, "Unexpected"):
            export_candidate(self.package, **self.kwargs)

    def test_physical_yolo_is_checked_before_package_write(self):
        self.files[self.weights] = b"changed"
        with self.assertRaisesRegex(StoreError, "YOLO file or SHA-256"):
            export_candidate(self.package, **self.kwargs)
        self.source["detectors"][0].pop("model_sha256")
        with self.assertRaisesRegex(StoreError, "pinned"):
            export_candidate(self.package, **self.kwargs)
        self.assertFalse(any(path.parent == self.package for path in self.files))

    def test_require_independent_stores(self):
        self.kwargs["store_path"] = self.executor.store.root
        with self.assertRaisesRegex(StoreError, "independent"):
            export_candidate(self.package, **self.kwargs)

    def test_final_package_and_external_parity_gate(self):
        from Scripts.inference_plan import pixel_identity
        from Scripts.workflow_api import normalized_image

        manifest = export_candidate(self.package, **self.kwargs)
        self.assertEqual(manifest["mode"], "cohort_final")
        self.assertEqual(set(manifest["files"]), {"profile.json", "workflow.json"})
        self.assertNotIn("preset", manifest)
        graph = json.loads(self.files[self.package / "workflow.json"])
        widgets = {n["type"]: n["widgets_values"] for n in graph["nodes"]}
        self.assertNotIn("WDV3LoadConfig", widgets)
        self.assertEqual(widgets["WDV3ProfileFiles"], [search_digest({"one.png": self.frames[0]["image_sha256"]})])
        self.assertEqual(widgets["WDV3CalculationStore"][2], "reuse")
        self.assertEqual(next(n for n in graph["nodes"] if n["type"] == "WDV3ProfileYOLO")
                         ["widgets_values"][2], str(self.weights))
        with normalized_image(BytesIO(self.files[self.image])) as image:
            pixels = pixel_identity(image)
        frame = dict(relative_path="one.png", pixel_identity=pixels, model={"identity": {}},
                     full_image={}, merged_tags={}, detectors={}, decisions=[],
                     geometry={"sam": [], "yolo": []}, settings={"sources": [], "options": {}})
        result = dict(complete=True, plan={"profile_digest": manifest["portable_digest"]},
                      frames={"one.png": dict(complete=True, parity=frame_signature(frame))})
        report = Path("report.json").absolute()
        self.files[report] = json.dumps(dict(schema_version=1, stage="results", frames=[frame])).encode()
        pin = sha256(self.files[self.package / "manifest.json"])
        with patch.object(Path, "read_bytes", lambda path: self.files[path]):
            def compare():
                return compare_export(self.package, result, report, manifest_sha256=pin, search_frames=self.frames)

            self.assertTrue(compare()["matched"])
            self.assertFalse(compare_export(self.package, result, report, search_frames=self.frames)["matched"])
            self.assertFalse(compare_export(self.package, result, report, manifest_sha256=pin)["matched"])
            self.files[self.root / "other.jpg"] = b"other"
            self.assertIn("Unexpected", compare()["issues"][0]["reason"])
            del self.files[self.root / "other.jpg"]
            original = self.files[report]
            frame["decisions"] = [{"reason": "below_threshold"}]
            self.files[report] = json.dumps(dict(schema_version=1, stage="results", frames=[frame])).encode()
            self.assertEqual(compare()["issues"], [{"frame": "one.png", "field": "rules"}])
            self.files[report] = original
            result["frames"]["one.png"]["parity"]["pixels"] = "0" * 64
            self.assertIn("pixels", compare()["issues"][0]["reason"])
            result["frames"].clear()
            self.assertIn("coverage", compare()["issues"][0]["reason"])


@unittest.skipUnless(find_spec("comfy_api"), "requires ComfyUI V3 schemas")
class ProfileFilesTests(unittest.TestCase):
    def test_graph_rechecks_directory_before_plan(self):
        from audit.test_comfy_nodes import PACKAGE
        from wdv3_comfy_test import comfy_optimizer_nodes as adapter

        node = PACKAGE.NODE_CLASS_MAPPINGS["WDV3ProfileFiles"]
        inventory = {"one.png": "f" * 64}
        pin = search_digest(inventory)
        store = {"dataset_root": "search"}
        selection = {"root": Path("search"), "paths": [Path("search/one.png")]}
        with patch.object(adapter.WDDatasetFiles, "execute", return_value=(selection, 1)) as scan, \
                patch.object(adapter, "search_inventory", return_value=inventory):
            self.assertEqual(node.execute(store, pin)[0], selection)
            inventory["extra.jpg"] = "e" * 64
            with self.assertRaisesRegex(ValueError, "changed"):
                node.execute(store, pin)
            scan.assert_called_once()

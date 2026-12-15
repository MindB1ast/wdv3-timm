"""Execute the export branch of the demo with deterministic inputs in ComfyUI."""
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
from audit.test_comfy_nodes import PACKAGE, ROOT
from audit.test_result_package import frame
from wdv3_comfy_test import comfy_ui_nodes as ui
from wdv3_comfy_test.Scripts.result_package import ResultPackage


class Fixture:
    RETURN_TYPES = PACKAGE.NODE_CLASS_MAPPINGS["WDV3Tagger"].RETURN_TYPES
    OUTPUT_IS_LIST = (True, True, False, False)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def run(self):
        record = frame()
        record["merged_tags"] = {"caption": "portrait"}
        package = ResultPackage.from_results(record)
        return ["portrait"], [json.dumps(record)], [], package


class ResultFilesUI(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_preset_round_trip(self):
        settings = ui.WDResultSaveSettings.execute(txt_mode="append", save_package=True).result[0]
        with patch.object(ui, "preset_directory", return_value=self.root):
            path = ui.WDSaveConfig.execute("portable", False, save_settings=settings).result[0]
        with patch.object(ui, "preset_files", return_value={"demo": Path(path)}):
            self.assertEqual(ui.WDLoadConfig.execute("demo").result[10], settings)

    def test_demo(self):
        import execution
        import nodes
        graph = json.loads((ROOT / "examples/comfyui_wdv3_result_files.json").read_bytes())
        prompt = {"4": {"class_type": "FileFixture", "inputs": {}}}
        links = {link[0]: link for link in graph["links"]}
        for node in graph["nodes"]:
            if node["id"] not in (6, 7):
                continue
            cls = PACKAGE.NODE_CLASS_MAPPINGS[node["type"]]
            sockets = {port["name"] for port in node["inputs"]}
            if node["type"]=="WDV3ResultSaveSettings":
                sockets.add('coordinate_profiles')
            widgets = [name for group in ("required", "optional")
                       for name in cls.INPUT_TYPES().get(group, {}) if name not in sockets]
            inputs = dict(zip(widgets, node["widgets_values"], strict=True))
            for idx, port in enumerate(node["inputs"]):
                _, source, slot, target, dest, kind = links[port["link"]]
                self.assertEqual((target, dest, kind), (node["id"], idx, port["type"]))
                inputs[port["name"]] = [str(source), slot]
            prompt[str(node["id"])] = {"class_type": node["type"], "inputs": inputs}
        prompt["7"]["inputs"]["output_directory"] = str(self.root)
        txt = self.root / "example.txt"
        txt.write_text("manual")
        server = SimpleNamespace(client_id=None, send_sync=lambda *args: None)
        with patch.dict(nodes.NODE_CLASS_MAPPINGS, dict(PACKAGE.NODE_CLASS_MAPPINGS, FileFixture=Fixture)):
            executor = execution.PromptExecutor(server, cache_args={"ram": 0, "ram_inactive": 0})
            checked = asyncio.run(execution.validate_prompt("demo", prompt, None))
            self.assertTrue(checked[0], checked)
            executor.execute(prompt, "demo", extra_data={}, execute_outputs=checked[2])
            self.assertTrue(executor.success, executor.status_messages)
        self.assertEqual(txt.read_text(), "manual, portrait")
        directory = self.root / "example.package"
        manifest = json.loads((directory / "manifest.json").read_bytes())
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["snapshot_id"], "1a2863c03dff27500f84776d039f4a97dcf80dfd4097126c2dd141ea011bfd6d")
        self.assertTrue((directory / manifest["preview"]).is_file())
        for row, name, tag, point in zip(manifest["regions"][:2], ("person", "face"),
                                         ("person", "hair"), ((0, 0), (1, 1)), strict=True):
            self.assertEqual(row["source"], name)
            self.assertIn(tag, row["local"]["general"])
            self.assertTrue((directory / row["crop"]).is_file())
            with Image.open(directory / row["mask"]["path"]) as mask:
                self.assertEqual(mask.getpixel(point), 255)
                self.assertEqual(mask.getpixel((1, 1) if name == "person" else (0, 0)), 0)

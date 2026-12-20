import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import comfy_pair as pair
from .comfy_queue import validate_nodes
from .comfy_upstream import project, verify
from .remote_rental import Blocked


class API(unittest.TestCase):
    def test_only_exact_slots(self):
        slots = dict(width=1328, height=784, seed=13)
        for key, name, value in (
            ("76", "positive", ["75", 0]), ("76", "model", ["83", 0]),
            ("76", "denoise", True), ("76", "cfg", 4), ("76", "scheduler", "normal"),
            ("76", "steps", 8), ("75", "text", ""), ("77", "text", "another prompt"),
            ("74", "width", 784), ("74", "batch_size", 2), ("76", "seed", 14),
            ("71", "device", "cpu"), ("72", "vae_name", "wrong"),
            ("46", "filename_prefix", "other"), ("73", "unexpected", {"api_node": True}),
        ):
            with self.subTest(key=key, name=name), self.assertRaises(Blocked):
                actual = pair.graph(slots, "sky")
                actual[key]["inputs"][name] = value
                pair.api_pin(actual, slots, "sky")

    def test_wrong_bytes(self):
        path = Path(self.enterContext(TemporaryDirectory()))/"template.json"
        path.write_bytes(b" "*pair.resources()[0]["size"])
        with self.assertRaisesRegex(Blocked, "SHA-256"):
            verify(path)


@unittest.skipUnless(os.getenv("ANIMA_UPSTREAM"), "Set ANIMA_UPSTREAM to the pinned original")
class Original(unittest.TestCase):
    def setUp(self):
        self.path = Path(os.environ["ANIMA_UPSTREAM"])
        self.raw = self.path.read_bytes()

    def test_read_only_proof(self):
        report = verify(self.path)
        template = json.loads(self.raw)
        before = pair.fingerprint(template)
        self.assertEqual(pair.fingerprint(project(template)), report["api_sha256"][0])
        self.assertEqual(pair.fingerprint(template), before)
        self.assertEqual(self.path.read_bytes(), self.raw)

    def test_structural_rejections_before_projection(self):
        # Mutate isolated in-memory test doubles, never the source file.
        for case in ("proxy", "nested", "turbo", "source", "switch", "outer", "link",
                     "duplicate", "negative", "steps", "model", "prefix", "disconnected"):
            with self.subTest(case=case):
                data = json.loads(self.raw)
                group, = data["definitions"]["subgraphs"]
                node = {n["id"]: n for n in group["nodes"] + data["nodes"]}
                if case == "proxy":
                    node[90]["properties"]["proxyWidgets"].reverse()
                elif case == "nested":
                    node[83]["type"] = "PartnerAPI"
                elif case == "turbo":
                    node[89]["widgets_values"] = [0]
                elif case == "source":
                    node[71]["properties"]["models"][0]["url"] = "https://example.invalid"
                elif case == "switch":
                    node[84]["inputs"][0]["name"] = "on_true"
                elif case == "outer":
                    data["links"][1][2] = 1
                elif case == "link":
                    group["links"][0]["type"] = "IMAGE"
                elif case == "duplicate":
                    group["links"].append(group["links"][0])
                elif case == "negative":
                    node[75]["widgets_values"] = ["other"]
                elif case == "steps":
                    node[79]["widgets_values"][0] = 8
                elif case == "model":
                    node[78]["widgets_values"][0] = "other"
                elif case == "prefix":
                    node[46]["widgets_values"] = ["other"]
                elif case == "disconnected":
                    node[77]["inputs"][0]["link"] = None
                with self.assertRaises(ValueError):
                    project(data)

    @unittest.skipUnless(os.getenv("ANIMA_OBJECT_INFO"), "Set ANIMA_OBJECT_INFO to CPU snapshot")
    def test_cpu_schema_does_not_authorize_execution(self):
        info = Path(os.environ["ANIMA_OBJECT_INFO"])
        report = verify(self.path, info)
        self.assertEqual(report["schemas_checked"], 8)
        self.assertCountEqual(report["missing_models"], [Path(name).name for name, _, _ in pair.FILES])
        with self.assertRaisesRegex(Blocked, "model unavailable"):
            validate_nodes(json.loads(info.read_bytes()), project(json.loads(self.raw)))

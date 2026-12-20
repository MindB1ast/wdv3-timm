"""Use the real persistent pipeline; substitute only model bindings and forwards."""
import hashlib
import io
import json
import os
import sys
import unittest
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from Scripts.low_ram_monitor import LowRamMonitor
from .archive_stream import PodRecords, V1, V2
from .contract import Cancelled, Plan, PROTOCOL, digest
from .inference import Inference, inference_adapter, version_pin
from .manifest import Original, Memory, LIMITS, RESERVE


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        LowRamMonitor().preflight()
        # Keep NumPy and the executor shared across successive fixture classes.
        # patch.dict rolls back late imports but not attributes on Scripts.
        import_module("numpy")
        import_module("Scripts.optimizer_executor")
        cls.enterClassContext(patch.dict(sys.modules, {
            "_wdv3_backend.Scripts.region_tagging": SimpleNamespace(RegionTagger=None),
            "_wdv3_backend.Scripts.model": SimpleNamespace(load_yolo_model=None),
            "torch": None,
        }))

    def setUp(self):
        LowRamMonitor().preflight()
        from PIL import Image
        from Scripts import optimizer_executor

        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.archive = self.root / "archive"
        wd = self.root / "wd"
        wd.mkdir()
        (wd / "model.safetensors").write_bytes(b"fixture")
        labels = wd / "selected_tags.csv"
        labels.write_bytes(b"name,category\nbow,0\nlow,0\nhero,4\nsafe,9\n")
        self.settings = dict(device="cuda", wd_models={"vit": wd}, yolo_models={})
        detectors = []
        for name in ("person", "face"):
            path = self.root / (name + ".pt")
            path.write_text(name)
            self.settings["yolo_models"][path.name] = path
            detectors.append(dict(name=name, model_path=path.name, classes=[0], kind="yolo", confidence=.3))
        self.profile = dict(schema_version=1, name="ready", tagger=dict(model="vit"), detectors=detectors,
                            full=dict(gen_threshold=.6, char_threshold=.7))
        self.enterContext(patch.object(optimizer_executor, "_preflight_wd", return_value=(
            dict(model_id="vit", local_path=str(wd), compute=dict(device="cuda"),
                 files={"weights": str(wd / "model.safetensors"), "selected_tags.csv": str(labels)}),
            dict(general={"bow", "low"}, character={"hero"}, ratings={"safe"}))))
        self.hooks = dict(wd=Mock(side_effect=lambda images: [
            dict(general=dict(bow=.8 if im.width < 10 else .4, low=.01),
                 character=dict(hero=.75), ratings=dict(safe=.94)) for im in images]),
            yolo=Mock(side_effect=lambda im, src: dict(regions=[dict(
                bbox=[int(src["name"] == "face"), 1, 8, 8], class_id=0, confidence=.92)])))
        self.path = self.root / "image.png"
        with Image.new("RGBA", (10, 10), "green") as im:
            im.paste("black", (0, 0, 4, 4))
            im.save(self.path)
        self.data = self.path.read_bytes()
        self.workspace = Memory(1000, 1000)
        self.free = Memory(2 << 30, 2 << 30)
        self.entries = tuple(Original(str(i)*32, hashlib.sha256(self.data).hexdigest(),
                                      len(self.data), "png", 10, 10) for i in (1, 2))
        self.plan = Plan(PROTOCOL, "a"*32, 1, "tag", "ordinary", None,
                         tuple(e.commitment for e in self.entries), (2,), digest([self.profile]), LIMITS,
                         version_pin(self.settings, self.workspace), hashlib.sha256(labels.read_bytes()).hexdigest())
        self.events = []

    def adapter(self, profiles=None, *, schema=V1):
        spec = Inference(self.plan, self.entries, profiles or (self.profile,))
        return inference_adapter(spec, settings=self.settings, workspace=self.workspace,
            available=lambda: self.free, upload=lambda ref: io.BytesIO(self.data),
            directory=self.archive, hooks=self.hooks, event=self.events.append, schema=schema)

    def test_v2_pinned_publication_manager_and_replay(self):
        from . import replay
        from manager.pod_archive_check import dictionary, validate

        pin = version_pin(self.settings, self.workspace, schema=V2)
        self.assertNotEqual(pin, self.plan.versions_sha256)
        self.plan = replace(self.plan, versions_sha256=pin)
        spec = Inference(self.plan, self.entries, (self.profile,))
        execute, accept = self.adapter(schema=V2)
        link = accept(self.plan, execute(self.plan, self.events.append, lambda: False))
        self.assertEqual(link["schema"], V2)
        path = self.archive / (self.plan.sha256 + ".jsonl")
        labels = dictionary(self.root / "wd" / "selected_tags.csv", self.plan.vocabulary_sha256)

        def admit(size):
            self.assertLessEqual(size + RESERVE, LowRamMonitor().preflight()["available_bytes"])

        with path.open("rb") as stream:
            ranges = list(validate(stream, spec, labels, admit, schema=V2, scratch=self.root))
        self.assertEqual([r["end"] for r in ranges], [2])
        source = PodRecords(path, spec, link["sha256"], link["size"], admit)
        args = source, self.plan, self.entries, spec.profiles, labels
        # The external receipt is the producer's own published record
        # (inference_adapter accept); replay binds it to the adapter pins.
        self.assertEqual(set(link), {"schema", "archive", "size", "sha256"})
        self.assertEqual(replay.verify(*args, memory=admit, receipt=link)["rows"], 2)
        self.assertEqual(len(list(replay.replay(*args, memory=admit, receipt=link))), 2)
        for bad in (dict(link, sha256="0" * 64), dict(link, size=link["size"] - 1),
                    dict(link, archive="0" * 64)):
            with self.assertRaises(replay.ReplayError):
                replay.verify(*args, memory=admit, receipt=bad)

    def test_v2_refuses_v1_pin_and_changed_final_pin(self):
        with self.assertRaises(ValueError):
            self.adapter(schema=V2)[0](self.plan, self.fail, lambda: False)
        self.hooks["wd"].assert_not_called()
        self.hooks["yolo"].assert_not_called()
        self.plan = replace(self.plan, versions_sha256=version_pin(self.settings, self.workspace, schema=V2))
        def change_after_last_frame(done):
            if done == len(self.entries):
                (self.root / "wd" / "model.safetensors").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.adapter(schema=V2)[0](self.plan, change_after_last_frame, lambda: False)
        self.assertEqual((self.root / "wd" / "model.safetensors").read_bytes(), b"changed")
        self.assertTrue(self.hooks["wd"].called)
        self.assertEqual(list(self.archive.iterdir()), [])

    @unittest.skipUnless(sys.platform == "linux" and os.getenv("WDV3_LINUX_ARCHIVE_50") == "1",
                         "explicit large Linux fixture only")
    def test_linux_v2_fifty_crops(self):
        from .runtime import available, check_space
        from Scripts import optimizer_executor
        from manager.pod_archive_check import dictionary, validate

        available().admit(Memory(8 << 30, 0))
        check_space(self.root, 2 << 30)
        tags = {f"rejected_{i:05d}": .01 for i in range(9000)}
        labels = self.root / "wd" / "selected_tags.csv"
        labels.write_bytes(("name,category\nbow,0\nhero,4\nsafe,9\n" +
                            "".join(f"{tag},0\n" for tag in tags)).encode())
        _, categories = optimizer_executor._preflight_wd.return_value
        categories["general"] = {"bow", *tags}
        self.hooks["wd"].side_effect = lambda images: [
            dict(general=dict(tags, bow=.9), character={"hero": .75}, ratings={"safe": .94})
            for _ in images]
        self.profile["detectors"] = self.profile["detectors"][:1]
        self.hooks["yolo"].side_effect = lambda image, source: dict(regions=[
            dict(bbox=[i % 10, i // 10, i % 10 + 1, i // 10 + 1], class_id=0, confidence=.9)
            for i in range(50)])
        self.entries = self.entries[:1]
        self.plan = replace(self.plan, inputs=self.plan.inputs[:1], ends=(1,),
                            profiles_sha256=digest([self.profile]),
                            vocabulary_sha256=hashlib.sha256(labels.read_bytes()).hexdigest(),
                            versions_sha256=version_pin(self.settings, self.workspace, schema=V2))
        spec = Inference(self.plan, self.entries, (self.profile,))
        execute, accept = inference_adapter(spec, settings=self.settings, workspace=self.workspace,
            available=lambda: Memory(available().ram, 2 << 30), upload=lambda ref: io.BytesIO(self.data),
            directory=self.archive, hooks=self.hooks, event=self.events.append, schema=V2)
        link = accept(self.plan, execute(self.plan, self.events.append, lambda: False))
        self.assertEqual(self.hooks["wd"].call_count, 51)
        self.assertGreater(link["size"], 64 << 20)
        sizes = []
        def admit(size):
            sizes.append(size)
            available().admit(Memory(size, 0))
        with (self.archive / (self.plan.sha256 + ".jsonl")).open("rb") as stream:
            ranges = list(validate(stream, spec, dictionary(labels, self.plan.vocabulary_sha256),
                                   admit, schema=V2, scratch=self.root))
        self.assertEqual([r["end"] for r in ranges], [1])
        self.assertLess(max(sizes), 64 << 20)

    def test_native_parity_and_link(self):
        from Scripts.artifact_store import ArtifactStore
        from Scripts.optimizer_executor import CandidateExecutor
        execute, accept = self.adapter()
        link = execute(self.plan, self.events.append, lambda: False)
        self.assertEqual(self.events[0]["event"], "caption")
        self.assertEqual(self.events[1::2], [1, 2])
        self.assertEqual(accept(self.plan, link), link)
        self.assertEqual(set(link), {"schema", "archive", "size", "sha256"})
        path = self.archive / (link["archive"] + ".jsonl")
        _, first, second, _ = map(json.loads, path.read_bytes().splitlines())
        self.assertEqual(first["parity"], second["parity"])
        self.assertEqual(first["raw"]["frames"][0]["full_image"]["general"]["low"], .01)
        self.assertEqual(self.hooks["yolo"].call_count, 4)
        worker = CandidateExecutor(ArtifactStore(self.root), hooks=self.hooks, **self.settings)
        native = worker.run(self.profile, [dict(id=self.path.name, image_sha256=self.entries[0].image_sha256)])
        self.assertTrue(native["complete"], native["issues"])
        self.assertEqual(first["parity"], native["frames"][self.path.name]["parity"])
        self.check_archive(path, (self.profile,))
        path.write_bytes(b"x" * link["size"])
        with self.assertRaises(ValueError):
            accept(self.plan, link)

    def check_archive(self, path, profiles):
        from manager.pod_archive_check import dictionary, validate
        spec = Inference(self.plan, self.entries, profiles)
        labels = dictionary(self.root / "wd" / "selected_tags.csv", self.plan.vocabulary_sha256)
        with path.open("rb") as stream:
            self.assertEqual([r["end"] for r in validate(stream, spec, labels, lambda _: None)], [2])

    def test_fractional_redistribute_shared_crop_and_partial_hits(self):
        from copy import deepcopy
        from importlib import import_module
        from Scripts.artifact_store import ArtifactStore
        from Scripts.optimizer_executor import CandidateExecutor, _runtime
        from Scripts.persistent_evidence import load_evidence
        from manager.optimizer_planner import policy_options
        from manager.pod_client import Denied
        from manager.pod_archive_check import dictionary, validate

        self.hooks["yolo"].side_effect = lambda image, src: dict(regions=[
            dict(bbox=[.2, 1.1, 7.7, 8.5], class_id=0, confidence=.91)])
        for detector in self.profile["detectors"]:
            detector["wd_view"] = dict(padding_unit="percent", padding_value=40)
        other = deepcopy(self.profile)
        other["detectors"][1]["wd_view"]["padding_value"] = 20
        profiles = self.profile, other
        self.plan = replace(self.plan, role="search", partition="search", split_sha256="b"*64,
                            profiles_sha256=digest(profiles))
        execute, accept = self.adapter(profiles)
        link = accept(self.plan, execute(self.plan, self.events.append, lambda: False))
        path = self.archive / (link["archive"] + ".jsonl")
        self.check_archive(path, profiles)
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        shared, = [s for s in rows[1]["stages"] if s["stage"] == "wd_crop"]
        self.assertEqual(len(shared["parents"]), 2)
        self.assertEqual(sorted(s["status"] for s in rows[2]["stages"] if s["stage"] == "wd_crop"),
                         ["computed", "reused"])
        self.assertEqual(self.hooks["wd"].call_count, 6)
        self.assertEqual(self.hooks["yolo"].call_count, 4)
        store = ArtifactStore(self.root)
        worker = CandidateExecutor(store, hooks=self.hooks, **self.settings)
        ops = import_module(_runtime.__package__ + ".comfy_evidence")
        for j, profile in enumerate(profiles):
            native = worker.run(profile, [dict(id=self.path.name, image_sha256=self.entries[0].image_sha256)])
            self.assertTrue(native["complete"], native["issues"])
            frame = native["frames"][self.path.name]
            self.assertEqual(rows[j+1]["parity"], frame["parity"])
            evidence = load_evidence(store, frame["evidence_ref"])
            detail = ops.apply_filters(evidence, policy_options(profile)).data()["frames"][0]
            self.assertEqual(rows[j+1]["caption"], ops.formatted_text(detail))
            self.assertEqual(rows[j+1]["result"]["detectors"], detail["detectors"])
        labels = dictionary(self.root / "wd" / "selected_tags.csv", self.plan.vocabulary_sha256)
        for corrupt in ("parents", "geometry", "dictionary", "coverage", "caption", "artifact"):
            bad = deepcopy(rows)
            if corrupt == "parents":
                next(s for s in bad[1]["stages"] if s["stage"] == "wd_crop")["parents"].pop()
            elif corrupt == "geometry":
                bad[1]["raw"]["frames"][0]["detectors"]["face"][0]["view"]["fill_px"][0] += 1
            elif corrupt == "dictionary":
                del bad[1]["raw"]["frames"][0]["full_image"]["general"]["low"]
            elif corrupt == "caption":
                bad[1]["caption"] += "!"
            elif corrupt == "artifact":
                bad[1]["stages"][0]["artifact_id"] = "0"*64
            else:
                bad[2]["profile"] = 0
            stream = io.BytesIO(b"".join(json.dumps(r).encode()+b"\n" for r in bad))
            with self.assertRaises((ValueError, KeyError, Denied)):
                list(validate(stream, Inference(self.plan, self.entries, profiles), labels, lambda _: None))

    def test_search_reuses_stages(self):
        profiles = self.profile, dict(self.profile, full=dict(gen_threshold=.1, char_threshold=.5))
        self.plan = replace(self.plan, role="search", partition="search", split_sha256="b"*64,
                            profiles_sha256=digest(profiles))
        execute, accept = self.adapter(profiles)
        accept(self.plan, execute(self.plan, self.events.append, lambda: False))
        self.assertEqual(self.events, [1, 2])
        self.assertEqual(self.hooks["yolo"].call_count, 4)
        self.assertEqual(self.hooks["wd"].call_count, 6)

    def test_detector_models_loaded_once_in_series(self):
        # Exercise the native model cache instead of the YOLO inference hook.
        self.hooks.pop("yolo")
        network = Mock(return_value=[SimpleNamespace(boxes=[])])
        load = Mock(return_value=network)
        with patch.object(sys.modules["_wdv3_backend.Scripts.model"], "load_yolo_model", load):
            execute, accept = self.adapter()
            accept(self.plan, execute(self.plan, self.events.append, lambda: False))
        self.assertEqual(load.call_count, 2)
        self.assertEqual(network.call_count, 4)
        self.assertTrue(all(call.kwargs["allow_download"] is False for call in load.call_args_list))

    def test_overlap_before_first_crop(self):
        from .inference_core import admission
        from Scripts import regions
        one = admission(self.entries[0], [(8, 7)], 4, self.workspace)
        with patch.object(regions, "prepare_region_view", side_effect=AssertionError) as crop:
            for self.free in (Memory(RESERVE + one.ram, 2 << 30), Memory(2 << 30, one.vram)):
                with self.assertRaises(MemoryError):
                    self.adapter()[0](self.plan, self.fail, lambda: False)
                crop.assert_not_called()
        self.assertFalse(list(self.archive.iterdir()))
        with self.assertRaises(ValueError):
            admission(self.entries[0], [(10000, 5000)] * 2, 4, self.workspace)

    def test_pins_cancel_and_bad_score(self):
        execute, _ = self.adapter()
        with self.assertRaises(Cancelled):
            execute(self.plan, self.fail, lambda: True)
        with self.assertRaises(ValueError):
            execute(replace(self.plan, versions_sha256="0"*64), self.fail, lambda: False)
        self.hooks["wd"].side_effect = lambda images: [dict(general=dict(bow=.9, low=float("nan")),
            character=dict(hero=.8), ratings=dict(safe=.99))]
        with self.assertRaises(ValueError):
            execute(self.plan, self.fail, lambda: False)
        self.assertFalse(list(self.archive.iterdir()))

    def test_dictionary_version_and_profile_pins(self):
        with self.assertRaises(ValueError):
            self.adapter((dict(self.profile, name="other"),))
        original = self.plan
        for field in ("versions_sha256", "vocabulary_sha256"):
            self.plan = replace(original, **{field: "0"*64})
            with self.assertRaises(ValueError):
                self.adapter()[0](self.plan, self.fail, lambda: False)
        self.hooks["wd"].assert_not_called()
        self.hooks["yolo"].assert_not_called()


if __name__ == "__main__":
    unittest.main()

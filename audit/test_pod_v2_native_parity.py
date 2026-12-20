"""V2 producer vs independent native evidence. Synthetic model hooks, no GPU."""
import hashlib
import io
import unittest
from copy import deepcopy
from dataclasses import replace
from importlib import import_module

from Scripts.low_ram_monitor import LowRamMonitor
from manager.pod_archive_check import dictionary, validate
from manager.pod_client import Denied
from wdv3_server import test_inference
from wdv3_server.archive_stream import PodRecords, V2, Writer
from wdv3_server.contract import digest
from wdv3_server.inference import Inference, inference_adapter, version_pin
from wdv3_server.manifest import RESERVE


class NativeParityV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Compose the light fixture without inheriting its V1 test cases.
        cls.addClassCleanup(test_inference.InferenceTest.doClassCleanups)
        test_inference.InferenceTest.setUpClass()

    def setUp(self):
        f = self.fixture = test_inference.InferenceTest()
        self.addCleanup(f.doCleanups)
        f.setUp()
        from PIL import Image

        other = f.root / "other.png"
        with Image.new("RGB", (13, 11), "navy") as image:
            image.paste("coral", (2, 1, 7, 9))
            image.save(other)
        data = other.read_bytes()
        first, second = f.entries
        second = replace(second, width=13, height=11, size=len(data),
                         image_sha256=hashlib.sha256(data).hexdigest())
        self.entries = first, second
        self.paths = {first.ref: f.path, second.ref: other}
        self.plan = replace(f.plan, inputs=tuple(e.commitment for e in self.entries),
                            versions_sha256=version_pin(f.settings, f.workspace, schema=V2))
        self.labels = dictionary(f.root / "wd" / "selected_tags.csv", self.plan.vocabulary_sha256)
        # Make both source and frame swaps observable, even below threshold.
        f.hooks["yolo"].side_effect = lambda image, source: dict(regions=[dict(
            bbox=([1.2, 1, image.width - 3, 5] if source["name"] == "face"
                  else [0, .5, image.width - 1, 9]), class_id=0, confidence=.92)])
        f.hooks["wd"].side_effect = lambda images: [
            dict(general=dict(bow=.8 if im.width < 10 else .4, low=im.width / 1000),
                 character=dict(hero=.75 if im.getpixel((0, 0))[2] == 0 else .03),
                 ratings=dict(safe=.94)) for im in images]

    def admit(self, size):
        self.assertLessEqual(size + RESERVE, LowRamMonitor().preflight()["available_bytes"])

    def produce(self, search):
        f = self.fixture
        profiles = (f.profile,)
        plan = self.plan
        if search:
            profiles += (dict(f.profile, name="relaxed", full=dict(gen_threshold=.2, char_threshold=.7)),)
            plan = replace(plan, role="search", partition="search", split_sha256="b" * 64,
                           profiles_sha256=digest(profiles))
        spec = Inference(plan, self.entries, profiles)
        timeline = []

        def upload(ref):
            timeline.append(("upload", ref))
            return self.paths[ref].open("rb")

        def caption(event):
            timeline.append((event, f.hooks["wd"].call_count, f.hooks["yolo"].call_count))

        execute, accept = inference_adapter(
            spec, settings=f.settings, workspace=f.workspace, available=lambda: f.free,
            upload=upload, directory=f.archive, hooks=f.hooks, event=caption, schema=V2)
        link = accept(plan, execute(plan, timeline.append, lambda: False))
        self.assertEqual(link["schema"], V2)
        path = f.archive / (plan.sha256 + ".jsonl")
        source = PodRecords(path, spec, link["sha256"], link["size"], self.admit)
        header, *rows, tail = source.records()
        self.assertEqual([(r["index"], r["profile"], r["identity"]["ref"]) for r in rows],
                         [(i, j, e.ref) for i, e in enumerate(self.entries)
                          for j in range(len(profiles))])
        expected = []
        for i, entry in enumerate(self.entries, 1):
            expected.append(("upload", entry.ref))
            if not search:
                event = dict(event="caption", ref=entry.ref, caption=rows[i - 1]["caption"])
                expected.append((event, 3 * i, 2 * i))
            expected.append(i)
        self.assertEqual(timeline, expected)
        self.assertEqual(f.hooks["wd"].call_count, 6)
        self.assertEqual(f.hooks["yolo"].call_count, 4)
        early = None if search else timeline[1][0]
        with path.open("rb") as stream:
            self.check_ranges(stream, spec, early)
        return spec, header, rows, tail

    def check_ranges(self, stream, spec, early=None):
        ranges = list(validate(stream, spec, self.labels, self.admit, early=early,
                               schema=V2, scratch=self.fixture.root))
        self.assertEqual([(r["start"], r["end"]) for r in ranges], [(0, len(self.entries))])

    def compare_native(self, spec, rows):
        from Scripts.artifact_store import ArtifactStore
        from Scripts.optimizer_executor import CandidateExecutor, _runtime
        from Scripts.persistent_evidence import load_evidence
        from manager.optimizer_planner import policy_options

        f = self.fixture
        ops = import_module(_runtime.__package__ + ".comfy_evidence")
        store = ArtifactStore(f.root)
        worker = CandidateExecutor(store, hooks=f.hooks, **f.settings)
        inputs = [dict(id=self.paths[e.ref].name, image_sha256=e.image_sha256) for e in self.entries]
        for j, profile in enumerate(spec.profiles):
            native = worker.run(profile, inputs)
            self.assertTrue(native["complete"], native["issues"])
            self.assertEqual(set(native["frames"]), {item["id"] for item in inputs})
            for i, item in enumerate(inputs):
                with self.subTest(frame=item["id"], profile=j):
                    row = rows[i * len(spec.profiles) + j]
                    self.assertEqual(row["identity"]["image_sha256"], item["image_sha256"])
                    frame = native["frames"][item["id"]]
                    evidence = load_evidence(store, frame["evidence_ref"])
                    raw, = evidence.data()["frames"]
                    detail, = ops.apply_filters(evidence, policy_options(profile)).data()["frames"]
                    exported, = row["raw"]["frames"]
                    result = row["result"]
                    self.assertEqual(row["parity"], frame["parity"])
                    self.assertEqual(row["caption"], ops.formatted_text(detail))
                    self.assertEqual(result["merged_tags"], frame["merged_tags"])
                    self.assertEqual(result["geometry"], frame["geometry"])
                    self.assertCountEqual(result["decisions"], detail["decisions"])
                    for key in ("full_image", "detectors"):
                        self.assertEqual(exported[key], raw[key])
                        self.assertEqual(result[key], detail[key])
                    self.assertEqual(set(exported["detectors"]), {"person", "face"})
                    person, = exported["detectors"]["person"]
                    face, = exported["detectors"]["face"]
                    for scores in (exported["full_image"], person, face):
                        for category, tags in self.labels.items():
                            self.assertEqual(set(scores[category]), tags)
                        self.assertGreater(scores["general"]["low"], 0)
                        self.assertLess(scores["general"]["low"], .2)
                    low = [d for d in result["decisions"] if d["tag"] == "low"]
                    self.assertCountEqual([d["source"] for d in low], ["full", "person", "face"])
                    self.assertTrue(all(d["status"] == "rejected" and d["reason"] for d in low))

    def test_ordinary_first_caption_without_controls(self):
        spec, _, rows, _ = self.produce(search=False)
        self.compare_native(spec, rows)
        self.assertTrue(rows[0]["caption"])
        self.assertNotEqual(rows[0]["caption"], rows[1]["caption"])

    def test_search_reuses_full_person_face_across_policies(self):
        spec, _, rows, _ = self.produce(search=True)
        self.compare_native(spec, rows)
        for base, relaxed in zip(rows[::2], rows[1::2], strict=True):
            self.assertNotEqual(base["result"]["full_image"]["general"],
                                relaxed["result"]["full_image"]["general"])
            self.assertEqual([s["status"] for s in relaxed["stages"]], ["reused"] * 5)

    def test_manager_rejects_reframed_substitutions(self):
        spec, header, rows, tail = self.produce(search=False)
        first = dict(ref=self.entries[0].ref, caption=rows[0]["caption"])
        for change in ("early", "early_text", "duplicate", "geometry", "low", "reason", "caption"):
            with self.subTest(change=change):
                a, b = deepcopy(rows)
                early = first
                if change == "early":
                    early = dict(first, ref=self.entries[1].ref)
                elif change == "early_text":
                    early = dict(first, caption=b["caption"])
                elif change == "duplicate":
                    b = dict(a, index=1)
                elif change == "geometry":
                    for frame in (b["raw"]["frames"][0], b["result"]):
                        frame["detectors"]["face"][0]["bbox"][0] += .25
                elif change == "low":
                    b["raw"]["frames"][0]["detectors"]["person"][0]["general"]["low"] = .001
                    b["result"]["detectors"]["person"][0]["raw_scores"]["general"]["low"] = .001
                elif change == "reason":
                    next(d for d in b["result"]["decisions"] if d["tag"] == "low")["reason"] = "merged"
                else:
                    b["caption"] += "!"
                # Valid V2 section checksums: rejection must come from admission.
                stream = io.StringIO()
                writer = Writer(stream)
                writer.section("header", header)
                writer.row(a)
                writer.row(b)
                writer.section("end", tail)
                with self.assertRaises((Denied, ValueError)):
                    self.check_ranges(io.BytesIO(stream.getvalue().encode()), spec, early)

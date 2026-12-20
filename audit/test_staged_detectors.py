import base64
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from PIL import Image

from audit.staged_detectors import (
    BASE_RULE,
    DETECTORS,
    GRAPH_PATH,
    HUGE,
    RouteError,
    build_package,
    detector_branch,
    fixation_check,
    frame_png_base64,
    graph_prompt,
    huge_kit_check,
    load_graph,
    parse_fixation,
    resume_plan,
    structure_checks,
    widgets_for,
)

ROOT = Path(__file__).resolve().parents[1]


def synthetic_detail(size, rows, source_name="person"):
    return {
        "image_id": "probe-digest",
        "image_size": list(size),
        "image_index": 0,
        "full_image": {
            "general": {"1girl": 0.9},
            "character": {},
            "ratings": {},
            "raw_scores": {"general": {"1girl": 0.9}, "character": {}, "ratings": {}},
        },
        "detectors": {source_name: rows},
        "merged_tags": {
            "caption": "1girl, solo",
            "general": {"1girl": 0.9, "solo": 0.8},
            "character": {},
            "ratings": {},
        },
        "decisions": [],
        "geometry": {"yolo": []},
        "settings": {
            "options": {"general_threshold": 0.35, "character_threshold": 0.75},
            "sources": [],
        },
        "model": {"model_id": HUGE},
        "schema_version": 1,
        "stage": "results",
    }


def synthetic_row():
    return {
        "region_id": 0,
        "bbox": [12.5, 20.5, 200.7, 300.2],
        "class_id": 0,
        "confidence": 0.87,
        "crop_bbox": [13, 21, 200, 300],
        "general": {"solo": 0.8},
        "character": {},
        "ratings": {},
        "raw_scores": {"general": {"solo": 0.8}, "character": {}, "ratings": {}},
        "decisions": {},
    }


class GraphPromptTests(unittest.TestCase):
    def setUp(self):
        self.graph = load_graph(GRAPH_PATH)

    def test_saved_graph_converts_with_pilot_overrides(self):
        prompt, nodes = graph_prompt(self.graph, "wdv3/01.png", "person")
        self.assertEqual(set(prompt), {"1", "2", "3", "4", "5", "6", "7"})
        self.assertEqual(prompt["1"]["inputs"]["image"], "wdv3/01.png")
        self.assertNotIn("upload", prompt["1"]["inputs"])
        loader = prompt[str(nodes["WDV3ModelLoader"])]["inputs"]
        self.assertEqual(loader["repo_id"], HUGE)
        self.assertEqual(loader["device"], "cpu")
        self.assertIs(loader["download_missing"], False)
        options = prompt[str(nodes["WDV3Options"])]["inputs"]
        self.assertEqual(options["general_threshold"], 0.35)
        self.assertEqual(options["character_threshold"], 0.75)
        self.assertEqual(options["cache_mode"], "off")
        self.assertEqual(options["tag_separator"], ", ")
        yolo = prompt[str(nodes["WDV3YOLODetector"])]["inputs"]
        self.assertEqual(yolo["model"], "person_yolov8m-seg.pt")
        self.assertEqual(yolo["source_name"], "person")
        self.assertEqual(yolo["classes"], "0")
        self.assertEqual(yolo["device"], "cpu")
        self.assertIs(yolo["download_missing"], False)
        self.assertEqual(yolo["rules"], [str(nodes["WDV3RegionRules"]), 0])
        tagger = prompt[str(nodes["WDV3Tagger"])]["inputs"]
        self.assertEqual(tagger["images"], [str(nodes["LoadImage"]), 0])
        self.assertEqual(tagger["wd_model"], [str(nodes["WDV3ModelLoader"]), 0])
        self.assertEqual(tagger["options"], [str(nodes["WDV3Options"]), 0])
        self.assertEqual(tagger["detectors"], [str(nodes["WDV3YOLODetector"]), 0])
        self.assertNotIn("sam_model", tagger)
        preview = prompt[str(nodes["WDV3Preview"])]["inputs"]
        self.assertEqual(preview["results_json"], [str(nodes["WDV3Tagger"]), 1])
        self.assertEqual(preview["images"], [str(nodes["LoadImage"]), 0])
        self.assertEqual(preview["preview_limit"], 16)

    def test_face_detector_override_keeps_graph_unchanged(self):
        prompt, _ = graph_prompt(self.graph, "wdv3/01.png", "face")
        yolo = prompt["7"]["inputs"]
        self.assertEqual(yolo["model"], DETECTORS["face"]["model"])
        self.assertEqual(yolo["source_name"], "face")
        rules = prompt["6"]["inputs"]
        self.assertTrue(
            rules["full_image_only_tags"].startswith("1boy, 1girl, 1other")
        )

    def test_widget_schema_drift_is_a_route_diagnosis(self):
        drifted = json.loads(json.dumps(self.graph["nodes"][1]))
        drifted["widgets_values"].append("unexpected")
        with self.assertRaises(RouteError) as caught:
            widgets_for(drifted)
        self.assertIn("не совпадает", str(caught.exception))

    def test_unknown_detector_is_rejected(self):
        with self.assertRaises(RouteError):
            graph_prompt(self.graph, "wdv3/01.png", "hands")

    def test_structure_checks_pass_on_saved_graph(self):
        checks = structure_checks(self.graph)
        self.assertTrue(checks)
        for check in checks:
            self.assertTrue(check["ok"], check)


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix="wdv3-staged-detectors-"))

    def tearDown(self):
        for path in sorted(self.work.rglob("*"), reverse=True):
            path.unlink(missing_ok=True) if path.is_file() else path.rmdir()
        self.work.rmdir()

    def source_frame(self, size=(256, 320)):
        path = self.work / "01.png"
        Image.new("RGB", size, (30, 60, 90)).save(path)
        return path

    def test_package_from_running_graph_detail_is_importable(self):
        source = self.source_frame()
        detail = synthetic_detail((256, 320), [synthetic_row()])
        record, package_path = build_package(
            detail, source, "01.png", self.work / "packages"
        )
        manifest = json.loads(
            (package_path / "manifest.json").read_text(encoding="utf8")
        )
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(
            manifest["image_source"]["dataset_relative_path"], "01.png"
        )
        self.assertTrue((package_path / manifest["image"]).is_file())
        region = manifest["regions"][0]
        self.assertEqual(region["bbox"], [12, 20, 201, 301])
        self.assertEqual(region["detection_bbox"], [12.5, 20.5, 200.7, 300.2])
        self.assertEqual(region["source"], "person")
        self.assertIn("solo", region["local"]["general"])
        self.assertEqual(manifest["merged"]["caption"], "1girl, solo")
        with Image.open(package_path / manifest["image"]) as stored:
            self.assertEqual(stored.size, (256, 320))
            digest = sha256(stored.convert("RGB").tobytes()).hexdigest()
        self.assertEqual(manifest["image_digest"], digest)
        self.assertEqual(record["snapshot_id"], manifest["snapshot_id"])

    def test_rebuild_is_idempotent_by_snapshot(self):
        source = self.source_frame()
        detail = synthetic_detail((256, 320), [synthetic_row()])
        first, first_path = build_package(
            detail, source, "01.png", self.work / "packages"
        )
        second, second_path = build_package(
            detail, source, "01.png", self.work / "packages"
        )
        self.assertEqual(first["snapshot_id"], second["snapshot_id"])
        self.assertEqual(first_path, second_path)

    def test_pixel_digest_matches_manager_computation(self):
        source = self.source_frame()
        encoded = frame_png_base64(source)
        with Image.open(source) as original:
            pixels = sha256(original.convert("RGB").tobytes()).hexdigest()
        from Scripts.result_package import ResultPackage

        detail = synthetic_detail((256, 320), [])
        detail["image_png"] = encoded
        detail["dataset_relative_path"] = "01.png"
        image = ResultPackage.from_results([detail]).data()["images"][0]
        self.assertEqual(image["image_digest"], pixels)

    def test_zero_regions_is_a_valid_package(self):
        source = self.source_frame()
        detail = synthetic_detail((256, 320), [])
        record, package_path = build_package(
            detail, source, "02.png", self.work / "packages"
        )
        manifest = json.loads(
            (package_path / "manifest.json").read_text(encoding="utf8")
        )
        self.assertEqual(manifest["regions"], [])
        self.assertEqual(record["snapshot_id"], manifest["snapshot_id"])
        self.assertEqual(manifest["merged"]["caption"], "1girl, solo")


class OfflineCheckTests(unittest.TestCase):
    def test_incomplete_huge_kit_lists_missing_files(self):
        with tempfile.TemporaryDirectory() as scratch:
            comfy = Path(scratch)
            kit_dir = (
                comfy / "custom_nodes" / "wdv3-timm" / "models" / "taggers"
                / "animetimm" / "convnextv2_huge.dbv4-full"
            )
            kit_dir.mkdir(parents=True)
            (kit_dir / "config.json").write_text("{}", encoding="utf8")
            result = huge_kit_check(comfy)
            self.assertFalse(result["ok"])
            self.assertIn("selected_tags.csv", result["detail"])
            self.assertIn("preprocess.json", result["detail"])


class FakeManager:
    def __init__(self, versions=None, listing=None):
        self.versions = versions or {}
        self.listing = listing or {"count": 0, "items": []}

    def request(self, method, path, **kwargs):
        class Response:
            def __init__(self, payload):
                self.payload = payload

            def json(self):
                return self.payload

        assert method == "GET" and path == "/attempts", path
        return Response(self.listing)

    def version(self, image_id, version_id):
        state = self.versions.get(version_id)
        if state is None:
            raise RouteError("Запись не найдена")
        return state


class FixationTests(unittest.TestCase):
    def test_parse_fixation_reads_journal_evidence(self):
        digest = "a" * 64
        items = [{
            "evidence": [
                "root:1",
                f"01.png:{digest}",
                "ignored-entry:deadbeef",
            ],
        }]
        fixed = parse_fixation(items, {"01.png", "02.png"})
        self.assertEqual(fixed, {"01.png": digest})

    def test_fixation_check_compares_hashes(self):
        frames = ["01.png", "02.png"]
        digests = {"01.png": "a" * 64, "02.png": "b" * 64}
        listing = {
            "count": 1,
            "items": [{
                "evidence": [
                    f"01.png:{'a' * 64}",
                    f"02.png:{'c' * 64}",
                ],
            }],
        }
        result = fixation_check(FakeManager(listing=listing), frames, digests)
        self.assertFalse(result["ok"])
        self.assertIn("02.png", result["detail"])
        good = {
            "count": 1,
            "items": [{"evidence": [
                f"01.png:{'a' * 64}", f"02.png:{'b' * 64}",
            ]}],
        }
        result = fixation_check(FakeManager(listing=good), frames, digests)
        self.assertTrue(result["ok"])
        empty = fixation_check(FakeManager(), frames, digests)
        self.assertFalse(empty["ok"])


def signature():
    return {
        "graph_sha256": "probe", "model_repo_id": HUGE,
        "detectors": {k: DETECTORS[k] for k in DETECTORS},
        "manager": "http://127.0.0.1:18769", "root": 1,
        "frames": ["01.png"],
    }


def imported_run(detector, regions=1, snapshot=None):
    return {
        "detector": detector, "state": "imported",
        "snapshot_id": snapshot or f"{detector}-snapshot",
        "manager_version": 10 if detector == "person" else 11,
        "regions_in_version": regions, "regions": regions,
        "no_detections": regions == 0,
    }


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix="wdv3-resume-"))
        (self.work / "runs").mkdir()
        self.sources = [("01.png", self.work / "01.png")]
        self.rows = {"01.png": {"id": 7}}
        self.detectors = ["person", "face"]

    def tearDown(self):
        for path in sorted(self.work.rglob("*"), reverse=True):
            path.unlink(missing_ok=True) if path.is_file() else path.rmdir()
        self.work.rmdir()

    def plan(self, previous, manager, rerun_unknown=False):
        return resume_plan(
            previous, signature(), self.sources, self.detectors, self.work,
            manager, self.rows, rerun_unknown,
        )

    def test_without_previous_report_everything_runs(self):
        plan, _ = self.plan(None, FakeManager())
        self.assertEqual(
            [item["action"] for item in plan.values()], ["run", "run"]
        )

    def test_foreign_configuration_is_never_resumed(self):
        previous = {"route_signature": {"frames": ["other.png"]}, "frames": []}
        with self.assertRaises(RouteError) as caught:
            self.plan(previous, FakeManager())
        self.assertIn("другой конфигурации", str(caught.exception))

    def test_verified_import_is_skipped(self):
        previous = {
            "route_signature": signature(),
            "frames": [{"frame": "01.png", "runs": [
                imported_run("person"), imported_run("face", regions=0),
            ]}],
        }
        manager = FakeManager(versions={
            10: {"record": {"snapshot_id": "person-snapshot"}, "regions": {"a": {}}},
            11: {"record": {"snapshot_id": "face-snapshot"}, "regions": {}},
        })
        plan, notes = self.plan(previous, manager)
        self.assertEqual(
            [plan[("01.png", key)]["action"] for key in self.detectors],
            ["skip", "skip"],
        )
        self.assertTrue(any("пропуск" in note for note in notes))

    def test_broken_import_stops_without_resubmission(self):
        previous = {
            "route_signature": signature(),
            "frames": [{"frame": "01.png", "runs": [imported_run("person")]}],
        }
        manager = FakeManager(versions={
            10: {"record": {"snapshot_id": "changed"}, "regions": {}},
        })
        with self.assertRaises(RouteError) as caught:
            self.plan(previous, manager)
        self.assertIn("не прошёл сверку", str(caught.exception))

    def test_measured_run_finishes_from_saved_detail(self):
        detail = self.work / "runs" / "01-person.detail.json"
        detail.write_text("{}", encoding="utf8")
        previous = {
            "route_signature": signature(),
            "frames": [{"frame": "01.png", "runs": [{
                "detector": "person", "state": "measured",
                "detail": "runs/01-person.detail.json",
            }]}],
        }
        plan, notes = self.plan(previous, FakeManager())
        self.assertEqual(plan[("01.png", "person")]["action"], "finish")
        self.assertEqual(plan[("01.png", "face")]["action"], "run")

    def test_lost_detail_and_unknown_submission_need_explicit_rerun(self):
        previous = {
            "route_signature": signature(),
            "frames": [{"frame": "01.png", "runs": [
                {"detector": "person", "state": "measured",
                 "detail": "runs/missing.detail.json"},
                {"detector": "face", "state": "submitted",
                 "prompt_id": "abc"},
            ]}],
        }
        plan, _ = self.plan(previous, FakeManager())
        self.assertEqual(
            [plan[("01.png", key)]["action"] for key in self.detectors],
            ["forbidden", "forbidden"],
        )
        plan, _ = self.plan(previous, FakeManager(), rerun_unknown=True)
        self.assertEqual(
            [plan[("01.png", key)]["action"] for key in self.detectors],
            ["run", "run"],
        )


class DetectorBranchTests(unittest.TestCase):
    def runs(self, person_regions, face_regions):
        return [
            dict(imported_run("person", regions=person_regions),
                 manager_version=10),
            dict(imported_run("face", regions=face_regions),
                 manager_version=11),
        ]

    def test_base_is_the_run_with_most_regions(self):
        branch = detector_branch(self.runs(2, 0), ["person", "face"])
        self.assertEqual(branch["versions"], {"person": 10, "face": 11})
        self.assertEqual(branch["base"], 10)
        self.assertEqual(branch["base_detector"], "person")
        self.assertEqual(branch["no_detections"], {"person": False, "face": True})
        self.assertEqual(branch["base_rule"], BASE_RULE)

    def test_tie_keeps_detector_order(self):
        branch = detector_branch(self.runs(1, 1), ["person", "face"])
        self.assertEqual(branch["base"], 10)
        flipped = detector_branch(self.runs(1, 1), ["face", "person"])
        self.assertEqual(flipped["base"], 11)

    def test_face_can_be_the_base(self):
        branch = detector_branch(self.runs(0, 3), ["person", "face"])
        self.assertEqual(branch["base"], 11)

    def test_no_imports_means_no_branch(self):
        self.assertIsNone(detector_branch([], ["person", "face"]))


if __name__ == "__main__":
    unittest.main()

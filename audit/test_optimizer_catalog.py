"""Read-only catalog, search, model-card and diagnostics tests."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from manager import optimizer_catalog as catalog


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def _workflow(name):
    path = EXAMPLES / f"comfyui_wdv3_{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, content="test"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _write_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _make_install(root, *, include_person_m=True, include_sam_tokenizer=True):
    _write(root / "models/taggers/wd-vit-tagger-v3/config.json")
    _write(root / "models/taggers/wd-vit-tagger-v3/selected_tags.csv")
    _write(root / "models/taggers/wd-vit-tagger-v3/model.safetensors")
    _write(root / "models/taggers/animetimm/caformer_b36.dbv4-full/config.json")
    _write(root / "models/taggers/animetimm/caformer_b36.dbv4-full/preprocess.json")
    _write(root / "models/taggers/animetimm/caformer_b36.dbv4-full/selected_tags.csv")
    _write(root / "models/taggers/animetimm/caformer_b36.dbv4-full/model.safetensors")
    _write(root / "models/yolo/face_yolov9c.pt")
    _write(root / "models/yolo/person_yolov8s-seg.pt")
    if include_person_m:
        _write(root / "models/yolo/person_yolov8m-seg.pt")
    _write(root / "models/sam3/config.json")
    _write(root / "models/sam3/model.safetensors")
    _write(root / "models/sam3/processor_config.json")
    if include_sam_tokenizer:
        _write(root / "models/sam3/tokenizer.json")
    _write(root / "models/sam3/vocab.json")
    _write(root / "models/sam3/merges.txt")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ExampleCatalogTests(unittest.TestCase):
    def test_all_five_examples_are_complete_and_pinned(self):
        report = catalog.verify_examples()
        self.assertTrue(report["ok"])
        self.assertEqual(
            [row["id"] for row in report["examples"]],
            ["pipeline_yolo", "multi_yolo", "multi_sam", "evidence",
             "tag_rule_preset"],
        )
        for row in report["examples"]:
            self.assertTrue(row["exists"])
            self.assertTrue(row["matches"])
            loaded = catalog.load_example(row["id"])
            self.assertTrue(loaded["hash_ok"])
            self.assertEqual(loaded["sha256"], row["pinned_sha256"])
            self.assertTrue(loaded["title"])
            self.assertTrue(loaded["purpose"])
            self.assertGreaterEqual(len(loaded["branches"]), 3)
            self.assertTrue(loaded["editable"])
            self.assertTrue(loaded["constraints"])
            self.assertTrue(loaded["dependencies"])
            parsing = loaded["result_parsing"]
            for key in ("outputs", "example", "fields", "preview"):
                self.assertIn(key, parsing)
                self.assertTrue(parsing[key])
            graph = loaded["graph"]
            self.assertTrue(graph["format_ok"])
            self.assertEqual(graph["diagnostics"], [])
            self.assertEqual(graph["version"], 0.4)
            self.assertTrue(graph["nodes"])
            self.assertTrue(graph["links"])
            self.assertEqual(len(graph["links"]),
                             len(_workflow(row["id"])["links"]))

    def test_links_branches_and_parameters_are_explained(self):
        pipeline = catalog.load_example("pipeline_yolo")
        nodes = pipeline["graph"]["nodes"]
        self.assertEqual(nodes["7"]["type"], "WDV3YOLODetector")
        self.assertEqual(nodes["7"]["widgets"]["model"],
                         "person_yolov8m-seg.pt")
        self.assertEqual(nodes["7"]["widgets"]["source_name"], "person")
        self.assertEqual(nodes["7"]["widgets"]["classes"], "0")
        self.assertEqual(nodes["2"]["widgets"]["model"], "vit")
        self.assertEqual(nodes["3"]["widgets"]["general_threshold"], 0.35)
        edges = {(row["from_node"], row["to_node"], row["type"])
                 for row in pipeline["graph"]["links"]}
        self.assertIn((6, 7, "WDV3_RULES"), edges)
        self.assertIn((7, 4, "WDV3_DETECTORS"), edges)
        self.assertIn((4, 5, "STRING"), edges)
        for branch in pipeline["branches"]:
            self.assertTrue(branch["name"])
            self.assertTrue(branch["description"])
            for node_id in branch["nodes"]:
                self.assertIn(str(node_id), nodes)

        multi_yolo = catalog.load_example("multi_yolo")
        multi_yolo_edges = {(r["from_node"], r["to_node"], r["type"])
                            for r in multi_yolo["graph"]["links"]}
        self.assertIn((12, 10, "WDV3_DETECTORS"), multi_yolo_edges)
        self.assertIn((14, 10, "WDV3_DETECTORS"), multi_yolo_edges)
        self.assertEqual(
            multi_yolo["graph"]["nodes"]["14"]["widgets"]["model"],
            "face_yolov9c.pt")

        multi_sam = catalog.load_example("multi_sam")
        sam_nodes = [node for node in multi_sam["graph"]["nodes"].values()
                     if node["type"] == "WDV3SAMSource"]
        self.assertEqual({node["widgets"]["source_name"] for node in sam_nodes},
                         {"person_detail", "person_context", "cup"})
        self.assertEqual(multi_sam["graph"]["nodes"]["14"]["widgets"]["view_mode"],
                         "bbox")
        self.assertEqual(multi_sam["graph"]["nodes"]["14"]["widgets"]["padding_px"],
                         32)

        evidence = catalog.load_example("evidence")
        self.assertIn(
            (7, 25, "WDV3_DETECTORS"),
            {(r["from_node"], r["to_node"], r["type"])
             for r in evidence["graph"]["links"]})
        self.assertEqual(
            evidence["graph"]["nodes"]["24"]["widgets"]["add_to_regions"],
            "face")
        self.assertEqual(
            evidence["graph"]["nodes"]["23"]["widgets"]["output_directory"],
            "output/wdv3")

        preset = catalog.load_example("tag_rule_preset")
        rule = preset["graph"]["nodes"]["1"]["widgets"]
        self.assertEqual(rule["rule_id"], "face-copy")
        self.assertEqual(rule["tag_regex"], ".*_eyes")
        self.assertEqual(rule["action"], "copy")
        self.assertEqual(preset["graph"]["nodes"]["8"]["widgets"]["padding_unit"],
                         "px")
        self.assertEqual(
            preset["graph"]["nodes"]["3"]["widgets"]["preset"],
            "Example: custom_rule_demo")

    def test_goal_search_bow_and_ribbon(self):
        for goal in ("bow", "ribbon", "ленты"):
            result = catalog.search_catalog(goal)
            example_ids = [row["id"] for row in result["examples"]]
            for expected in ("pipeline_yolo", "multi_yolo", "multi_sam",
                             "evidence"):
                self.assertIn(expected, example_ids, goal)
            self.assertIn("multi_sam", result["route_summary"]["sam_examples"])
            self.assertIn("pipeline_yolo",
                          result["route_summary"]["yolo_examples"])
            self.assertIn("multi_sam",
                          result["route_summary"]["crop_change_examples"])
            self.assertIn("evidence",
                          result["route_summary"]["filter_examples"])
            for row in result["examples"]:
                self.assertTrue(row["match"]["matched_terms"])
                self.assertTrue(row["result_parsing"]["example"])
            model_ids = {row["id"] for row in result["models"]}
            self.assertIn("sam3.1-unsloth", model_ids)
            self.assertIn("civitai-head-accessories-99coins", model_ids)
            self.assertIn("civitai-jewelry-detector-leopard9", model_ids)
            self.assertIn("fashionpedia-yolo8-recipe", model_ids)
            self.assertIn("sam3.1-unsloth",
                          result["detector_options"]["sam"])
            self.assertTrue(result["research"])
            gaps = result["missing_capabilities"]
            self.assertEqual(len(gaps), 1)
            self.assertEqual(gaps[0]["id"],
                             "specialized_anime_bow_ribbon_yolo")
            self.assertFalse(gaps[0]["available"])
            self.assertFalse(gaps[0]["auto_install"])
            self.assertIn("pipeline_yolo", gaps[0]["yolo_example_ids"])

    def test_goal_search_routes_specific_goals(self):
        filters = catalog.search_catalog("filters")
        self.assertEqual([row["id"] for row in filters["examples"]],
                         ["evidence", "tag_rule_preset"])
        padding = catalog.search_catalog("padding")
        self.assertEqual([row["id"] for row in padding["examples"]],
                         ["multi_sam"])
        preset = catalog.search_catalog("preset")
        self.assertIn("tag_rule_preset",
                      [row["id"] for row in preset["examples"]])
        person = catalog.search_catalog("person")
        self.assertIn("yolo-person-yolov8m-seg",
                      [row["id"] for row in person["models"]])
        sam = catalog.search_catalog("sam")
        self.assertIn("multi_sam", [row["id"] for row in sam["examples"]])
        self.assertIn("sam3.1-unsloth",
                      [row["id"] for row in sam["models"]])
        empty = catalog.search_catalog("несуществующая-цель-xyz")
        self.assertEqual(empty["examples"], [])
        self.assertEqual(empty["models"], [])
        self.assertEqual(empty["missing_capabilities"], [])

    def test_search_validation_and_summary(self):
        with self.assertRaises(catalog.CatalogError):
            catalog.search_catalog("   ")
        with self.assertRaises(catalog.UnknownExampleError):
            catalog.load_example("missing_example")
        summary = catalog.catalog_summary()
        self.assertTrue(summary["examples_ok"])
        self.assertEqual(len(summary["example_ids"]), 5)
        self.assertTrue(summary["model_counts"])
        self.assertIn("ready_models", summary)
        self.assertTrue(summary["roots"])


class ImmutabilityTests(unittest.TestCase):
    def test_originals_are_not_modified_by_catalog_operations(self):
        paths = sorted(EXAMPLES.glob("comfyui_wdv3_*.json"))
        before = {path.name: _sha(path) for path in paths}
        catalog.verify_examples()
        for example_id in ("pipeline_yolo", "multi_yolo", "multi_sam",
                           "evidence", "tag_rule_preset"):
            catalog.load_example(example_id)
            catalog.diagnose_compatibility(example_id=example_id)
            catalog.search_catalog(example_id)
        catalog.diagnose_compatibility(
            {"version": 0.4, "nodes": [{"id": 1, "type": "Unknown"}],
             "links": []})
        after = {path.name: _sha(path) for path in paths}
        self.assertEqual(before, after)
        self.assertEqual(before["comfyui_wdv3_pipeline_yolo.json"],
                         catalog._EXAMPLE_DEFINITIONS["pipeline_yolo"]["sha256"])

    def test_pinned_hash_mismatch_blocks_loading(self):
        original = catalog._EXAMPLE_DEFINITIONS["pipeline_yolo"]
        patched = {**original, "sha256": "0" * 64}
        with mock.patch.dict(catalog._EXAMPLE_DEFINITIONS,
                             {"pipeline_yolo": patched}):
            with self.assertRaises(catalog.HashMismatchError):
                catalog.load_example("pipeline_yolo")
            with self.assertRaises(catalog.HashMismatchError):
                catalog.list_examples(verify_hash=True)
            self.assertFalse(catalog.example_integrity("pipeline_yolo")["matches"])

    def test_changed_copy_reports_hash_mismatch(self):
        raw = _workflow("pipeline_yolo")
        raw["extra"] = {"mutated": True}
        with tempfile.TemporaryDirectory() as tmp:
            copy_path = _write(Path(tmp) / "comfyui_wdv3_pipeline_yolo.json",
                               json.dumps(raw))
            result = catalog.diagnose_compatibility(copy_path)
            self.assertFalse(result["ok"])
            self.assertTrue(result["blocked"])
            self.assertFalse(result["hash_ok"])
            codes = [row["code"] for row in result["errors"]]
            self.assertIn("example_hash_mismatch", codes)
            self.assertEqual(result["example_id"], "pipeline_yolo")


class DiagnosticsTests(unittest.TestCase):
    def test_pipeline_yolo_missing_model_blocks_without_substitution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_install(root, include_person_m=False)
            workflow = _workflow("pipeline_yolo")
            snapshot = deepcopy(workflow)
            result = catalog.diagnose_compatibility(snapshot, roots=[root])
            self.assertEqual(workflow, snapshot)  # input not mutated
            self.assertFalse(result["ok"])
            self.assertTrue(result["blocked"])
            missing = [row for row in result["errors"]
                       if row["code"] == "missing_model"]
            self.assertEqual(len(missing), 1)
            diag = missing[0]
            self.assertEqual(diag["node_id"], 7)
            self.assertEqual(diag["card_id"], "yolo-person-yolov8m-seg")
            self.assertEqual(diag["state"], "discovered")
            self.assertFalse(diag["auto_substituted"])
            self.assertIn("person_yolov8m-seg.pt",
                          diag["missing_requirements"])
            suggestion_ids = [row["id"] for row in diag["suggestions"]]
            self.assertIn("yolo-person-yolov8s-seg", suggestion_ids)
            self.assertEqual(result["auto_substitutions"], [])
            yolo_model = next(row for row in result["models"]
                              if row["node_id"] == 7)
            self.assertEqual(yolo_model["model"], "person_yolov8m-seg.pt")
            self.assertFalse(yolo_model["ready"])

    def test_local_examples_without_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_install(root, include_person_m=True)
            result = catalog.diagnose_compatibility(
                example_id="pipeline_yolo", roots=[root])
            self.assertTrue(result["ok"], result["errors"])
            self.assertFalse(result["blocked"])
            self.assertEqual(result["example_id"], "pipeline_yolo")
            self.assertTrue(result["hash_ok"])
            self.assertEqual(result["auto_substitutions"], [])
            warnings = [row["code"] for row in result["warnings"]]
            self.assertIn("model_not_verified", warnings)

            multi = catalog.diagnose_compatibility(
                example_id="multi_sam", roots=[root])
            self.assertTrue(multi["ok"], multi["errors"])
            self.assertFalse(multi["blocked"])

            preset = catalog.diagnose_compatibility(
                example_id="tag_rule_preset", roots=[root])
            self.assertTrue(preset["ok"], preset["errors"])
            self.assertEqual(preset["warnings"], [])
            self.assertEqual(preset["models"], [])

    def test_incomplete_sam_install_blocks_multi_sam(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_install(root, include_sam_tokenizer=False)
            (root / "models/sam3/merges.txt").unlink()
            sam = catalog.get_model_card("sam3.1-unsloth", roots=[root])
            self.assertEqual(sam["state"], "incomplete")
            self.assertFalse(sam["ready"])
            self.assertTrue(any("tokenizer.json" in item
                                for item in sam["missing_requirements"]))
            result = catalog.diagnose_compatibility(
                example_id="multi_sam", roots=[root])
            self.assertTrue(result["blocked"])
            diag = next(row for row in result["errors"]
                        if row["code"] == "missing_model")
            self.assertEqual(diag["node_id"], 8)
            self.assertEqual(diag["card_id"], "sam3.1-unsloth")
            self.assertEqual(diag["state"], "incomplete")
            self.assertFalse(diag["auto_substituted"])

    def test_unknown_node_blocks(self):
        raw = _workflow("pipeline_yolo")
        target = next(node for node in raw["nodes"]
                      if node["type"] == "WDV3YOLODetector")
        target["type"] = "ArbitraryPythonNode"
        result = catalog.diagnose_compatibility(raw)
        self.assertTrue(result["blocked"])
        diag = next(row for row in result["errors"]
                    if row["code"] == "unknown_node")
        self.assertEqual(diag["operation"], "ArbitraryPythonNode")
        self.assertEqual(diag["node_id"], target["id"])

    def test_unsupported_version_and_layout_block(self):
        raw = _workflow("pipeline_yolo")
        old = deepcopy(raw)
        old["version"] = 0.3
        result = catalog.diagnose_compatibility(old)
        self.assertTrue(result["blocked"])
        self.assertIn("unsupported_workflow_version",
                      [row["code"] for row in result["errors"]])

        broken = deepcopy(raw)
        del broken["links"]
        result = catalog.diagnose_compatibility(broken)
        self.assertTrue(result["blocked"])
        self.assertIn("unsupported_layout",
                      [row["code"] for row in result["errors"]])

        widgets = deepcopy(raw)
        node = next(node for node in widgets["nodes"]
                    if node["type"] == "WDV3Options")
        node["widgets_values"].append("extra")
        result = catalog.diagnose_compatibility(widgets)
        self.assertTrue(result["blocked"])
        self.assertIn("unsupported_node_layout",
                      [row["code"] for row in result["errors"]])

    def test_link_problems_and_duplicate_sources_block(self):
        raw = _workflow("pipeline_yolo")
        wrong_type = deepcopy(raw)
        image_link = next(row for row in wrong_type["links"]
                          if row[5] == "IMAGE")
        image_link[5] = "WDV3_MODEL"
        result = catalog.diagnose_compatibility(wrong_type)
        self.assertTrue(result["blocked"])
        self.assertIn("type_mismatch",
                      [row["code"] for row in result["errors"]])

        dangling = deepcopy(raw)
        dangling["links"].append([999, 999, 0, 4, 0, "IMAGE"])
        result = catalog.diagnose_compatibility(dangling)
        self.assertTrue(result["blocked"])
        self.assertIn("dangling_link",
                      [row["code"] for row in result["errors"]])

        multi = _workflow("multi_sam")
        nodes = {node["id"]: node for node in multi["nodes"]}
        nodes[14]["widgets_values"][0] = "person_detail"
        result = catalog.diagnose_compatibility(multi)
        self.assertTrue(result["blocked"])
        self.assertIn("duplicate_source_name",
                      [row["code"] for row in result["errors"]])

    def test_missing_preset_and_saved_preset(self):
        raw = _workflow("tag_rule_preset")
        missing = deepcopy(raw)
        node = next(node for node in missing["nodes"]
                    if node["type"] == "WDV3LoadConfig")
        node["widgets_values"][0] = "Example: definitely_missing"
        result = catalog.diagnose_compatibility(missing)
        self.assertTrue(result["blocked"])
        self.assertIn("missing_dependency_file",
                      [row["code"] for row in result["errors"]])

        saved = deepcopy(raw)
        node = next(node for node in saved["nodes"]
                    if node["type"] == "WDV3LoadConfig")
        node["widgets_values"][0] = "Saved: user_preset"
        result = catalog.diagnose_compatibility(saved)
        self.assertTrue(result["ok"], result["errors"])
        self.assertIn("unverified_preset",
                      [row["code"] for row in result["warnings"]])

    def test_verification_mismatch_blocks_and_match_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_install(root, include_person_m=True)
            weight = root / "models/yolo/person_yolov8m-seg.pt"
            digest = _sha(weight)
            good = {"yolo-person-yolov8m-seg": {
                "weights_sha256": digest,
                "classes": [0],
                "compatibility": True,
                "cost": {"measured_seconds": 0.1},
            }}
            result = catalog.diagnose_compatibility(
                example_id="pipeline_yolo", roots=[root], verification=good)
            self.assertTrue(result["ok"], result["errors"])
            status = catalog.get_model_card("yolo-person-yolov8m-seg",
                                            roots=[root],
                                            verification=good)
            self.assertEqual(status["state"], "verified")
            self.assertTrue(status["verified"])
            self.assertTrue(status["ready"])
            self.assertEqual(status["unknowns"], [])

            bad = {"yolo-person-yolov8m-seg": {
                "weights_sha256": "0" * 64}, }
            status = catalog.get_model_card("yolo-person-yolov8m-seg",
                                            roots=[root], verification=bad)
            self.assertEqual(status["state"], "installed")
            self.assertFalse(status["verified"])
            self.assertFalse(status["ready"])
            self.assertEqual(status["verification"]["state"], "mismatch")
            result = catalog.diagnose_compatibility(
                example_id="pipeline_yolo", roots=[root], verification=bad)
            self.assertTrue(result["blocked"])
            self.assertIn("model_verification_failed",
                          [row["code"] for row in result["errors"]])

    def test_example_path_not_found_returns_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = catalog.diagnose_compatibility(
                Path(tmp) / "missing_snapshot.json")
            self.assertTrue(result["blocked"])
            self.assertIn("snapshot_not_found",
                          [row["code"] for row in result["errors"]])
        with self.assertRaises(catalog.CatalogError):
            catalog.diagnose_compatibility()


class ModelCardTests(unittest.TestCase):
    def test_cards_have_provenance_license_version_and_limits(self):
        cards = catalog.list_model_cards()
        ids = [card["id"] for card in cards]
        for expected in ("wd-vit-tagger-v3", "wd-eva02-large-tagger-v3",
                         "caformer-b36-dbv4-full",
                         "convnextv2-huge-dbv4-full", "yolo-face-yolov9c",
                         "yolo-person-yolov8s-seg",
                         "yolo-person-yolov8m-seg",
                         "yolo-yolov8x6-animeface", "sam3.1-unsloth",
                         "sam3.1-facebook",
                         "civitai-head-accessories-99coins",
                         "civitai-jewelry-detector-leopard9",
                         "grounding-dino-base",
                         "owlv2-base-patch16-ensemble",
                         "fashionpedia-yolo8-recipe"):
            self.assertIn(expected, ids)
        for card in cards:
            for field in ("id", "kind", "name", "title", "url", "license",
                          "version", "provenance", "capabilities",
                          "search_terms", "anime_suitability", "limitations",
                          "integration", "state", "ready", "verification",
                          "unknowns"):
                self.assertIn(field, card, card["id"])
            self.assertTrue(card["url"].startswith("https://"))
            self.assertTrue(card["limitations"])
            self.assertIn("weights_sha256", card["unknowns"])
        by_id = {card["id"]: card for card in cards}
        sam = by_id["sam3.1-unsloth"]
        self.assertIn("sam-license", sam["license"])
        self.assertIn("bow", sam["detects"])
        self.assertIn("ribbon", sam["detects"])
        fashion = by_id["fashionpedia-yolo8-recipe"]
        self.assertFalse(fashion["usable_for_wdv3"])
        self.assertTrue(any("Веса не опубликованы" in text
                            for text in fashion["limitations"]))
        head = by_id["civitai-head-accessories-99coins"]
        self.assertTrue(any("ZIP" in text for text in head["limitations"]))
        self.assertTrue(any("Ribbons" in text or "ribbon" in text
                            for text in head["limitations"]))
        jewelry = by_id["civitai-jewelry-detector-leopard9"]
        self.assertTrue(any("Alpha" in text for text in jewelry["limitations"]))
        notes = catalog.research_notes()
        self.assertTrue(notes[0]["no_weights_downloaded"])
        self.assertEqual(notes[0]["topic"], "bow_ribbon_accessory_detectors")
        self.assertTrue(notes[0]["sources"])
        self.assertIn("bow", notes[0]["finding"])

    def test_statuses_complete_incomplete_and_discovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = catalog.get_model_card("yolo-person-yolov8m-seg",
                                             roots=[root])
            self.assertEqual(missing["state"], "discovered")
            self.assertTrue(missing["discovered"])
            self.assertFalse(missing["installed"])
            self.assertFalse(missing["verified"])
            self.assertFalse(missing["ready"])
            self.assertIn("person_yolov8m-seg.pt",
                          missing["missing_requirements"])
            self.assertEqual(missing["verification"]["state"],
                             "not_installed")

            _make_install(root)
            complete = catalog.get_model_card("yolo-person-yolov8m-seg",
                                              roots=[root])
            self.assertEqual(complete["state"], "installed")
            self.assertTrue(complete["discovered"])
            self.assertTrue(complete["installed"])
            self.assertFalse(complete["verified"])
            self.assertTrue(complete["ready"])
            self.assertEqual(complete["verification"]["state"], "unverified")
            self.assertEqual(complete["location"],
                             str(root / "models/yolo"))
            self.assertIn("weights_sha256", complete["unknowns"])

            wd = catalog.get_model_card("wd-vit-tagger-v3", roots=[root])
            self.assertEqual(wd["state"], "installed")
            self.assertTrue(wd["ready"])
            anim = catalog.get_model_card("caformer-b36-dbv4-full",
                                          roots=[root])
            self.assertEqual(anim["state"], "installed")

            sam = catalog.get_model_card("sam3.1-unsloth", roots=[root])
            self.assertEqual(sam["state"], "installed")
            (root / "models/sam3/tokenizer.json").unlink()
            sam = catalog.get_model_card("sam3.1-unsloth", roots=[root])
            self.assertEqual(sam["state"], "installed",
                             "vocab.json + merges.txt is an accepted tokenizer")
            (root / "models/sam3/merges.txt").unlink()
            sam = catalog.get_model_card("sam3.1-unsloth", roots=[root])
            self.assertEqual(sam["state"], "incomplete")
            self.assertFalse(sam["ready"])
            self.assertEqual(len(sam["partial_locations"]), 1)
            self.assertTrue(sam["partial_locations"][0]["missing_requirements"])
            self.assertIn("config.json", sam["present_files"])

            _write(root / "models/taggers/wd-vit-tagger-v3/config.json")
            (root / "models/taggers/wd-vit-tagger-v3/selected_tags.csv").unlink()
            (root / "models/taggers/wd-vit-tagger-v3/model.safetensors").unlink()
            wd = catalog.get_model_card("wd-vit-tagger-v3", roots=[root])
            self.assertEqual(wd["state"], "incomplete")
            self.assertFalse(wd["ready"])
            self.assertIn("config.json", wd["present_files"])
            self.assertTrue(any("selected_tags.csv" in item
                                for item in wd["missing_requirements"]))

            external = catalog.get_model_card(
                "civitai-head-accessories-99coins", roots=[root])
            self.assertEqual(external["state"], "discovered")
            self.assertFalse(external["local_install_expected"])
            self.assertEqual(external["verification"]["state"],
                             "not_applicable")

    def test_verified_manifest_from_file_and_unknown_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "install"
            _make_install(root)
            weight = root / "models/taggers/wd-vit-tagger-v3/model.safetensors"
            manifest = {
                "models": {
                    "SmilingWolf/wd-vit-tagger-v3": {
                        "files": {"model.safetensors": _sha(weight)},
                        "classes": "selected_tags.csv",
                        "compatibility": True,
                        "cost": {"cold_seconds": 1.2},
                    }
                }
            }
            manifest_path = _write(Path(tmp) / "verification.json",
                                   json.dumps(manifest))
            card = catalog.get_model_card("wd-vit-tagger-v3", roots=[root],
                                          verification=manifest_path)
            self.assertEqual(card["state"], "verified")
            self.assertTrue(card["verified"])
            self.assertTrue(card["ready"])
            self.assertEqual(card["verification"]["state"], "verified")
            self.assertEqual(card["unknowns"], [])
            self.assertEqual(
                card["verification"]["classes_or_prompts"],
                "selected_tags.csv")

            with self.assertRaises(FileNotFoundError):
                catalog.get_model_card("wd-vit-tagger-v3", roots=[root],
                                       verification=Path(tmp) / "nope.json")
            with self.assertRaises(KeyError):
                catalog.get_model_card("no-such-model")
            with self.assertRaises(KeyError):
                catalog.model_status("no-such-model")

    def test_incomplete_with_manifest_stays_not_installed_and_cards_are_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "models/taggers/wd-vit-tagger-v3/config.json")
            manifest = {"wd-vit-tagger-v3": {"weights_sha256": "0" * 64}}
            card = catalog.get_model_card("wd-vit-tagger-v3", roots=[root],
                                          verification=manifest)
            self.assertEqual(card["state"], "incomplete")
            self.assertEqual(card["verification"]["state"], "not_installed")
            first = catalog.get_model_card("vit", roots=[root])
            self.assertEqual(first["id"], "wd-vit-tagger-v3")
            first["limitations"].append("mutated")
            first["required"].append(["fake"])
            second = catalog.get_model_card("vit", roots=[root])
            self.assertNotIn("mutated", second["limitations"])
            self.assertNotIn(["fake"], second["required"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_install(root, include_person_m=True)
            empty_manifest = {"wd-vit-tagger-v3": {}}
            card = catalog.get_model_card("wd-vit-tagger-v3", roots=[root],
                                          verification=empty_manifest)
            self.assertEqual(card["state"], "installed")
            self.assertEqual(card["verification"]["state"], "unverified")

    def test_search_reports_statuses_on_synthetic_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_install(root)
            result = catalog.search_catalog("bow", roots=[root])
            by_id = {row["id"]: row for row in result["models"]}
            self.assertEqual(by_id["sam3.1-unsloth"]["state"], "installed")
            self.assertTrue(by_id["sam3.1-unsloth"]["ready"])
            self.assertEqual(by_id["civitai-head-accessories-99coins"]["state"],
                             "discovered")
            self.assertFalse(by_id["civitai-head-accessories-99coins"]["ready"])

    def test_comfyui_root_layout_is_checked_together_with_project_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            project = base / "project"
            comfy = base / "ComfyUI"
            _make_install(project, include_person_m=False)
            _write(comfy / "models/wdv3/yolo/person_yolov8m-seg.pt")

            missing = catalog.get_model_card("yolo-person-yolov8m-seg",
                                             roots=[project])
            self.assertEqual(missing["state"], "discovered")
            blocked = catalog.diagnose_compatibility(
                example_id="pipeline_yolo", roots=[project])
            self.assertTrue(blocked["blocked"])

            resolved = catalog.get_model_card(
                "yolo-person-yolov8m-seg", roots=[project],
                comfyui_root=comfy)
            self.assertEqual(resolved["state"], "installed")
            self.assertTrue(resolved["ready"])
            self.assertEqual(resolved["location"],
                             str(comfy / "models/wdv3/yolo"))
            self.assertEqual(resolved["location_relative"], "models/wdv3/yolo")
            self.assertIn(str(comfy), resolved["roots"])
            self.assertIn(str(project), resolved["roots"])

            result = catalog.diagnose_compatibility(
                example_id="pipeline_yolo", roots=[project],
                comfyui_root=comfy)
            self.assertTrue(result["ok"], result["errors"])
            yolo = next(row for row in result["models"] if row["node_id"] == 7)
            self.assertTrue(yolo["ready"])
            self.assertEqual(yolo["location"],
                             str(comfy / "models/wdv3/yolo"))

            roots = catalog.resolve_roots([project], comfy)
            self.assertEqual([str(path) for path in roots],
                             [str(project), str(comfy)])
            self.assertEqual(
                [str(path) for path in catalog.resolve_roots(
                    None, comfy)],
                [str(catalog.ROOT), str(comfy)])
            self.assertEqual(
                [str(path) for path in catalog.resolve_roots(
                    [project], [comfy])],
                [str(project), str(comfy)])

            # An unsupported folder layout is not guessed silently.
            other = base / "OtherComfy"
            _write(other / "models/wdv3/person_yolov8m-seg.pt")
            unsupported = catalog.get_model_card(
                "yolo-person-yolov8m-seg", roots=[project],
                comfyui_root=other)
            self.assertEqual(unsupported["state"], "discovered")
            self.assertFalse(unsupported["ready"])
            self.assertIn(str(other / "models/wdv3/yolo"),
                          unsupported["expected_locations"])

    def test_module_uses_only_stdlib_and_no_network(self):
        source = (ROOT / "manager/optimizer_catalog.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertLessEqual(
            imported, {"__future__", "copy", "hashlib", "json", "pathlib", "re"})
        self.assertNotIn("huggingface_hub", source)
        self.assertNotIn("requests", imported)
        self.assertNotIn("torch", imported)


if __name__ == "__main__":
    unittest.main()

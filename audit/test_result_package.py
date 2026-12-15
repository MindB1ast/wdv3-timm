"""Contract tests with tiny in-memory images; no detector or model required."""
from base64 import b64encode
from io import BytesIO
import json
import unittest

import numpy as np
from PIL import Image

from Scripts.evidence import Bundle
from Scripts.result_package import ResultPackage
from Scripts.tag_postprocessing import apply_chain


def png(size, points, mode="L"):
    with Image.new(mode, size) as image, BytesIO() as data:
        for x, y in points:
            image.putpixel((x, y), 255 if mode == "L" else (255, 0, 0))
        image.save(data, format="PNG")
        return b64encode(data.getvalue()).decode("ascii")


def frame():
    return {"image_size": [4, 3], "image_png": png((4, 3), [(0, 0)], "RGB"),
            "image_id": "original", "image_path": "same.png",
            "dataset_relative_path": "a/same.png", "settings": {"threshold": .4},
            "full_image": {"general": {"portrait": .8}},
            "detectors": {
                "person": [{"region_id": 0, "region_uid": "p0", "bbox": [0, 0, 4, 3],
                            "general": {"person": .9}, "aggregate": {"general": {"hair": .7}},
                            "provenance": {"person": {"source": "WD"}},
                            "mask_png": png((4, 3), [(0, 0), (1, 0)])}],
                "face": [{"region_id": 0, "region_uid": "f0", "parent_region_uid": "p0",
                          "bbox": [1, 1, 3, 3], "general": {"hair": .7},
                          "raw_scores": {"general": {"hair": .7, "blue_hair": .1}},
                          "mask_png": png((2, 2), [(0, 0)]), "mask_coordinates": "bbox"}],
                "box": [{"region_id": 0, "bbox": [0, 0, 1, 1], "general": {"frame": .3}}]}}


class ResultPackageTests(unittest.TestCase):
    def test_changed_content_and_keys_cannot_reuse_snapshot(self):
        source = frame()
        source["detectors"]["box"][0]["region_uid"] = "other"
        for adapt in (ResultPackage.from_results, ResultPackage.from_results_json):
            package = adapt(source)
            self.assertEqual(ResultPackage.from_json(package.to_json()), package)
            for change in ("image_key", "policy_digest", "snapshot_id", "region_key",
                           "parent_key", "settings", "tags"):
                with self.subTest(adapter=adapt.__name__, change=change):
                    data = package.data()
                    image = data["images"][0]
                    parent, child, other = image["regions"]
                    if change == "tags":
                        child["local"]["general"]["hair"] = .1
                    elif change == "settings":
                        image["settings"]["threshold"] = .99
                    elif change == "parent_key":
                        child["parent_key"] = other["region_key"]
                    elif change == "region_key":
                        parent["region_key"] = child["parent_key"] = "0" * 64
                    else:
                        image[change] = "0" * 64
                    with self.assertRaisesRegex(ValueError, "identity mismatch"):
                        ResultPackage.from_json(json.dumps(data))

    def test_premerge_policy_survives_without_tag_changes(self):
        first, second = frame(), frame()
        second["dataset_relative_path"] = "b/same.png"
        original = Bundle.pack("tag_sets", {"frames": [first, second]})
        operations = [{"scope": "full"}, {"scope": "regions"}]
        processed = apply_chain(original, operations)
        data = processed.data()
        self.assertEqual(original.data()["frames"], data["frames"])

        def reopen(bundle):
            return ResultPackage.from_json(ResultPackage.from_results(bundle).to_json()).data()["images"]

        images = reopen(processed)
        for before, after in zip(reopen(original), images, strict=True):
            self.assertEqual(after["settings"]["postprocessing"], data["postprocessing"])
            self.assertEqual(before["image_key"], after["image_key"])
            for key in ("snapshot_id", "policy_digest"):
                self.assertNotEqual(before[key], after[key])
        for row in data["frames"]:
            row["settings"]["postprocessing"] = data["postprocessing"]
            row["merged_tags"] = {"general": {"portrait": .8}}
        merged = reopen(Bundle.pack("results", data))
        self.assertEqual([i["policy_digest"] for i in images], [i["policy_digest"] for i in merged])
        data["frames"][1]["settings"]["postprocessing"] = data["postprocessing"][::-1]
        with self.assertRaisesRegex(ValueError, "Conflicting postprocessing"):
            ResultPackage.from_results(data)

    def test_regions_merge_optional_and_predictions_preserved(self):
        image = ResultPackage.from_results(Bundle.pack("tag_sets", {"frames": [frame()]})).data()["images"][0]
        parent, child, box = image["regions"]
        self.assertEqual(len({r["region_key"] for r in (parent, child, box)}), 3)
        self.assertEqual(child["parent_key"], parent["region_key"])
        self.assertIsNone(image["merged"])
        self.assertEqual(parent["local"]["general"], {"person": .9})
        self.assertEqual(parent["local"]["provenance"]["person"]["source"], "WD")
        self.assertEqual(parent["aggregate"]["general"], {"hair": .7})
        self.assertEqual(child["local"]["raw_scores"]["general"]["blue_hair"], .1)

    def test_image_key_and_snapshot_version(self):
        base, same, other = frame(), frame(), frame()
        same["settings"]["threshold"] = .9
        other["dataset_relative_path"] = "b/same.png"
        one, two, three = ResultPackage.from_results([base, same, other]).data()["images"]
        self.assertEqual(one["image_key"], two["image_key"])
        self.assertNotEqual(one["snapshot_id"], two["snapshot_id"])
        self.assertNotEqual(one["image_key"], three["image_key"])
        anonymous = frame()
        for key in ("image_path", "dataset_relative_path", "image_id"):
            anonymous.pop(key)
        self.assertEqual(ResultPackage.from_results(anonymous).to_json(),
                         ResultPackage.from_results(anonymous).to_json())

    def test_roundtrip_masks_and_invalid_metadata(self):
        package = ResultPackage.from_results(Bundle.pack("results", {"frames": [frame()]}))
        reopened = ResultPackage.from_json(package.to_json())
        parent, child, box = reopened.data()["images"][0]["regions"]
        for region, expected in ((parent, {(0, 0), (1, 0)}), (child, {(1, 1)})):
            with Image.open(BytesIO(reopened.mask_png(0, region["region_key"]))) as mask:
                self.assertEqual(mask.size, (4, 3))
                actual = {(x, y) for y in range(3) for x in range(4) if mask.getpixel((x, y)) == 255}
                self.assertEqual(actual, expected)
        with self.assertRaisesRegex(ValueError, "No mask"):
            reopened.mask_png(0, box["region_key"])
        corrupted = reopened.data()
        corrupted["images"][0]["regions"][0]["mask"]["sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "checksum"):
            ResultPackage.from_json(json.dumps(corrupted))

    def test_incomplete_json_no_guessed_scores_or_assets(self):
        text = json.dumps({"image_id": "old", "image_size": [4, 3],
                           "regions": [{"source": "person", "region_id": 0, "bbox": [0, 0, 4, 3],
                                        "general": ["person"], "mask_asset": "external.png"}]})
        image = ResultPackage.from_results_json([text]).data()["images"][0]
        self.assertTrue(image["capabilities"]["tags_only_import"])
        self.assertFalse(image["capabilities"]["masks"])
        self.assertFalse(image["capabilities"]["raw_scores"])
        self.assertIsNone(image["regions"][0]["mask"])
        self.assertEqual(image["regions"][0]["local"]["general"], {"person": None})

    def test_invalid_source_data(self):
        bad = frame()
        bad["detectors"]["face"][0]["mask_coordinates"] = "original-image"
        with self.assertRaisesRegex(ValueError, "size"):
            ResultPackage.from_results(bad)
        bad = frame()
        bad["detectors"]["face"][0]["parent_region_uid"] = "missing"
        with self.assertRaisesRegex(ValueError, "parent"):
            ResultPackage.from_results(bad)
        bad = frame()
        bad["detectors"]["face"][0]["parent_region_uid"] = "f0"
        with self.assertRaisesRegex(ValueError, "cyclic"):
            ResultPackage.from_results(bad)
        bad = frame()
        bad["dataset_relative_path"] = "../unrelated"
        with self.assertRaisesRegex(ValueError, "dataset-relative"):
            ResultPackage.from_results(bad)

    def test_standalone_sam_preserves_geometry_and_mask_not_tags(self):
        mask = np.array([[0, 1], [1, 0]], dtype=bool)
        package = ResultPackage.from_sam_regions([{"digest": "rgb-digest", "size": [2, 2],
            "regions": {"sam": [{"bbox": [0, 0, 2, 2], "mask": mask, "segmentation_score": .6}]}}])
        image = package.data()["images"][0]
        self.assertEqual(image["regions"][0]["local"], {})
        self.assertEqual(image["regions"][0]["segmentation_score"], .6)
        self.assertEqual(image["image_digest"], "rgb-digest")
        self.assertTrue(image["capabilities"]["masks"])
        self.assertFalse(image["capabilities"]["image_pixels"])


if __name__ == "__main__":
    unittest.main()

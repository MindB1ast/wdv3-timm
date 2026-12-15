import json
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from audit.test_comfy_nodes import PACKAGE, runtime
from wdv3_comfy_test import comfy_processing as processing
from wdv3_comfy_test.comfy_export import save_result
from wdv3_comfy_test.Scripts import result_files as files
from wdv3_comfy_test.Scripts.result_package import ResultPackage
from audit.test_result_package import frame, png


class FileTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.out = self.root / "output"
        self.record = {"merged_tags": {"caption": "blue_eyes, smile"}}

    def save(self, **kwargs):
        return save_result([json.dumps(self.record)], self.out, "test", **kwargs)

    def test_independent_modes_preserve_manual_tags(self):
        txt, js = map(Path, self.save(tags=["manual, blue eyes"]))
        before = txt.read_bytes()
        with self.assertRaises(FileExistsError):
            self.save(save_settings=dict(txt_mode="overwrite"))
        self.assertEqual(txt.read_bytes(), before)
        self.record["detectors"] = {"new": []}
        report = []
        self.save(save_settings=dict(txt_mode="append", json_mode="overwrite"), report=report)
        self.assertEqual(txt.read_text(), "manual, blue eyes, smile")
        self.assertEqual(json.loads(js.read_bytes()), self.record)
        self.assertEqual([r["status"] for r in report], ["written", "written"])
        self.save(save_settings=dict(txt_mode="append", json_mode="skip"))
        self.assertEqual(txt.read_text(), "manual, blue eyes, smile")
        self.save(tags=["other"], save_settings=dict(txt_mode="skip", json_mode="skip"))
        self.assertEqual(txt.read_bytes(), before + b", smile")
        self.save(tags=["other"], overwrite=True)
        self.assertEqual(txt.read_text(), "other")

    def test_invalid_settings_no_io(self):
        for config in (dict(json_mode="append"), dict(package_mode="append"), dict(unknown=1),
                       dict(txt_mode="append", tag_separator=" ")):
            with self.assertRaises(ValueError):
                self.save(save_settings=config)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.save(save_settings={"txt_mode": "skip"}, overwrite=True)
        self.assertFalse(self.out.exists())

    def test_append_custom_format(self):
        txt = Path(self.save(tags=["manual | blue eyes | "])[0])
        self.save(tags=["blue_eyes | smile | smile"], save_settings=dict(
            txt_mode="append", tag_separator=" | ", json_mode="skip"))
        self.assertEqual(txt.read_text(), "manual | blue eyes | smile")

    def test_mixed_branches_are_rejected_before_writing(self):
        self.record["image_id"] = "another"
        with self.assertRaisesRegex(ValueError, "different images"):
            self.save(result_package=ResultPackage.from_results(frame()), save_settings=dict(save_package=True))
        self.assertFalse(self.out.exists())

    def test_external_change_between_plan_and_commit(self):
        self.save()
        plans = files.plan_files(self.out, "test", files.save_settings({"txt_mode": "append"}),
                                 txt=True, json=False)
        path = self.out / "test.txt"
        path.write_text("external")
        with self.assertRaises(FileExistsError):
            files.write_files(plans, "new", None)
        self.assertEqual(path.read_text(), "external")

    def test_move_overlapping_masks_and_failed_replacement(self):
        source = frame()
        source["detectors"]["person"][0]["mask_png"] = png((4, 3), [(1, 1), (2, 1)])
        package = ResultPackage.from_results(source)
        config = dict(save_package=True, include_crops=True, include_preview=True)
        self.save(save_settings=config, result_package=package)
        directory = self.out / "test.package"
        manifest = directory / "manifest.json"
        old = manifest.read_bytes()
        config.update(txt_mode="skip", json_mode="skip", package_mode="overwrite", include_crops=False)
        with patch.object(files.FilePlan, "write", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                self.save(save_settings=config, result_package=package)
        self.assertEqual(manifest.read_bytes(), old)
        moved = self.root / "moved"
        shutil.move(directory, moved)
        data = json.loads((moved / "manifest.json").read_bytes())
        for key in ("image", "preview"):
            with Image.open(moved / data[key]) as im:
                self.assertEqual(im.size, (4, 3))
        person, face, box = data["regions"]
        self.assertEqual(face["parent_key"], person["region_key"])
        self.assertEqual(face["local"]["general"], {"hair": .7})
        self.assertIsNone(box["mask"])
        for row, expected in ((person, 255), (face, 0)):
            with Image.open(moved / row["mask"]["path"]) as mask:
                self.assertEqual(mask.getpixel((1, 1)), 255)
                self.assertEqual(mask.getpixel((2, 1)), expected)
            self.assertTrue((moved / row["crop"]).is_file())
        with self.assertRaises(ValueError):
            files.plan_files(self.root, "../escape", config, txt=False, json=False)

    def test_folder_skip_still_computes(self):
        with Image.new("RGB", (8, 6), "white") as image:
            image.save(self.root / "one.png")
        source = processing.scan_folder(self.root, False, 0, 0)
        self.out.mkdir()
        txt = self.out / "one.png.txt"
        txt.write_text("manual")
        model = runtime()
        report = []
        tags, _ = processing.tag_folder(source, model, {}, save_txt=True, output_directory=self.out,
                                         save_settings={"txt_mode": "skip"}, report=report)
        self.assertTrue(model.model.batches)
        self.assertTrue(tags[0])
        self.assertEqual(report[0]["status"], "skipped")
        self.assertEqual(txt.read_text(), "manual")

    def test_folder_same_name_across_batches(self):
        for name in ("left", "right"):
            (self.root / name).mkdir()
            with Image.new("RGB", (8, 6), "white") as image:
                image.save(self.root / name / "one.png")
        images = []
        processing.tag_folder(processing.scan_folder(self.root, True, 0, 0), runtime(),
                              {"image_batch_size": 1}, output_directory=self.out,
                              save_settings={"save_package": True}, package_images=images)
        paths = sorted(self.out.glob("*/one.png.package/manifest.json"))
        self.assertEqual(len(paths), 2)
        self.assertEqual([json.loads(p.read_bytes())["snapshot_id"] for p in paths],
                         [im["snapshot_id"] for im in images])
        self.assertNotEqual(images[0]["image_key"], images[1]["image_key"])
        self.assertEqual(len(processing.scan_folder(self.root, True, 0, 0)["paths"]), 2)

    def test_partial_retry_does_not_duplicate_catalog_or_overwrite_user_txt(self):
        from wdv3_comfy_test.Scripts.result_catalog import ResultCatalog, ArtifactStore
        catalog = ResultCatalog(ArtifactStore(self.root))
        package = ResultPackage.from_results(frame())
        report = []
        config = dict(txt_mode="skip", json_mode="skip", package_mode="skip", save_package=True)
        refs = catalog.save(package, "run", report=report)
        with patch.object(files, "_publish_package", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.save(result_package=package, save_settings=config, report=report)
        self.assertEqual([r["status"] for r in report], ["complete", "written", "written", "failed"])
        txt = self.out / "test.txt"
        txt.write_text("manual")
        report.clear()
        self.assertEqual(refs, catalog.save(package, "run", report=report))
        self.save(result_package=package, save_settings=config, report=report)
        self.assertEqual([r["status"] for r in report], ["complete", "skipped", "skipped", "written"])
        self.assertEqual(txt.read_text(), "manual")
        self.assertEqual(len(catalog.find()), 1)
        with self.assertRaises(ValueError):
            catalog.save(package, "", report=report)
        self.assertEqual(report[-1]["status"], "failed")

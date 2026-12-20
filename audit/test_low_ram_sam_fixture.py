"""Tiny SAM fixture checks: actual BF16 file vs config, FP32 loader, components.

Uses random tiny SAM architecture only; not real SAM weights or measurements.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
from safetensors.torch import load_file, save_file
import torch

from audit.low_ram_weights import _serve_worker
from audit.run_sam_transformers_smoke import tiny_model_folder


class TinySamFixtureTests(unittest.TestCase):
    def test_actual_dtype_is_checked_from_file_and_fp32_components_work(self):
        with TemporaryDirectory(dir="temp") as directory:
            root = Path(directory)
            folder = root / "model"
            tiny_model_folder(folder)
            # Keep config.json declaring float32 while changing only the file
            # dtype to BF16; the worker must report both independently.
            state = load_file(folder / "model.safetensors")
            save_file({key: value.to(torch.bfloat16) for key, value in state.items()},
                      folder / "model.safetensors", metadata={"format": "pt"})
            image_path = root / "frame.png"
            with Image.new("RGB", (64, 64), "white") as image:
                image.save(image_path)
            job = {
                "action": "sam",
                "model_folder": str(folder),
                "frame": str(image_path),
                "stage": "full",
                "result": str(root / "result.json"),
                "progress": str(root / "progress.json"),
                "marker": str(root / "phases.log"),
            }
            job_path = root / "job.json"
            job_path.write_text(json.dumps(job), encoding="utf-8")
            _serve_worker(job_path)
            result = json.loads((root / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["weights"]["actual_dtypes"], {"BF16": 222})
            self.assertEqual(result["weights"]["config_declared_dtype"], "float32")
            self.assertFalse(result["weights"]["dtype_matches_config"])
            self.assertTrue(result["lazy_probe"]["meta_initialization"])
            self.assertTrue(result["lazy_probe"]["keys_match"])
            self.assertTrue(result["load_validation"]["all_parameters_fp32"])
            self.assertEqual(result["load_validation"]["source_weight_dtype"], {"BF16": 222})
            self.assertTrue(result["components_separate"])
            self.assertTrue(result["lazy_probe"]["get_vision_features"])
            self.assertTrue(result["lazy_probe"]["get_text_features"])
            self.assertIn(result["outcome"], ("no_mask_above_confidence", "mask_candidates_computed"))
            if result["outcome"] == "no_mask_above_confidence":
                self.assertEqual(result["predictions"]["above_confidence"], 0)
                self.assertEqual(result["masks"], [])
            else:
                self.assertGreater(result["predictions"]["above_confidence"], 0)
                self.assertTrue(result["masks"])
            self.assertIn("load", result["phase_elapsed_seconds"])
            self.assertIn("forward", result["phase_elapsed_seconds"])


if __name__ == "__main__":
    unittest.main()

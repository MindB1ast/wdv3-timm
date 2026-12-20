"""Lightweight tests for safetensors header checks and the explicit low-copy loader."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import safetensors
from safetensors.torch import save_file
import torch

from Scripts.low_ram_loaders import (
    safetensors_header,
    validate_assign_safetensors,
    validate_fp32_safetensors,
)
from Scripts.tagger_resources import (
    load_network,
    load_network_low_ram,
    load_weight_state,
    require_safetensors_backend,
)

SAMPLE_STATE = {
    "linear.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
    "linear.bias": torch.tensor([5.0, 6.0]),
}


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)
        self.register_buffer("steps", torch.zeros(2, dtype=torch.int64))


class HeaderTests(unittest.TestCase):
    def test_header_reads_dtypes_shapes_and_byte_accounting(self):
        with TemporaryDirectory(dir="temp") as directory:
            path = Path(directory) / "model.safetensors"
            save_file(
                {
                    "weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
                    "bias": torch.zeros(2, dtype=torch.float32),
                },
                path,
                metadata={"format": "pt"},
            )
            info = safetensors_header(path)
            self.assertEqual(info["metadata"], {"format": "pt"})
            self.assertEqual(info["dtypes"], {"F32": 2})
            self.assertEqual(info["tensors"]["weight"]["shape"], (2, 3))
            self.assertEqual(info["tensors"]["bias"]["shape"], (2,))
            self.assertEqual(info["file_bytes"], path.stat().st_size)
            self.assertEqual(info["data_bytes"], 24 + 8)

            expected = {
                "weight": torch.empty(2, 3, device="meta"),
                "bias": torch.empty(2, device="meta"),
            }
            self.assertEqual(validate_fp32_safetensors(path, expected=expected)["dtypes"], {"F32": 2})

    def test_rejects_wrong_dtype_missing_unexpected_shape_and_truncation(self):
        with TemporaryDirectory(dir="temp") as directory:
            root = Path(directory)
            good = root / "good.safetensors"
            save_file({
                "weight": torch.zeros(2, 3, dtype=torch.float32),
                "bias": torch.zeros(2, dtype=torch.float32),
            }, good)
            bf16 = root / "bf16.safetensors"
            save_file({"weight": torch.zeros(2, 3, dtype=torch.bfloat16)}, bf16)
            with self.assertRaisesRegex(ValueError, "F32"):
                validate_fp32_safetensors(bf16)
            with self.assertRaisesRegex(ValueError, "missing"):
                validate_fp32_safetensors(good, expected={"weight": torch.empty(2, 3, device="meta"),
                                                          "other": torch.empty(1, device="meta")})
            with self.assertRaisesRegex(ValueError, "unexpected"):
                validate_fp32_safetensors(good, expected={"weight": torch.empty(2, 3, device="meta")})
            with self.assertRaisesRegex(ValueError, "shape_mismatch"):
                validate_fp32_safetensors(good, expected={
                    "weight": torch.empty(3, 2, device="meta"),
                    "bias": torch.empty(2, device="meta"),
                })
            truncated = root / "truncated.safetensors"
            raw = good.read_bytes()
            truncated.write_bytes(raw[:-4])
            with self.assertRaisesRegex(ValueError, "truncated"):
                safetensors_header(truncated)
            tiny = root / "tiny.safetensors"
            tiny.write_bytes(b"123")
            with self.assertRaisesRegex(ValueError, "truncated"):
                safetensors_header(tiny)
            badjson = root / "bad.safetensors"
            badjson.write_bytes((4).to_bytes(8, "little") + b"nope")
            with self.assertRaisesRegex(ValueError, "JSON"):
                safetensors_header(badjson)

    def test_assign_validation_allows_expected_int_buffer_but_requires_fp32_params(self):
        with TemporaryDirectory(dir="temp") as directory:
            path = Path(directory) / "model.safetensors"
            save_file({**SAMPLE_STATE, "steps": torch.zeros(2, dtype=torch.int64)}, path)
            expected = {
                **{key: torch.empty_like(value, device="meta") for key, value in SAMPLE_STATE.items()},
                "steps": torch.empty(2, dtype=torch.int64, device="meta"),
            }
            parameters = {"linear.weight", "linear.bias"}
            info = validate_assign_safetensors(path, expected=expected, parameters=parameters)
            self.assertEqual(info["dtypes"], {"F32": 2, "I64": 1})

            with self.assertRaisesRegex(ValueError, "non_fp32_parameters"):
                validate_assign_safetensors(
                    path, expected=expected, parameters=parameters | {"steps"}
                )
            wrong_dtype = Path(directory) / "wrong_dtype.safetensors"
            save_file({**SAMPLE_STATE, "steps": torch.zeros(2, dtype=torch.int32)}, wrong_dtype)
            with self.assertRaisesRegex(ValueError, "dtype_mismatch"):
                validate_assign_safetensors(wrong_dtype, expected=expected, parameters=parameters)
            no_buffer = Path(directory) / "no_buffer.safetensors"
            save_file(SAMPLE_STATE, no_buffer)
            with self.assertRaisesRegex(ValueError, "missing"):
                validate_assign_safetensors(no_buffer, expected=expected, parameters=parameters)


class LoaderRegressionTests(unittest.TestCase):
    def _write_target(self, root, state):
        target = root / "model"
        target.mkdir()
        (target / "config.json").write_text("{}", encoding="utf-8")
        save_file(state, target / "model.safetensors")
        return target

    def test_ordinary_profile_keeps_mixed_dtypes_and_int_buffers(self):
        state = {
            "linear.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float16),
            "linear.bias": torch.tensor([5.0, 6.0], dtype=torch.bfloat16),
            "steps": torch.tensor([7, 8], dtype=torch.int64),
        }
        with TemporaryDirectory(dir="temp") as directory:
            target = self._write_target(Path(directory), state)
            with patch("Scripts.tagger_resources.timm.create_model", new=lambda *a, **k: Tiny()):
                network = load_network(target)
            self.assertEqual(network.linear.weight.dtype, torch.float32)
            self.assertEqual(network.linear.bias.dtype, torch.float32)
            self.assertEqual(network.steps.dtype, torch.int64)
            self.assertTrue(torch.equal(network.steps, torch.tensor([7, 8])))
            self.assertTrue(torch.allclose(network.linear.weight, state["linear.weight"].float()))

    def test_low_ram_explicit_path_assigns_tensors_without_copy(self):
        state = {
            **SAMPLE_STATE,
            "steps": torch.zeros(2, dtype=torch.int64),
        }
        with TemporaryDirectory(dir="temp") as directory:
            target = self._write_target(Path(directory), state)

            def factory(*args, **kwargs):
                model = Tiny()
                self.assertTrue(all(p.is_meta for p in model.parameters()))
                self.assertTrue(model.steps.is_meta)
                return model

            with patch("Scripts.tagger_resources.timm.create_model", new=factory):
                with patch("Scripts.tagger_resources.load_weight_state", new=lambda *_a, **_k: state):
                    network = load_network_low_ram(target, backend="pread")
            self.assertTrue(torch.equal(network.linear.weight, state["linear.weight"]))
            self.assertTrue(torch.equal(network.linear.bias, state["linear.bias"]))
            self.assertTrue(torch.equal(network.steps, state["steps"]))
            self.assertEqual(network.steps.dtype, torch.int64)
            self.assertTrue(all(not p.is_meta and p.dtype == torch.float32 for p in network.parameters()))
            self.assertEqual(network.linear.weight.data_ptr(), state["linear.weight"].data_ptr())
            self.assertEqual(network.linear.bias.data_ptr(), state["linear.bias"].data_ptr())

    def test_low_ram_rejects_incompatible_checkpoint_before_reading_state(self):
        with TemporaryDirectory(dir="temp") as directory:
            root = Path(directory)
            target = root / "model"
            target.mkdir()
            (target / "config.json").write_text("{}", encoding="utf-8")

            def make_bf16():
                save_file({**SAMPLE_STATE, "steps": torch.zeros(2, dtype=torch.int64)},
                          target / "model.safetensors")
                # Mixed parameter dtype: one BF16 parameter.
                save_file({"linear.weight": torch.zeros(2, 2, dtype=torch.bfloat16),
                           "linear.bias": torch.zeros(2, dtype=torch.float32),
                           "steps": torch.zeros(2, dtype=torch.int64)},
                          target / "model.safetensors")

            make_bf16()
            with patch("Scripts.tagger_resources.timm.create_model", return_value=Tiny()), \
                 patch("Scripts.tagger_resources.load_weight_state") as reader:
                with self.assertRaisesRegex(ValueError, "non_fp32_parameters"):
                    load_network_low_ram(target, backend="pread")
            reader.assert_not_called()

            save_file({"linear.weight": torch.zeros(2, 2),
                       "linear.bias": torch.zeros(2, dtype=torch.float32)},
                      target / "model.safetensors")
            with patch("Scripts.tagger_resources.timm.create_model", return_value=Tiny()), \
                 patch("Scripts.tagger_resources.load_weight_state") as reader:
                with self.assertRaisesRegex(ValueError, "missing"):
                    load_network_low_ram(target, backend="pread")
            reader.assert_not_called()

    def test_missing_backend_is_refused_before_reading_weights_or_meta_model(self):
        with TemporaryDirectory(dir="temp") as directory:
            target = self._write_target(Path(directory), SAMPLE_STATE)

            def old_reader(filename, device="cpu"):
                raise AssertionError("load_file must not be called without backend support")

            with patch("Scripts.tagger_resources.safetensors.torch.load_file", new=old_reader), \
                 patch("Scripts.tagger_resources.safetensors.torch.load",
                       side_effect=AssertionError("read_bytes fallback is forbidden")) as byte_reader, \
                 patch("Scripts.tagger_resources.timm.create_model") as create_model:
                with self.assertRaisesRegex(RuntimeError, "lacks the explicit"):
                    load_network_low_ram(target, backend="pread")
                with self.assertRaisesRegex(RuntimeError, "lacks the explicit"):
                    load_network_low_ram(target, backend="mmap")
                with self.assertRaisesRegex(RuntimeError, "lacks the explicit"):
                    load_weight_state(target / "model.safetensors", backend="pread")
                with self.assertRaisesRegex(RuntimeError, "lacks the explicit"):
                    require_safetensors_backend("mmap")
            byte_reader.assert_not_called()
            create_model.assert_not_called()

    def test_default_legacy_reader_behavior_is_preserved(self):
        with TemporaryDirectory(dir="temp") as directory:
            path = Path(directory) / "model.safetensors"
            path.write_bytes(b"checkpoint")
            calls = []

            def old_reader(filename, device="cpu"):
                calls.append((Path(filename), device))
                return {"weight": torch.tensor([1.0])}

            byte_calls = []

            def byte_reader(data):
                byte_calls.append(data)
                return {"weight": torch.tensor([1.0])}

            with patch("Scripts.tagger_resources.sys.platform", "win32"), \
                 patch("Scripts.tagger_resources.safetensors.torch.load_file", new=old_reader), \
                 patch("Scripts.tagger_resources.safetensors.torch.load", new=byte_reader):
                state = load_weight_state(path)
            self.assertEqual(calls, [])
            self.assertEqual(byte_calls, [b"checkpoint"])
            self.assertEqual(state["weight"].item(), 1.0)

            def explicit_reader(filename, device="cpu", *, backend="mmap"):
                calls.append((Path(filename), backend))
                return {"weight": torch.tensor([2.0])}

            calls.clear()
            with patch("Scripts.tagger_resources.safetensors.torch.load_file", new=explicit_reader):
                state = load_weight_state(path, backend="pread")
            self.assertEqual(calls, [(path, "pread")])
            self.assertEqual(state["weight"].item(), 2.0)
            with self.assertRaisesRegex(ValueError, "Unknown safetensors backend"):
                load_weight_state(path, backend="other")

    def test_explicit_backends_match_on_small_fixture(self):
        with TemporaryDirectory(dir="temp") as directory:
            path = Path(directory) / "model.safetensors"
            save_file({"a": torch.arange(8, dtype=torch.float32),
                       "b": torch.ones(3, 4, dtype=torch.float32)}, path)
            if "backend" in __import__("inspect").signature(safetensors.torch.load_file).parameters:
                pread = load_weight_state(path, backend="pread")
                mmap = load_weight_state(path, backend="mmap")
                self.assertEqual(set(pread), set(mmap))
                for key in pread:
                    self.assertTrue(torch.equal(pread[key], mmap[key]))


if __name__ == "__main__":
    unittest.main()

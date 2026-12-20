"""Lightweight safetensors header checks for low-memory CPU loaders.

This module does not import torch, timm, or model loaders at import time and
never reads tensor data. It validates checkpoint completeness/dtypes from the
JSON header before a large allocation is attempted.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import struct

MAX_HEADER_BYTES = 64 * 1024 * 1024


def safetensors_header(path):
    """Return metadata, tensor specs and byte accounting from the JSON header."""
    path = Path(path)
    file_bytes = path.stat().st_size
    if file_bytes < 8:
        raise ValueError(f"{path}: truncated safetensors file")
    with path.open("rb") as stream:
        raw = stream.read(8)
        header_bytes = struct.unpack("<Q", raw)[0]
        if header_bytes == 0 or header_bytes > MAX_HEADER_BYTES or header_bytes > file_bytes - 8:
            raise ValueError(f"{path}: invalid safetensors header size {header_bytes}")
        raw_header = stream.read(header_bytes)
    if len(raw_header) != header_bytes:
        raise ValueError(f"{path}: truncated safetensors header")
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: invalid safetensors JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header must be an object")
    metadata = header.pop("__metadata__", None) or {}
    if not isinstance(metadata, dict):
        raise ValueError(f"{path}: safetensors metadata must be an object")
    tensors = {}
    data_bytes = 0
    for name, entry in header.items():
        if not isinstance(name, str) or not name or not isinstance(entry, dict):
            raise ValueError(f"{path}: invalid tensor entry")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if (
            not isinstance(dtype, str)
            or not isinstance(shape, list)
            or not all(type(value) is int and value >= 0 for value in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(type(value) is int and value >= 0 for value in offsets)
            or offsets[0] > offsets[1]
        ):
            raise ValueError(f"{path}: invalid spec for tensor {name!r}")
        tensors[name] = {
            "dtype": dtype,
            "shape": tuple(shape),
            "data_offsets": tuple(offsets),
        }
        data_bytes = max(data_bytes, offsets[1])
    if 8 + header_bytes + data_bytes > file_bytes:
        raise ValueError(
            f"{path}: truncated safetensors data ({file_bytes} bytes, need {8 + header_bytes + data_bytes})"
        )
    return {
        "metadata": metadata,
        "tensors": tensors,
        "dtypes": dict(Counter(spec["dtype"] for spec in tensors.values())),
        "header_bytes": header_bytes,
        "data_bytes": data_bytes,
        "file_bytes": file_bytes,
    }


def validate_fp32_safetensors(path, *, expected=None):
    """Require an all-F32 checkpoint matching expected state shapes/keys.

    `expected` is an optional mapping name -> tensor/meta tensor (only dtype
    and shape are inspected), so a model built on meta can be checked without
    allocating weights.
    """
    info = safetensors_header(path)
    tensors = info["tensors"]
    if not tensors:
        raise ValueError(f"{path}: checkpoint has no tensors")
    if set(info["dtypes"]) != {"F32"}:
        raise ValueError(
            f"{path}: low-copy FP32 loader requires F32 safetensors, found {info['dtypes']}"
        )
    if expected is not None:
        expected = dict(expected)
        missing = sorted(set(expected) - set(tensors))
        unexpected = sorted(set(tensors) - set(expected))
        mismatched = [
            name
            for name in sorted(set(expected) & set(tensors))
            if tuple(tuple(expected[name].shape)) != tensors[name]["shape"]
        ]
        if missing or unexpected or mismatched:
            raise ValueError(
                f"{path}: checkpoint does not match model: "
                f"missing={missing[:8]}{'...' if len(missing) > 8 else ''} "
                f"unexpected={unexpected[:8]}{'...' if len(unexpected) > 8 else ''} "
                f"shape_mismatch={mismatched[:8]}{'...' if len(mismatched) > 8 else ''}"
            )
    return info


_TORCH_TO_SAFETENSORS = {
    "torch.float64": "F64",
    "torch.float32": "F32",
    "torch.float16": "F16",
    "torch.bfloat16": "BF16",
    "torch.int64": "I64",
    "torch.int32": "I32",
    "torch.int16": "I16",
    "torch.int8": "I8",
    "torch.uint8": "U8",
    "torch.bool": "BOOL",
    "torch.complex64": "C64",
}


def validate_assign_safetensors(path, *, expected, parameters=()):
    """Validate a checkpoint for meta-init + ``assign=True`` loading.

    Keys, shapes and dtypes must match the expected model state exactly so
    assignment cannot silently change a parameter/buffer dtype. Integer or
    other non-parameter buffers are allowed when the model expects that exact
    dtype; every model parameter must be F32 in the checkpoint. Refusal happens
    from the header before tensor data is read.
    """
    info = safetensors_header(path)
    tensors = info["tensors"]
    if not tensors:
        raise ValueError(f"{path}: checkpoint has no tensors")
    expected = dict(expected)
    parameters = set(parameters)
    missing = sorted(set(expected) - set(tensors))
    unexpected = sorted(set(tensors) - set(expected))
    shape_mismatch = []
    dtype_mismatch = []
    non_fp32_parameters = []
    for name in sorted(set(expected) & set(tensors)):
        spec = tensors[name]
        tensor = expected[name]
        if tuple(tuple(tensor.shape)) != spec["shape"]:
            shape_mismatch.append(name)
        expected_dtype = _TORCH_TO_SAFETENSORS.get(str(tensor.dtype))
        if expected_dtype is None:
            raise ValueError(f"{path}: unsupported expected dtype {tensor.dtype} for {name}")
        if spec["dtype"] != expected_dtype:
            dtype_mismatch.append(f"{name}:{spec['dtype']}!={expected_dtype}")
        if name in parameters and spec["dtype"] != "F32":
            non_fp32_parameters.append(f"{name}:{spec['dtype']}")
    if missing or unexpected or shape_mismatch or dtype_mismatch or non_fp32_parameters:
        raise ValueError(
            f"{path}: checkpoint does not match the low-RAM FP32 model: "
            f"missing={missing[:8]}{'...' if len(missing) > 8 else ''} "
            f"unexpected={unexpected[:8]}{'...' if len(unexpected) > 8 else ''} "
            f"shape_mismatch={shape_mismatch[:8]}{'...' if len(shape_mismatch) > 8 else ''} "
            f"dtype_mismatch={dtype_mismatch[:8]}{'...' if len(dtype_mismatch) > 8 else ''} "
            f"non_fp32_parameters={non_fp32_parameters[:8]}"
            f"{'...' if len(non_fp32_parameters) > 8 else ''}"
        )
    return info

"""Fixed-point quantization helpers for FHE model-weight preparation.

Quantization maps floating-point PyTorch tensors to signed integers by
multiplying every value by a scale and deterministically rounding.  It does
not encrypt weights and provides no privacy by itself.

The default scale of 10,000 gives approximately four decimal places of
precision.  Quantization is lossy, and very large weights or a large
accumulation of rounded values can overflow the signed 64-bit range used by
this module.  This format is intended to feed an integer FHE prototype; it
must be combined with a compatible BFV plaintext range and aggregation plan.
The signed 64-bit check protects this quantization API.  It is separate from
BFV's plaintext-modulus protection: BFV values must also fit the configured
plaintext modulus and remain within the bounds selected for weighted sums.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch


INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
_SUPPORTED_DTYPES = {
    torch.float16,
    torch.float32,
    torch.float64,
    torch.bfloat16,
}
_SUPPORTED_INTEGER_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
}
for _dtype_name in ("uint16", "uint32", "uint64"):
    _dtype = getattr(torch, _dtype_name, None)
    if isinstance(_dtype, torch.dtype):
        _SUPPORTED_INTEGER_DTYPES.add(_dtype)


def _validate_scale(scale: int) -> int:
    """Validate and return a positive integer fixed-point scale."""
    if isinstance(scale, bool) or not isinstance(scale, int):
        raise TypeError("scale must be a positive integer")
    if scale <= 0:
        raise ValueError("scale must be greater than zero")
    return scale


def _validate_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Validate a floating-point tensor and return a detached CPU copy."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("tensor must be a PyTorch Tensor")
    if tensor.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            f"unsupported tensor dtype {tensor.dtype}; expected a floating-point tensor"
        )

    tensor_copy = tensor.detach().to(device="cpu", dtype=torch.float64).clone()
    if not bool(torch.isfinite(tensor_copy).all()):
        raise ValueError("tensor contains NaN or Inf")
    return tensor_copy


def _round_half_away_from_zero(value: float) -> int:
    """Round ties away from zero without depending on NumPy/Python modes."""
    if value >= 0:
        return math.floor(value + 0.5)
    return math.ceil(value - 0.5)


def _tensor_dtype_name(dtype: torch.dtype) -> str:
    """Convert a PyTorch dtype into a stable metadata string."""
    return str(dtype)


def _parse_tensor_dtype(dtype: str | torch.dtype) -> torch.dtype:
    """Parse a floating-point or integer dtype recorded in metadata."""
    if isinstance(dtype, torch.dtype):
        if dtype not in _SUPPORTED_DTYPES and dtype not in _SUPPORTED_INTEGER_DTYPES:
            raise TypeError(f"unsupported tensor dtype {dtype}")
        return dtype
    if not isinstance(dtype, str):
        raise TypeError("dtype metadata must be a string or torch.dtype")

    normalized = dtype.removeprefix("torch.")
    dtype_map = {
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
        "bfloat16": torch.bfloat16,
    }
    dtype_map.update(
        {
            "uint8": torch.uint8,
            "int8": torch.int8,
            "int16": torch.int16,
            "int32": torch.int32,
            "int64": torch.int64,
        }
    )
    for dtype_name in ("uint16", "uint32", "uint64"):
        dtype_value = getattr(torch, dtype_name, None)
        if isinstance(dtype_value, torch.dtype):
            dtype_map[dtype_name] = dtype_value
    if normalized not in dtype_map:
        raise TypeError(f"unsupported tensor dtype metadata: {dtype}")
    return dtype_map[normalized]


def _validate_integer_dtype(dtype: torch.dtype) -> None:
    """Reject unknown integer dtypes and validate a preserved buffer dtype."""
    if dtype not in _SUPPORTED_INTEGER_DTYPES:
        raise TypeError(f"unsupported integer tensor dtype: {dtype}")


def _integer_dtype_bounds(dtype: torch.dtype) -> tuple[int, int]:
    """Return the inclusive storage bounds for a PyTorch integer dtype."""
    _validate_integer_dtype(dtype)
    dtype_info = torch.iinfo(dtype)
    return int(dtype_info.min), int(dtype_info.max)


def _validate_shape_metadata(shape: Any) -> tuple[int, ...]:
    """Validate and normalize a tensor shape from metadata."""
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise TypeError("shape metadata must be a sequence of integers")

    normalized: list[int] = []
    for dimension in shape:
        if isinstance(dimension, bool) or not isinstance(dimension, int):
            raise TypeError("shape metadata dimensions must be integers")
        if dimension < 0:
            raise ValueError("shape metadata dimensions must be non-negative")
        normalized.append(dimension)
    return tuple(normalized)


def quantize_tensor(
    tensor: torch.Tensor,
    scale: int = 10000,
) -> tuple[list[int], dict[str, Any]]:
    """Quantize a floating-point tensor into signed 64-bit integers.

    The result is ``(values, metadata)``.  Metadata contains the original
    shape and dtype and is required for accurate reconstruction.  The function
    does not modify or depend on the input tensor's device or layout.

    Quantization is lossy fixed-point conversion.  Values whose scaled result
    exceeds the signed 64-bit integer range raise ``OverflowError``.
    """
    scale = _validate_scale(scale)
    tensor_copy = _validate_tensor(tensor)

    values: list[int] = []
    for item in tensor_copy.flatten().tolist():
        scaled = item * scale
        if scaled > INT64_MAX or scaled < INT64_MIN:
            raise OverflowError(
                "quantized value is outside the signed 64-bit integer range"
            )
        quantized = _round_half_away_from_zero(scaled)
        if quantized < INT64_MIN or quantized > INT64_MAX:
            raise OverflowError(
                "quantized value is outside the signed 64-bit integer range"
            )
        values.append(quantized)

    metadata = {
        "kind": "floating_point",
        "shape": tuple(tensor.shape),
        "original_shape": tuple(tensor.shape),
        "dtype": _tensor_dtype_name(tensor.dtype),
        "dtype_name": _tensor_dtype_name(tensor.dtype),
        "scale": scale,
    }
    return values, metadata


def dequantize_tensor(
    values: Sequence[int] | torch.Tensor,
    scale: int = 10000,
    original_shape: Sequence[int] | dict[str, Any] | None = None,
) -> torch.Tensor:
    """Dequantize signed integers back into a reconstructed PyTorch tensor.

    ``original_shape`` is normally the shape metadata returned by
    ``quantize_tensor``.  It may also be the full metadata dictionary.  The
    reconstructed dtype defaults to ``torch.float32`` when metadata does not
    provide one.
    """
    scale = _validate_scale(scale)

    dtype = torch.float32
    shape: tuple[int, ...] | None = None
    if isinstance(original_shape, Mapping):
        metadata = original_shape
        required_keys = {"kind", "shape", "dtype", "scale"}
        missing_keys = required_keys.difference(metadata)
        if missing_keys:
            raise ValueError(
                "quantization metadata is missing required keys: "
                + ", ".join(sorted(missing_keys))
            )
        if metadata["kind"] != "floating_point":
            raise ValueError(
                "dequantize_tensor requires floating-point quantization metadata"
            )
        shape = _validate_shape_metadata(metadata["shape"])
        dtype_name = metadata["dtype"]
        dtype = _parse_tensor_dtype(dtype_name)
        if dtype not in _SUPPORTED_DTYPES:
            raise TypeError("dtype metadata must describe a floating-point tensor")
        metadata_scale = metadata["scale"]
        if not isinstance(metadata_scale, int) or isinstance(metadata_scale, bool):
            raise TypeError("scale metadata must be an integer")
        if metadata_scale <= 0:
            raise ValueError("scale metadata must be positive")
        if metadata_scale != scale:
            raise ValueError("scale does not match the quantization metadata")
    elif original_shape is not None:
        if isinstance(original_shape, (str, bytes)):
            raise TypeError("original_shape must be a sequence of integers")
        shape = tuple(original_shape)

    if not all(isinstance(dimension, int) and not isinstance(dimension, bool)
               and dimension >= 0 for dimension in shape or ()):
        raise ValueError("original_shape dimensions must be non-negative integers")

    if isinstance(values, torch.Tensor):
        if values.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError("values must contain signed integers")
        flat_values = values.detach().cpu().flatten().tolist()
    else:
        if isinstance(values, (str, bytes)):
            raise TypeError("values must be a sequence of integers")
        flat_values = list(values)

    integer_values: list[int] = []
    for value in flat_values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("values must contain only signed integers")
        if value < INT64_MIN or value > INT64_MAX:
            raise OverflowError("value is outside the signed 64-bit integer range")
        integer_values.append(value)

    if shape is not None:
        element_count = math.prod(shape)
        if len(integer_values) != element_count:
            raise ValueError(
                f"values contain {len(integer_values)} elements, "
                f"but original_shape requires {element_count}"
            )

    float_values = [value / scale for value in integer_values]
    if shape is None:
        shape = (len(float_values),)
    tensor = torch.tensor(float_values, dtype=dtype).reshape(shape)
    return tensor


def quantize_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    scale: int = 10000,
) -> dict[str, dict[str, Any]]:
    """Prepare a named state-dict mapping for an integer FHE workflow.

    Floating-point tensors are fixed-point quantized.  Integer tensors are
    preserved explicitly as integer buffers: they keep their values, shape,
    dtype, and name without being divided or scaled.  Tensor names and metadata
    are preserved.  An empty mapping returns an empty dictionary.

    This function does not silently discard state entries.  Unsupported tensor
    dtypes raise ``TypeError`` rather than being omitted.
    """
    scale = _validate_scale(scale)
    if not isinstance(state_dict, Mapping):
        raise TypeError("state_dict must be a mapping of tensor names to tensors")

    quantized: dict[str, dict[str, Any]] = {}
    for name, tensor in state_dict.items():
        if not isinstance(name, str):
            raise TypeError("state_dict tensor names must be strings")
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"state_dict entry '{name}' must be a PyTorch tensor"
            )

        if tensor.dtype in _SUPPORTED_DTYPES:
            values, metadata = quantize_tensor(tensor, scale)
            quantized[name] = {
                "kind": "floating_point",
                "values": values,
                "shape": metadata["shape"],
                "original_shape": metadata["original_shape"],
                "dtype": metadata["dtype"],
                "dtype_name": metadata["dtype_name"],
                "scale": scale,
            }
        elif tensor.dtype in _SUPPORTED_INTEGER_DTYPES:
            tensor_copy = tensor.detach().cpu().clone()
            quantized[name] = {
                "kind": "integer_buffer",
                "values": tensor_copy.flatten().tolist(),
                "shape": tuple(tensor.shape),
                "original_shape": tuple(tensor.shape),
                "dtype": _tensor_dtype_name(tensor.dtype),
                "dtype_name": _tensor_dtype_name(tensor.dtype),
                "scale": scale,
            }
        else:
            raise TypeError(
                f"unsupported tensor dtype {tensor.dtype} for state_dict "
                f"entry '{name}'"
            )
    return quantized


def dequantize_state_dict(
    quantized_state_dict: Mapping[str, Mapping[str, Any]],
    scale: int = 10000,
) -> dict[str, torch.Tensor]:
    """Reconstruct floating-point tensors and preserved integer buffers.

    Missing metadata or unsupported entry kinds raise explicit errors.  Integer
    buffers are reconstructed with their original dtype and shape; their values
    are not multiplied or divided by ``scale``.
    """
    scale = _validate_scale(scale)
    if not isinstance(quantized_state_dict, Mapping):
        raise TypeError("quantized_state_dict must be a mapping")

    state_dict: dict[str, torch.Tensor] = {}
    for name, entry in quantized_state_dict.items():
        if not isinstance(name, str):
            raise TypeError("state_dict tensor names must be strings")
        if not isinstance(entry, Mapping):
            raise TypeError("each quantized state entry must be a mapping")
        if "values" not in entry:
            raise KeyError(f"quantized state entry '{name}' has no values")
        if "shape" not in entry:
            raise KeyError(f"quantized state entry '{name}' has no shape metadata")
        if "dtype" not in entry:
            raise KeyError(f"quantized state entry '{name}' has no dtype metadata")
        if "kind" not in entry:
            raise KeyError(
                f"quantized state entry '{name}' has no kind metadata"
            )

        kind = entry["kind"]
        if kind not in ("floating_point", "integer_buffer"):
            raise ValueError(
                f"unsupported quantization kind '{kind}' for tensor '{name}'"
            )

        entry_scale = entry.get("scale")
        if not isinstance(entry_scale, int) or isinstance(entry_scale, bool):
            raise TypeError(
                f"scale metadata must be an integer for tensor '{name}'"
            )
        if entry_scale <= 0:
            raise ValueError(
                f"scale metadata must be positive for tensor '{name}'"
            )
        if entry_scale != scale:
            raise ValueError(
                f"scale does not match quantization metadata for tensor '{name}'"
            )

        shape = _validate_shape_metadata(entry["shape"])

        if kind == "floating_point":
            state_dict[name] = dequantize_tensor(
                entry["values"],
                scale=scale,
                original_shape={
                    "kind": "floating_point",
                    "shape": shape,
                    "dtype": entry["dtype"],
                    "scale": entry_scale,
                },
            )
        else:
            dtype = _parse_tensor_dtype(entry["dtype"])
            _validate_integer_dtype(dtype)
            if isinstance(entry["values"], torch.Tensor):
                flat_values = entry["values"].detach().cpu().flatten().tolist()
            else:
                if isinstance(entry["values"], (str, bytes)):
                    raise TypeError(
                        f"integer buffer '{name}' values must be a sequence"
                    )
                flat_values = list(entry["values"])

            dtype_min, dtype_max = _integer_dtype_bounds(dtype)
            integer_values: list[int] = []
            for value in flat_values:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(
                        f"integer buffer '{name}' values must contain integers"
                    )
                if value < dtype_min or value > dtype_max:
                    raise OverflowError(
                        f"integer buffer '{name}' value is outside "
                        f"{dtype} storage range"
                    )
                integer_values.append(value)

            if len(integer_values) != math.prod(shape):
                raise ValueError(
                    f"integer buffer '{name}' value count does not match shape"
                )
            state_dict[name] = torch.tensor(
                integer_values,
                dtype=dtype,
            ).reshape(shape)
    return state_dict

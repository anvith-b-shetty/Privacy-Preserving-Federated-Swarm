"""Unit tests for fixed-point FHE model-weight quantization."""

import unittest

import torch

from privacy.quantization import (
    dequantize_state_dict,
    dequantize_tensor,
    quantize_state_dict,
    quantize_tensor,
)


class QuantizationTests(unittest.TestCase):
    """Tests for deterministic fixed-point quantization preparation."""

    def test_positive_negative_and_zero_values(self) -> None:
        tensor = torch.tensor([1.25, -2.5, 0.0], dtype=torch.float32)

        values, metadata = quantize_tensor(tensor, scale=100)

        self.assertEqual(values, [125, -250, 0])
        self.assertEqual(metadata["shape"], (3,))
        self.assertEqual(metadata["dtype"], "torch.float32")

    def test_quantization_and_dequantization_accuracy(self) -> None:
        tensor = torch.tensor(
            [0.12345, -0.98765, 0.5, -0.00001],
            dtype=torch.float64,
        )

        values, metadata = quantize_tensor(tensor, scale=10000)
        reconstructed = dequantize_tensor(values, 10000, metadata)

        self.assertTrue(torch.allclose(reconstructed, tensor, atol=1 / 10000))

    def test_multidimensional_tensor(self) -> None:
        tensor = torch.tensor(
            [[[1.25, -2.75], [0.0, 3.5]],
             [[-1.125, 0.625], [2.0, -3.0]]],
            dtype=torch.float32,
        )

        values, metadata = quantize_tensor(tensor)
        reconstructed = dequantize_tensor(values, 10000, metadata)

        self.assertEqual(reconstructed.shape, tensor.shape)
        self.assertEqual(reconstructed.dtype, tensor.dtype)
        self.assertTrue(torch.allclose(reconstructed, tensor, atol=1 / 10000))

    def test_state_dict_reconstruction(self) -> None:
        state_dict = {
            "weight": torch.tensor([[1.25, -0.5], [0.0, 3.75]], dtype=torch.float32),
            "bias": torch.tensor([0.125, -2.0], dtype=torch.float64),
        }

        quantized = quantize_state_dict(state_dict)
        reconstructed = dequantize_state_dict(quantized)

        self.assertEqual(set(reconstructed), set(state_dict))
        for name, original in state_dict.items():
            self.assertEqual(reconstructed[name].shape, original.shape)
            self.assertEqual(reconstructed[name].dtype, original.dtype)
            self.assertTrue(
                torch.allclose(reconstructed[name], original, atol=1 / 10000)
            )

    def test_invalid_scale(self) -> None:
        tensor = torch.tensor([1.0])
        for invalid_scale in (0, -1, 1.5, True, None):
            with self.subTest(scale=invalid_scale):
                with self.assertRaises((TypeError, ValueError)):
                    quantize_tensor(tensor, invalid_scale)

    def test_nan_and_inf_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    quantize_tensor(torch.tensor([value], dtype=torch.float32))

    def test_integer_overflow_rejected(self) -> None:
        tensor = torch.tensor([1e20], dtype=torch.float64)

        with self.assertRaises(OverflowError):
            quantize_tensor(tensor, scale=10000)

    def test_empty_state_dict(self) -> None:
        quantized = quantize_state_dict({})

        self.assertEqual(quantized, {})
        self.assertEqual(dequantize_state_dict(quantized), {})

    def test_unsupported_tensor_type_rejected(self) -> None:
        for tensor in (torch.tensor([1, 2]), torch.tensor([1j], dtype=torch.complex64), [1.0]):
            with self.subTest(tensor=tensor):
                with self.assertRaises(TypeError):
                    quantize_tensor(tensor)

    def test_original_tensor_is_not_modified(self) -> None:
        tensor = torch.tensor([1.25, -2.5], dtype=torch.float32)
        original = tensor.clone()

        quantize_tensor(tensor)

        self.assertTrue(torch.equal(tensor, original))

    def test_integer_buffer_is_preserved(self) -> None:
        state_dict = {
            "num_batches_tracked": torch.tensor(7, dtype=torch.int64),
        }

        quantized = quantize_state_dict(state_dict)
        reconstructed = dequantize_state_dict(quantized)

        self.assertEqual(
            quantized["num_batches_tracked"]["kind"],
            "integer_buffer",
        )
        self.assertEqual(
            quantized["num_batches_tracked"]["dtype"],
            "torch.int64",
        )
        self.assertEqual(reconstructed["num_batches_tracked"].dtype, torch.int64)
        self.assertTrue(
            torch.equal(
                reconstructed["num_batches_tracked"],
                state_dict["num_batches_tracked"],
            )
        )

    def test_mixed_floating_point_and_integer_state_dict(self) -> None:
        state_dict = {
            "weight": torch.tensor([[1.25, -0.5]], dtype=torch.float32),
            "num_batches_tracked": torch.tensor(12, dtype=torch.int64),
            "running_mean": torch.tensor([0.25, -1.5], dtype=torch.float64),
        }

        quantized = quantize_state_dict(state_dict)
        reconstructed = dequantize_state_dict(quantized)

        self.assertEqual(set(quantized), set(state_dict))
        self.assertEqual(
            quantized["num_batches_tracked"]["kind"],
            "integer_buffer",
        )
        self.assertEqual(
            quantized["weight"]["kind"],
            "floating_point",
        )
        self.assertEqual(reconstructed["weight"].shape, state_dict["weight"].shape)
        self.assertEqual(reconstructed["weight"].dtype, torch.float32)
        self.assertEqual(
            reconstructed["num_batches_tracked"].dtype,
            torch.int64,
        )
        self.assertTrue(
            torch.equal(
                reconstructed["num_batches_tracked"],
                state_dict["num_batches_tracked"],
            )
        )

    def test_exact_half_way_rounding_is_away_from_zero(self) -> None:
        tensor = torch.tensor([0.5, -0.5, 1.25, -1.25], dtype=torch.float64)

        values, _ = quantize_tensor(tensor, scale=2)

        self.assertEqual(values, [1, -1, 3, -3])

    def test_dequantization_validates_metadata(self) -> None:
        values = [10000]
        metadata = {
            "kind": "floating_point",
            "shape": (1,),
            "dtype": "torch.float32",
            "scale": 10000,
        }

        with self.subTest("missing shape"):
            missing_shape = dict(metadata)
            del missing_shape["shape"]
            with self.assertRaises(ValueError):
                dequantize_tensor(values, 10000, missing_shape)

        with self.subTest("wrong kind"):
            wrong_kind = dict(metadata)
            wrong_kind["kind"] = "integer_buffer"
            with self.assertRaises(ValueError):
                dequantize_tensor(values, 10000, wrong_kind)

        with self.subTest("wrong dtype"):
            wrong_dtype = dict(metadata)
            wrong_dtype["dtype"] = "torch.int64"
            with self.assertRaises(TypeError):
                dequantize_tensor(values, 10000, wrong_dtype)

        with self.subTest("wrong scale"):
            with self.assertRaises(ValueError):
                dequantize_tensor(values, 100, metadata)

        with self.subTest("invalid shape"):
            invalid_shape = dict(metadata)
            invalid_shape["shape"] = (-1,)
            with self.assertRaises(ValueError):
                dequantize_tensor(values, 10000, invalid_shape)


if __name__ == "__main__":
    unittest.main()

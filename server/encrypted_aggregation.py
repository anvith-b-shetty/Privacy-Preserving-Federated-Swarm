"""Prototype encrypted weighted FedAvg using TenSEAL BFV."""

import math
from typing import Dict, List

import torch


DEFAULT_SCALE = 10000
DEFAULT_PLAINTEXT_MODULUS = 1032193


def _load_fhe_helpers():
    """Load Member 4's helpers without modifying their implementation."""
    try:
        from privacy.fhe_prototype import (
            encrypt_integer_vector,
            add_encrypted_vectors,
            decrypt_integer_vector,
        )
        from privacy.quantization import (
            quantize_tensor,
            dequantize_tensor,
        )
    except ImportError as exc:
        raise ImportError(
            "Member 4's privacy/fhe_prototype.py and "
            "privacy/quantization.py must be available on this branch."
        ) from exc

    return (
        encrypt_integer_vector,
        add_encrypted_vectors,
        decrypt_integer_vector,
        quantize_tensor,
        dequantize_tensor,
    )


def encrypted_fedavg(
    client_updates: List[Dict[str, torch.Tensor]],
    sample_counts: List[int],
    public_context,
    secret_context,
    scale: int = DEFAULT_SCALE,
    plain_modulus: int = DEFAULT_PLAINTEXT_MODULUS,
    max_abs_weight: float = 10.0,
) -> Dict[str, torch.Tensor]:
    """
    Perform prototype encrypted weighted FedAvg.

    Each client contribution is weighted and quantized before encryption.
    The server combines encrypted vectors using BFV addition.
    The authorized decryptor reconstructs the final global model.

    This is a single-process integration prototype, not a production
    distributed or key-isolated federated-learning protocol.

    Integer buffers are rejected. They require a separate aggregation policy.
    """

    if not client_updates:
        raise ValueError("No client updates provided.")

    if len(client_updates) != len(sample_counts):
        raise ValueError(
            "Client updates and sample counts must match."
        )

    if (
        isinstance(scale, bool)
        or not isinstance(scale, int)
        or scale <= 0
    ):
        raise ValueError("Scale must be a positive integer.")

    if (
        isinstance(plain_modulus, bool)
        or not isinstance(plain_modulus, int)
        or plain_modulus <= 2
    ):
        raise ValueError("Plaintext modulus must be an integer greater than 2.")

    if (
        isinstance(max_abs_weight, bool)
        or not isinstance(max_abs_weight, (int, float))
        or not math.isfinite(max_abs_weight)
        or max_abs_weight <= 0
    ):
        raise ValueError("Maximum absolute weight must be positive and finite.")

    if any(
        isinstance(count, bool)
        or not isinstance(count, int)
        or count <= 0
        for count in sample_counts
    ):
        raise ValueError("Sample counts must be positive integers.")

    reference = client_updates[0]

    if not isinstance(reference, dict) or not reference:
        raise ValueError("Client updates must be non-empty dictionaries.")

    reference_keys = set(reference)

    for update in client_updates:
        if not isinstance(update, dict):
            raise TypeError("Each client update must be a dictionary.")

        if not update or set(update) != reference_keys:
            raise ValueError(
                "All clients must provide identical model parameters."
            )

        for key in reference_keys:
            tensor = update[key]
            reference_tensor = reference[key]

            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"Parameter '{key}' must be a tensor.")

            if not torch.is_floating_point(tensor):
                raise TypeError(
                    f"Parameter '{key}' must be floating point. "
                    "Integer buffers need a separate aggregation policy."
                )

            if tensor.shape != reference_tensor.shape:
                raise ValueError(f"Shape mismatch for parameter '{key}'.")

            if tensor.dtype != reference_tensor.dtype:
                raise ValueError(f"Data type mismatch for parameter '{key}'.")

            if tensor.device != reference_tensor.device:
                raise ValueError(f"Device mismatch for parameter '{key}'.")

            if tensor.numel() == 0:
                raise ValueError(f"Parameter '{key}' cannot be empty.")

            if not torch.isfinite(tensor).all().item():
                raise ValueError(f"Parameter '{key}' contains NaN or infinity.")

            actual_max = tensor.detach().abs().max().item()

            if actual_max > max_abs_weight:
                raise ValueError(
                    f"Parameter '{key}' exceeds max_abs_weight."
                )

    # Conservative bound for the sum of rounded, normalized contributions.
    # Each coordinate is bounded by:
    # scale * max_abs_weight + number_of_clients / 2.
    signed_limit = (plain_modulus - 1) // 2
    safe_bound = math.ceil(
        scale * max_abs_weight + len(client_updates) / 2
    )

    if safe_bound > signed_limit:
        raise ValueError(
            "Unsafe BFV configuration: the conservative weighted "
            "sum bound exceeds the signed plaintext range. "
            "Reduce scale or max_abs_weight, or use a larger "
            "supported plaintext modulus."
        )

    (
        encrypt_integer_vector,
        add_encrypted_vectors,
        decrypt_integer_vector,
        quantize_tensor,
        dequantize_tensor,
    ) = _load_fhe_helpers()

    total_samples = sum(sample_counts)
    encrypted_sums = {}
    metadata_by_key = {}

    # Client-side contribution preparation and encryption.
    for client_index, (update, count) in enumerate(
        zip(client_updates, sample_counts)
    ):
        client_fraction = count / total_samples

        for key in reference_keys:
            contribution = (
                update[key].detach().cpu() * client_fraction
            )

            integer_values, metadata = quantize_tensor(
                contribution,
                scale=scale,
            )

            if client_index == 0:
                metadata_by_key[key] = metadata

            encrypted_vector = encrypt_integer_vector(
                public_context,
                integer_values,
            )

            if client_index == 0:
                encrypted_sums[key] = encrypted_vector
            else:
                encrypted_sums[key] = add_encrypted_vectors(
                    encrypted_sums[key],
                    encrypted_vector,
                )

    # Authorized decryption of the final encrypted sums.
    global_model = {}

    for key in reference_keys:
        decrypted_values = decrypt_integer_vector(
            encrypted_sums[key],
            secret_context,
        )

        reconstructed = dequantize_tensor(
            decrypted_values,
            scale,
            metadata_by_key[key],
        )

        global_model[key] = reconstructed.to(
            device=reference[key].device
        )

    return global_model

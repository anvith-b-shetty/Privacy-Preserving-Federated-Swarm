
from typing import Dict, List

import torch


def fedavg(
    client_updates: List[Dict[str, torch.Tensor]],
    sample_counts: List[int],
) -> Dict[str, torch.Tensor]:
    """
    Aggregate client model parameters using Federated Averaging.

    Args:
        client_updates: Model parameters from each client.
        sample_counts: Number of training samples per client.

    Returns:
        Weighted average of client model parameters.

    Raises:
        ValueError: If updates or sample counts are invalid.
        TypeError: If model updates are not dictionaries or tensors.
    """

    # Validate client updates.
    if not client_updates:
        raise ValueError("No client updates provided.")

    if len(client_updates) != len(sample_counts):
        raise ValueError(
            "Client updates and sample counts must match."
        )

    # Validate sample counts.
    if any(
        isinstance(count, bool)
        or not isinstance(count, int)
        or count <= 0
        for count in sample_counts
    ):
        raise ValueError(
            "Sample counts must be positive integers."
        )

    # Validate model update dictionaries.
    for update in client_updates:
        if not isinstance(update, dict):
            raise TypeError(
                "Each client update must be a dictionary."
            )

        if not update:
            raise ValueError(
                "Client model updates cannot be empty."
            )

        for key, tensor in update.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"Parameter '{key}' must be a PyTorch tensor."
                )

    # Calculate total number of training samples.
    total_samples = sum(sample_counts)

    # Get the expected model parameter names.
    reference_keys = set(client_updates[0].keys())

    # Ensure all clients provide identical model parameters.
    for update in client_updates:
        if set(update.keys()) != reference_keys:
            raise ValueError(
                "All clients must provide the same model parameters."
            )

    global_model = {}

    # Perform weighted averaging for each model parameter.
    for key in reference_keys:

        reference_tensor = client_updates[0][key]

        if not torch.is_floating_point(reference_tensor):
            raise ValueError(
                f"Parameter '{key}' must be a floating-point tensor."
            )

        weighted_sum = torch.zeros_like(reference_tensor)

        for update, count in zip(client_updates, sample_counts):

            tensor = update[key]

            if tensor.shape != reference_tensor.shape:
                raise ValueError(
                    f"Shape mismatch for parameter '{key}'."
                )

            if tensor.dtype != reference_tensor.dtype:
                raise ValueError(
                    f"Data type mismatch for parameter '{key}'."
                )

            if tensor.device != reference_tensor.device:
                raise ValueError(
                    f"Device mismatch for parameter '{key}'."
                )

            # Calculate the client's contribution.
            client_weight = count / total_samples

            weighted_sum += tensor * client_weight

        global_model[key] = weighted_sum

    return global_model


import numpy as np


def fedavg(client_updates, sample_counts):
    """Aggregate client model parameters using weighted averaging."""

    if not client_updates:
        raise ValueError("No client updates provided.")

    if len(client_updates) != len(sample_counts):
        raise ValueError("Client updates and sample counts must match.")

    if any(count <= 0 for count in sample_counts):
        raise ValueError("Sample counts must be positive.")

    total_samples = sum(sample_counts)
    reference_keys = set(client_updates[0].keys())

    for update in client_updates:
        if set(update.keys()) != reference_keys:
            raise ValueError("Model parameter keys must match.")

    global_model = {}

    for key in reference_keys:
        reference = np.asarray(client_updates[0][key])

        if not np.issubdtype(reference.dtype, np.floating):
            raise ValueError(f"Parameter '{key}' must be floating-point.")

        result = np.zeros_like(reference, dtype=np.float64)

        for update, count in zip(client_updates, sample_counts):
            tensor = np.asarray(update[key])

            if tensor.shape != reference.shape:
                raise ValueError(f"Shape mismatch for '{key}'.")

            if not np.issubdtype(tensor.dtype, np.floating):
                raise ValueError(f"Parameter '{key}' must be floating-point.")

            result += tensor.astype(np.float64) * (count / total_samples)

        global_model[key] = result.astype(reference.dtype)

    return global_model

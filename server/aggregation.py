
from typing import Dict, List, Tuple

import torch

from server.fedavg import fedavg


def aggregate_client_updates(
    client_updates: List[Dict],
) -> Tuple[Dict[str, torch.Tensor], int]:
    """
    Validate client updates and aggregate their model parameters.

    Each client update must contain:
        - client_id: Unique client identifier
        - model_weights: Model parameters (state_dict)
        - sample_count: Number of local training samples

    Returns:
        A tuple containing the global model and total sample count.
    """

    if not client_updates:
        raise ValueError("No client updates received.")

    model_updates = []
    sample_counts = []
    client_ids = set()

    for update in client_updates:

        if not isinstance(update, dict):
            raise ValueError("Each client update must be a dictionary.")

        required_fields = {
            "client_id",
            "model_weights",
            "sample_count",
        }

        if not required_fields.issubset(update.keys()):
            raise ValueError("Client update is missing required fields.")

        client_id = update["client_id"]
        model_weights = update["model_weights"]
        sample_count = update["sample_count"]

        if not isinstance(client_id, str) or not client_id.strip():
            raise ValueError("Invalid client ID.")

        if client_id in client_ids:
            raise ValueError(f"Duplicate client ID: {client_id}")

        client_ids.add(client_id)

        if not isinstance(model_weights, dict) or not model_weights:
            raise ValueError("Model weights must be a non-empty dictionary.")

        if isinstance(sample_count, bool) or not isinstance(sample_count, int):
            raise ValueError("Sample count must be an integer.")

        if sample_count <= 0:
            raise ValueError("Sample count must be positive.")

        model_updates.append(model_weights)
        sample_counts.append(sample_count)

    global_model = fedavg(model_updates, sample_counts)

    total_samples = sum(sample_counts)

    return global_model, total_samples

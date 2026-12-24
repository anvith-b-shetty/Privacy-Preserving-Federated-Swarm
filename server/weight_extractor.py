
from typing import Dict

import torch
from torch import nn


def extract_local_weights(
    model: nn.Module,
    client_id: str,
    sample_count: int,
) -> Dict:
    """
    Extract trained model weights and prepare
    a client update for federated aggregation.
    """

    if not isinstance(model, nn.Module):
        raise TypeError("model must be a PyTorch model.")

    if not isinstance(client_id, str) or not client_id.strip():
        raise ValueError("client_id must be a non-empty string.")

    if (
        isinstance(sample_count, bool)
        or not isinstance(sample_count, int)
        or sample_count <= 0
    ):
        raise ValueError("sample_count must be a positive integer.")

    model_weights = {
        key: tensor.detach().cpu().clone()
        for key, tensor in model.state_dict().items()
    }

    if not model_weights:
        raise ValueError("Model contains no weights to extract.")

    return {
        "client_id": client_id,
        "model_weights": model_weights,
        "sample_count": sample_count,
    }


from collections import OrderedDict
from typing import Dict

import torch
from torch import nn


def extract_model_weights(
    model: nn.Module,
) -> Dict[str, list]:
    """
    Extract model parameters as serializable Python lists.
    """

    weights = {}

    for name, parameter in model.state_dict().items():
        weights[name] = parameter.detach().cpu().tolist()

    return weights


def load_model_weights(
    model: nn.Module,
    weights: Dict[str, list],
) -> nn.Module:
    """
    Load received parameters into a PyTorch model.
    """

    current_state = model.state_dict()

    if set(weights.keys()) != set(current_state.keys()):
        raise ValueError("Model parameter keys do not match.")

    new_state = OrderedDict()

    for name, current_tensor in current_state.items():
        received_tensor = torch.tensor(
            weights[name],
            dtype=current_tensor.dtype,
        )

        if received_tensor.shape != current_tensor.shape:
            raise ValueError(
                f"Shape mismatch for parameter: {name}"
            )

        new_state[name] = received_tensor

    model.load_state_dict(new_state)

    return model

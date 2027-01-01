
import pytest
import torch

from shared.model import FederatedMLP
from shared.model_utils import (
    extract_model_weights,
    load_model_weights,
)


def test_extract_model_weights():
    model = FederatedMLP()

    weights = extract_model_weights(model)

    assert isinstance(weights, dict)
    assert len(weights) == 4

    for value in weights.values():
        assert isinstance(value, list)


def test_load_model_weights():
    model1 = FederatedMLP()
    weights = extract_model_weights(model1)

    model2 = FederatedMLP()
    load_model_weights(model2, weights)

    for key in model1.state_dict():
        assert torch.equal(
            model1.state_dict()[key],
            model2.state_dict()[key],
        )


def test_load_model_weights_rejects_missing_keys():
    model = FederatedMLP()
    weights = extract_model_weights(model)

    weights.pop("network.0.weight")

    with pytest.raises(ValueError, match="keys do not match"):
        load_model_weights(model, weights)


def test_load_model_weights_rejects_wrong_shape():
    model = FederatedMLP()
    weights = extract_model_weights(model)

    weights["network.0.weight"] = [[1.0, 2.0]]

    with pytest.raises(ValueError, match="Shape mismatch"):
        load_model_weights(model, weights)


def test_load_model_weights_rejects_extra_keys():
    model = FederatedMLP()
    weights = extract_model_weights(model)

    weights["unexpected.weight"] = [1.0]

    with pytest.raises(ValueError, match="keys do not match"):
        load_model_weights(model, weights)

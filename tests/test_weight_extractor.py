
import pytest
import torch
from torch import nn

from server.weight_extractor import extract_local_weights
from server.aggregation import aggregate_client_updates


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 1)


def test_extract_local_weights():
    model = SimpleModel()

    update = extract_local_weights(
        model=model,
        client_id="client_1",
        sample_count=100,
    )

    assert update["client_id"] == "client_1"
    assert update["sample_count"] == 100
    assert "linear.weight" in update["model_weights"]
    assert "linear.bias" in update["model_weights"]


def test_extracted_weights_are_tensors():
    model = SimpleModel()

    update = extract_local_weights(model, "client_1", 100)

    for tensor in update["model_weights"].values():
        assert isinstance(tensor, torch.Tensor)
        assert tensor.device.type == "cpu"


def test_extracted_weights_are_independent_copies():
    model = SimpleModel()

    original_weight = model.state_dict()["linear.weight"].clone()

    update = extract_local_weights(model, "client_1", 100)

    update["model_weights"]["linear.weight"][0][0] = 999.0

    assert torch.equal(
        model.state_dict()["linear.weight"],
        original_weight,
    )


def test_empty_client_id():
    model = SimpleModel()

    with pytest.raises(ValueError):
        extract_local_weights(model, "", 100)


def test_invalid_sample_count():
    model = SimpleModel()

    with pytest.raises(ValueError):
        extract_local_weights(model, "client_1", 0)


def test_negative_sample_count():
    model = SimpleModel()

    with pytest.raises(ValueError):
        extract_local_weights(model, "client_1", -10)


def test_non_integer_sample_count():
    model = SimpleModel()

    with pytest.raises(ValueError):
        extract_local_weights(model, "client_1", 10.5)


def test_invalid_model():
    with pytest.raises(TypeError):
        extract_local_weights("not a model", "client_1", 100)


def test_empty_model():
    class EmptyModel(nn.Module):
        def forward(self, x):
            return x

    model = EmptyModel()

    with pytest.raises(ValueError, match="no weights"):
        extract_local_weights(model, "client_1", 100)


def test_extracted_weights_work_with_aggregation():
    model1 = SimpleModel()
    model2 = SimpleModel()

    with torch.no_grad():
        model1.linear.weight.fill_(1.0)
        model1.linear.bias.fill_(2.0)

        model2.linear.weight.fill_(3.0)
        model2.linear.bias.fill_(4.0)

    update1 = extract_local_weights(
        model1,
        "client_1",
        100,
    )

    update2 = extract_local_weights(
        model2,
        "client_2",
        300,
    )

    global_model, total_samples = aggregate_client_updates(
        [update1, update2]
    )

    assert total_samples == 400

    assert torch.allclose(
        global_model["linear.weight"],
        torch.full((1, 2), 2.5),
    )

    assert torch.allclose(
        global_model["linear.bias"],
        torch.tensor([3.5]),
    )

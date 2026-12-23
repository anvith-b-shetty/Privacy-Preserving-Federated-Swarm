
import pytest
import torch

from server.aggregation import aggregate_client_updates


def create_update(client_id, weight, sample_count):
    return {
        "client_id": client_id,
        "model_weights": {
            "weight": torch.tensor([weight], dtype=torch.float32)
        },
        "sample_count": sample_count,
    }


def test_aggregate_valid_client_updates():
    updates = [
        create_update("client_1", 0.8, 100),
        create_update("client_2", 0.6, 200),
    ]

    global_model, total_samples = aggregate_client_updates(updates)

    assert torch.allclose(
        global_model["weight"],
        torch.tensor([0.6666667]),
        atol=1e-6,
    )
    assert total_samples == 300


def test_empty_client_updates():
    with pytest.raises(ValueError, match="No client updates"):
        aggregate_client_updates([])


def test_duplicate_client_ids():
    updates = [
        create_update("client_1", 0.8, 100),
        create_update("client_1", 0.6, 200),
    ]

    with pytest.raises(ValueError, match="Duplicate client ID"):
        aggregate_client_updates(updates)


def test_missing_required_field():
    updates = [
        {
            "client_id": "client_1",
            "model_weights": {"weight": torch.tensor([0.8])},
        }
    ]

    with pytest.raises(ValueError, match="missing required fields"):
        aggregate_client_updates(updates)


def test_invalid_sample_count():
    updates = [
        create_update("client_1", 0.8, 0),
    ]

    with pytest.raises(ValueError, match="Sample count must be positive"):
        aggregate_client_updates(updates)


def test_non_integer_sample_count():
    updates = [
        create_update("client_1", 0.8, 100.5),
    ]

    with pytest.raises(ValueError, match="must be an integer"):
        aggregate_client_updates(updates)

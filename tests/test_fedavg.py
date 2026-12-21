
import pytest
import torch

from server.fedavg import fedavg


def test_fedavg_two_clients():
    client_updates = [
        {"weight": torch.tensor([1.0, 2.0])},
        {"weight": torch.tensor([3.0, 4.0])},
    ]

    sample_counts = [1, 1]

    result = fedavg(client_updates, sample_counts)

    expected = torch.tensor([2.0, 3.0])

    assert torch.allclose(result["weight"], expected)


def test_fedavg_weighted_average():
    client_updates = [
        {"weight": torch.tensor([0.8])},
        {"weight": torch.tensor([0.6])},
        {"weight": torch.tensor([0.9])},
    ]

    sample_counts = [100, 200, 300]

    result = fedavg(client_updates, sample_counts)

    expected = torch.tensor([0.7666667])

    assert torch.allclose(result["weight"], expected, atol=1e-6)


def test_fedavg_multiple_parameters():
    client_updates = [
        {
            "weight": torch.tensor([1.0, 2.0]),
            "bias": torch.tensor([3.0]),
        },
        {
            "weight": torch.tensor([3.0, 4.0]),
            "bias": torch.tensor([5.0]),
        },
    ]

    sample_counts = [1, 1]

    result = fedavg(client_updates, sample_counts)

    assert torch.allclose(
        result["weight"], torch.tensor([2.0, 3.0])
    )
    assert torch.allclose(
        result["bias"], torch.tensor([4.0])
    )


def test_fedavg_empty_updates():
    with pytest.raises(ValueError):
        fedavg([], [])


def test_fedavg_mismatched_client_counts():
    updates = [{"weight": torch.tensor([1.0])}]

    with pytest.raises(ValueError):
        fedavg(updates, [1, 2])


def test_fedavg_zero_sample_count():
    updates = [{"weight": torch.tensor([1.0])}]

    with pytest.raises(ValueError):
        fedavg(updates, [0])


def test_fedavg_shape_mismatch():
    updates = [
        {"weight": torch.tensor([1.0, 2.0])},
        {"weight": torch.tensor([3.0])},
    ]

    with pytest.raises(ValueError):
        fedavg(updates, [1, 1])

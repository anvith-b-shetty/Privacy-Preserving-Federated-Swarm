
import numpy as np
import pytest

from server.fedavg_numpy import fedavg


def test_equal_weight_average():
    clients = [
        {"weight": np.array([1.0, 2.0])},
        {"weight": np.array([3.0, 4.0])}
    ]

    result = fedavg(clients, [1, 1])

    np.testing.assert_allclose(
        result["weight"], np.array([2.0, 3.0])
    )


def test_weighted_average():
    clients = [
        {"weight": np.array([0.8])},
        {"weight": np.array([0.6])},
        {"weight": np.array([0.9])}
    ]

    result = fedavg(clients, [100, 200, 300])

    expected = np.array([0.7833333])

    np.testing.assert_allclose(
        result["weight"], expected, atol=1e-6
    )


def test_multiple_parameters():
    clients = [
        {
            "weight": np.array([1.0, 2.0]),
            "bias": np.array([3.0])
        },
        {
            "weight": np.array([3.0, 4.0]),
            "bias": np.array([5.0])
        }
    ]

    result = fedavg(clients, [1, 1])

    np.testing.assert_allclose(
        result["weight"], np.array([2.0, 3.0])
    )
    np.testing.assert_allclose(
        result["bias"], np.array([4.0])
    )


def test_empty_updates():
    with pytest.raises(ValueError):
        fedavg([], [])


def test_mismatched_client_counts():
    clients = [{"weight": np.array([1.0])}]

    with pytest.raises(ValueError):
        fedavg(clients, [1, 2])


def test_zero_sample_count():
    clients = [{"weight": np.array([1.0])}]

    with pytest.raises(ValueError):
        fedavg(clients, [0])


def test_shape_mismatch():
    clients = [
        {"weight": np.array([1.0, 2.0])},
        {"weight": np.array([3.0])}
    ]

    with pytest.raises(ValueError):
        fedavg(clients, [1, 1])

import pytest

from server.aggregation import federated_average


def test_federated_average_two_clients():
    updates = [
        {
            "sample_count": 100,
            "parameters": {
                "weight": [0.12, 0.25],
                "bias": [0.05],
            },
        },
        {
            "sample_count": 150,
            "parameters": {
                "weight": [0.18, 0.30],
                "bias": [0.08],
            },
        },
    ]

    result = federated_average(updates)

    assert result["weight"] == pytest.approx([0.156, 0.28])
    assert result["bias"] == pytest.approx([0.068])


def test_federated_average_scalar_parameters():
    updates = [
        {"sample_count": 100, "parameters": {"weight": 2.0}},
        {"sample_count": 300, "parameters": {"weight": 4.0}},
    ]

    result = federated_average(updates)

    assert result["weight"] == pytest.approx(3.5)


def test_federated_average_single_client():
    updates = [
        {"sample_count": 50, "parameters": {"weight": [0.2, 0.4]}}
    ]

    result = federated_average(updates)

    assert result["weight"] == pytest.approx([0.2, 0.4])


def test_federated_average_empty_updates():
    with pytest.raises(ValueError, match="At least one"):
        federated_average([])


def test_federated_average_invalid_sample_count():
    updates = [
        {"sample_count": 0, "parameters": {"weight": [0.2]}}
    ]

    with pytest.raises(ValueError, match="positive integer"):
        federated_average(updates)


def test_federated_average_mismatched_parameter_keys():
    updates = [
        {"sample_count": 100, "parameters": {"weight": [0.2]}},
        {"sample_count": 100, "parameters": {"bias": [0.1]}},
    ]

    with pytest.raises(ValueError, match="identical parameter keys"):
        federated_average(updates)


def test_federated_average_mismatched_parameter_shapes():
    updates = [
        {"sample_count": 100, "parameters": {"weight": [0.2, 0.3]}},
        {"sample_count": 100, "parameters": {"weight": [0.4]}},
    ]

    with pytest.raises(ValueError, match="shapes"):
        federated_average(updates)


def test_federated_average_rejects_non_numeric_values():
    updates = [
        {"sample_count": 100, "parameters": {"weight": ["invalid"]}}
    ]

    with pytest.raises(ValueError, match="Invalid list parameter"):
        federated_average(updates)


def test_federated_average_rejects_boolean_values():
    updates = [
        {"sample_count": 100, "parameters": {"weight": True}}
    ]

    with pytest.raises(ValueError, match="Invalid numeric parameter"):
        federated_average(updates)


def test_federated_average_rejects_non_finite_values():
    updates = [
        {"sample_count": 100, "parameters": {"weight": [float("nan")]}}
    ]

    with pytest.raises(ValueError, match="Non-finite parameter value"):
        federated_average(updates)


def test_federated_average_rejects_scalar_list_mismatch():
    updates = [
        {"sample_count": 100, "parameters": {"weight": 0.2}},
        {"sample_count": 100, "parameters": {"weight": [0.4]}},
    ]

    with pytest.raises(ValueError, match="shapes"):
        federated_average(updates)

def test_federated_average_two_dimensional_weights():
    updates = [
        {
            "sample_count": 100,
            "parameters": {
                "weight": [[1.0, 2.0], [3.0, 4.0]]
            },
        },
        {
            "sample_count": 300,
            "parameters": {
                "weight": [[3.0, 4.0], [5.0, 8.0]]
            },
        },
    ]

    result = federated_average(updates)

    assert result["weight"][0] == pytest.approx([2.5, 3.5])
    assert result["weight"][1] == pytest.approx([4.5, 7.0])


def test_federated_average_nested_model_parameters():
    updates = [
        {
            "sample_count": 100,
            "parameters": {
                "network.0.weight": [[1.0, 2.0], [3.0, 4.0]],
                "network.0.bias": [1.0, 2.0],
            },
        },
        {
            "sample_count": 100,
            "parameters": {
                "network.0.weight": [[3.0, 4.0], [5.0, 6.0]],
                "network.0.bias": [3.0, 4.0],
            },
        },
    ]

    result = federated_average(updates)

    assert result["network.0.weight"][0] == pytest.approx([2.0, 3.0])
    assert result["network.0.weight"][1] == pytest.approx([4.0, 5.0])
    assert result["network.0.bias"] == pytest.approx([2.0, 3.0])


def test_federated_average_rejects_nested_shape_mismatch():
    updates = [
        {
            "sample_count": 100,
            "parameters": {
                "weight": [[1.0, 2.0], [3.0, 4.0]]
            },
        },
        {
            "sample_count": 100,
            "parameters": {
                "weight": [[1.0], [3.0]]
            },
        },
    ]

    with pytest.raises(ValueError, match="shapes"):
        federated_average(updates)


def test_federated_average_rejects_empty_nested_list():
    updates = [
        {
            "sample_count": 100,
            "parameters": {
                "weight": [[1.0, 2.0], []]
            },
        }
    ]

    with pytest.raises(ValueError, match="Invalid list parameter"):
        federated_average(updates)

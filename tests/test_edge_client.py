
import json
import pytest
import torch

from unittest.mock import MagicMock, patch

from clients import edge_client
from clients.edge_client import (
    create_client_model,
    extract_model_weights,
    load_global_model_into_client,
)


def test_send_request_success():
    mock_response = MagicMock()
    mock_response.__enter__.return_value.read.return_value = json.dumps(
        {"status": "healthy"}
    ).encode("utf-8")

    with patch(
        "clients.edge_client.urllib.request.urlopen",
        return_value=mock_response,
    ) as mock_urlopen:
        result = edge_client.send_request("GET", "/health")

    assert result["status"] == "healthy"
    mock_urlopen.assert_called_once()


def test_register_client():
    expected = {
        "message": "Client registered successfully",
        "client_id": edge_client.CLIENT_ID,
    }

    with patch(
        "clients.edge_client.send_request",
        return_value=expected,
    ) as mock_request:
        result = edge_client.register_client()

    assert result == expected
    mock_request.assert_called_once_with(
        "POST",
        "/clients/register",
        {"client_id": edge_client.CLIENT_ID},
    )


def test_start_round():
    with patch(
        "clients.edge_client.send_request",
        return_value={"round_id": 5},
    ):
        result = edge_client.start_round()

    assert result == 5


def test_submit_update():
    with patch(
        "clients.edge_client.send_request",
        return_value={"message": "Client update metadata received"},
    ) as mock_request:
        result = edge_client.submit_update(5)

    assert result is not None
    mock_request.assert_called_once_with(
        "POST",
        "/rounds/5/updates",
        {
            "client_id": edge_client.CLIENT_ID,
            "sample_count": 100,
            "parameter_keys": ["weight", "bias"],
        },
    )


def test_get_round_summary():
    expected = {
        "round_id": 5,
        "status": "running",
        "sample_count": 100,
    }

    with patch(
        "clients.edge_client.send_request",
        return_value=expected,
    ):
        result = edge_client.get_round_summary(5)

    assert result == expected


def test_start_round_failure():
    with patch(
        "clients.edge_client.send_request",
        return_value=None,
    ):
        try:
            edge_client.start_round()
            assert False, "Expected RuntimeError"
        except RuntimeError:
            pass


def test_get_global_model():
    expected = {
        "message": "Global model retrieved successfully",
        "round_id": 5,
        "client_id": edge_client.CLIENT_ID,
        "global_parameters": {
            "weight": [0.156, 0.28],
            "bias": [0.068],
        },
    }

    with patch(
        "clients.edge_client.send_request",
        return_value=expected,
    ) as mock_request:
        result = edge_client.get_global_model(5)

    assert result == expected
    mock_request.assert_called_once_with(
        "GET",
        f"/rounds/5/global-model?client_id={edge_client.CLIENT_ID}",
    )


def test_get_global_model_not_available():
    with patch(
        "clients.edge_client.send_request",
        return_value=None,
    ):
        result = edge_client.get_global_model(5)

    assert result is None


def test_get_global_model_connection_failure():
    with patch(
        "clients.edge_client.send_request",
        side_effect=ConnectionError("Server unavailable"),
    ):
        try:
            edge_client.get_global_model(5)
            assert False, "Expected ConnectionError"
        except ConnectionError:
            pass


def test_create_client_model():
    model = create_client_model()

    assert model is not None
    assert len(model.state_dict()) == 4


def test_load_global_model_into_client():
    source_model = create_client_model()
    global_parameters = extract_model_weights(source_model)

    client_model = create_client_model()

    response = {
        "global_parameters": global_parameters
    }

    result = load_global_model_into_client(
        client_model,
        response,
    )

    assert result is client_model

    for key in source_model.state_dict():
        assert torch.equal(
            source_model.state_dict()[key],
            client_model.state_dict()[key],
        )


def test_load_global_model_rejects_unavailable_response():
    model = create_client_model()

    with pytest.raises(
        ValueError,
        match="Global model response is unavailable",
    ):
        load_global_model_into_client(model, None)


def test_load_global_model_rejects_invalid_parameters():
    model = create_client_model()

    response = {
        "global_parameters": None
    }

    with pytest.raises(
        ValueError,
        match="Invalid global model parameters",
    ):
        load_global_model_into_client(model, response)


def test_submit_model_update():
    model = create_client_model()
    parameters = extract_model_weights(model)

    expected_response = {
        "message": "Model update received successfully",
        "round_id": 1,
        "client_id": edge_client.CLIENT_ID,
        "sample_count": 100,
        "parameter_keys": list(parameters.keys()),
    }

    with patch.object(
        edge_client,
        "send_request",
        return_value=expected_response,
    ) as mock_request:

        result = edge_client.submit_model_update(1, model)

    mock_request.assert_called_once_with(
        "POST",
        "/rounds/1/model-updates",
        {
            "client_id": edge_client.CLIENT_ID,
            "sample_count": 100,
            "parameters": parameters,
        },
    )

    assert result == expected_response


def test_submit_model_update_custom_sample_count():
    model = create_client_model()
    parameters = extract_model_weights(model)

    with patch.object(
        edge_client,
        "send_request",
        return_value={"message": "Model update received successfully"},
    ) as mock_request:

        edge_client.submit_model_update(2, model, sample_count=250)

    payload = mock_request.call_args.args[2]

    assert payload["sample_count"] == 250
    assert payload["parameters"] == parameters


def test_submit_model_update_uses_serializable_parameters():
    model = create_client_model()

    with patch.object(
        edge_client,
        "send_request",
        return_value={"message": "Model update received successfully"},
    ) as mock_request:

        edge_client.submit_model_update(3, model)

    payload = mock_request.call_args.args[2]

    assert isinstance(payload["parameters"], dict)

    for value in payload["parameters"].values():
        assert isinstance(value, list)


def test_train_and_submit_model(monkeypatch):
    import torch
    from clients import edge_client

    torch.manual_seed(42)

    model = edge_client.create_client_model()
    features = torch.randn(20, 10)
    labels = torch.randint(0, 2, (20,))

    captured = {}

    def mock_submit(round_id, model, sample_count=100):
        captured["round_id"] = round_id
        captured["sample_count"] = sample_count
        captured["parameters"] = (
            edge_client.extract_model_weights(model)
        )
        return {"message": "Model update received successfully"}

    monkeypatch.setattr(
        edge_client,
        "submit_model_update",
        mock_submit,
    )

    result = edge_client.train_and_submit_model(
        round_id=5,
        model=model,
        features=features,
        labels=labels,
        epochs=2,
    )

    assert result["training_result"]["samples_trained"] == 20
    assert result["training_result"]["epochs"] == 2
    assert captured["round_id"] == 5
    assert captured["sample_count"] == 20
    assert "network.0.weight" in captured["parameters"]
    assert result["submission_response"]["message"] == (
        "Model update received successfully"
    )

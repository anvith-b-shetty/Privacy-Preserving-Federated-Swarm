import json
from unittest.mock import MagicMock, patch

from clients import edge_client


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

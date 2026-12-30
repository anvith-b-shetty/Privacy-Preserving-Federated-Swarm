import pytest
from fastapi.testclient import TestClient

from server.api import app, workflow


@pytest.fixture(autouse=True)
def reset_workflow():
    workflow.clients.clear()
    workflow.rounds.clear()
    workflow.current_round = 0
    yield


@pytest.fixture
def client():
    return TestClient(app)


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_register_client(client):
    response = client.post(
        "/clients/register",
        json={"client_id": "client_1"},
    )

    assert response.status_code == 201
    assert response.json()["client_id"] == "client_1"


def test_duplicate_client_registration(client):
    payload = {"client_id": "client_1"}

    client.post("/clients/register", json=payload)
    response = client.post("/clients/register", json=payload)

    assert response.status_code == 409


def test_start_round(client):
    response = client.post("/rounds/start")

    assert response.status_code == 201
    assert response.json()["round_id"] == 1


def test_submit_client_update(client):
    client.post(
        "/clients/register",
        json={"client_id": "client_1"},
    )

    round_response = client.post("/rounds/start")
    round_id = round_response.json()["round_id"]

    response = client.post(
        f"/rounds/{round_id}/updates",
        json={
            "client_id": "client_1",
            "sample_count": 100,
            "parameter_keys": ["weight", "bias"],
        },
    )

    assert response.status_code == 201
    assert response.json()["sample_count"] == 100


def test_unknown_client_update(client):
    round_response = client.post("/rounds/start")
    round_id = round_response.json()["round_id"]

    response = client.post(
        f"/rounds/{round_id}/updates",
        json={
            "client_id": "unknown",
            "sample_count": 100,
            "parameter_keys": ["weight"],
        },
    )

    assert response.status_code == 400


def test_invalid_sample_count(client):
    client.post(
        "/clients/register",
        json={"client_id": "client_1"},
    )

    round_response = client.post("/rounds/start")
    round_id = round_response.json()["round_id"]

    response = client.post(
        f"/rounds/{round_id}/updates",
        json={
            "client_id": "client_1",
            "sample_count": 0,
            "parameter_keys": ["weight"],
        },
    )

    assert response.status_code == 422


def test_get_round_summary(client):
    client.post(
        "/clients/register",
        json={"client_id": "client_1"},
    )

    round_response = client.post("/rounds/start")
    round_id = round_response.json()["round_id"]

    client.post(
        f"/rounds/{round_id}/updates",
        json={
            "client_id": "client_1",
            "sample_count": 100,
            "parameter_keys": ["weight"],
        },
    )

    response = client.get(f"/rounds/{round_id}")

    assert response.status_code == 200
    assert response.json()["sample_count"] == 100


def test_unknown_round(client):
    response = client.get("/rounds/999")

    assert response.status_code == 404


def test_complete_round(client):
    client.post(
        "/clients/register",
        json={"client_id": "client_1"},
    )

    round_response = client.post("/rounds/start")
    round_id = round_response.json()["round_id"]

    client.post(
        f"/rounds/{round_id}/updates",
        json={
            "client_id": "client_1",
            "sample_count": 100,
            "parameter_keys": ["weight", "bias"],
        },
    )

    response = client.post(f"/rounds/{round_id}/complete")

    assert response.status_code == 200
    assert response.json()["status"] == "completed"

    summary = client.get(f"/rounds/{round_id}")

    assert summary.json()["status"] == "completed"


def test_complete_empty_round(client):
    round_response = client.post("/rounds/start")
    round_id = round_response.json()["round_id"]

    response = client.post(f"/rounds/{round_id}/complete")

    assert response.status_code == 409


def test_complete_unknown_round(client):
    response = client.post("/rounds/999/complete")

    assert response.status_code == 404




def test_submit_model_update(client):
    client.post(
        "/clients/register",
        json={"client_id": "client_1"},
    )

    round_response = client.post("/rounds/start")
    round_id = round_response.json()["round_id"]

    response = client.post(
        f"/rounds/{round_id}/model-updates",
        json={
            "client_id": "client_1",
            "sample_count": 100,
            "parameters": {
                "weight": [[0.12, 0.25]],
                "bias": [0.05],
            },
        },
    )

    assert response.status_code == 201
    assert response.json()["client_id"] == "client_1"
    assert response.json()["sample_count"] == 100
    assert response.json()["parameter_keys"] == ["weight", "bias"]


def test_model_update_unknown_client(client):
    round_response = client.post("/rounds/start")
    round_id = round_response.json()["round_id"]

    response = client.post(
        f"/rounds/{round_id}/model-updates",
        json={
            "client_id": "unknown_client",
            "sample_count": 100,
            "parameters": {"weight": [0.1]},
        },
    )

    assert response.status_code == 400


def test_duplicate_model_update_api(client):
    client.post(
        "/clients/register",
        json={"client_id": "client_1"},
    )

    round_response = client.post("/rounds/start")
    round_id = round_response.json()["round_id"]

    payload = {
        "client_id": "client_1",
        "sample_count": 100,
        "parameters": {"weight": [0.1]},
    }

    first_response = client.post(
        f"/rounds/{round_id}/model-updates",
        json=payload,
    )

    second_response = client.post(
        f"/rounds/{round_id}/model-updates",
        json=payload,
    )

    assert first_response.status_code == 201
    assert second_response.status_code == 400


def test_model_update_empty_parameters_api(client):
    client.post(
        "/clients/register",
        json={"client_id": "client_1"},
    )

    round_response = client.post("/rounds/start")
    round_id = round_response.json()["round_id"]

    response = client.post(
        f"/rounds/{round_id}/model-updates",
        json={
            "client_id": "client_1",
            "sample_count": 100,
            "parameters": {},
        },
    )

    assert response.status_code == 422


def test_aggregate_round_api_success(client):
    for client_id in ["client_1", "client_2"]:
        client.post(
            "/clients/register",
            json={"client_id": client_id},
        )

    round_id = client.post("/rounds/start").json()["round_id"]

    updates = [
        {
            "client_id": "client_1",
            "sample_count": 100,
            "parameters": {
                "weight": [0.12, 0.25],
                "bias": [0.05],
            },
        },
        {
            "client_id": "client_2",
            "sample_count": 150,
            "parameters": {
                "weight": [0.18, 0.30],
                "bias": [0.08],
            },
        },
    ]

    for update in updates:
        response = client.post(
            f"/rounds/{round_id}/model-updates",
            json=update,
        )
        assert response.status_code == 201

    complete_response = client.post(
        f"/rounds/{round_id}/complete"
    )
    assert complete_response.status_code == 200

    response = client.post(
        f"/rounds/{round_id}/aggregate"
    )

    assert response.status_code == 200

    result = response.json()["aggregated_parameters"]

    assert result["weight"] == pytest.approx([0.156, 0.28])
    assert result["bias"] == pytest.approx([0.068])


def test_aggregate_unknown_round_api(client):
    response = client.post("/rounds/999/aggregate")

    assert response.status_code == 404


def test_aggregate_running_round_api(client):
    round_id = client.post("/rounds/start").json()["round_id"]

    response = client.post(
        f"/rounds/{round_id}/aggregate"
    )

    assert response.status_code == 409


def test_aggregate_without_model_updates_api(client):
    client.post(
        "/clients/register",
        json={"client_id": "client_1"},
    )

    round_id = client.post("/rounds/start").json()["round_id"]

    client.post(
        f"/rounds/{round_id}/updates",
        json={
            "client_id": "client_1",
            "sample_count": 100,
            "parameter_keys": ["weight"],
        },
    )

    client.post(f"/rounds/{round_id}/complete")

    response = client.post(
        f"/rounds/{round_id}/aggregate"
    )

    assert response.status_code == 409


def test_duplicate_aggregation_api(client):
    client.post(
        "/clients/register",
        json={"client_id": "client_1"},
    )

    round_id = client.post("/rounds/start").json()["round_id"]

    client.post(
        f"/rounds/{round_id}/model-updates",
        json={
            "client_id": "client_1",
            "sample_count": 100,
            "parameters": {"weight": [0.2]},
        },
    )

    client.post(f"/rounds/{round_id}/complete")

    first_response = client.post(
        f"/rounds/{round_id}/aggregate"
    )

    second_response = client.post(
        f"/rounds/{round_id}/aggregate"
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 409

def test_get_global_model_api_success(client):
    client.post(
        "/clients/register",
        json={"client_id": "client_1"},
    )

    round_id = client.post("/rounds/start").json()["round_id"]

    client.post(
        f"/rounds/{round_id}/model-updates",
        json={
            "client_id": "client_1",
            "sample_count": 100,
            "parameters": {
                "weight": [0.12, 0.25],
                "bias": [0.05],
            },
        },
    )

    client.post(f"/rounds/{round_id}/complete")
    client.post(f"/rounds/{round_id}/aggregate")

    response = client.get(
        f"/rounds/{round_id}/global-model",
        params={"client_id": "client_1"},
    )

    assert response.status_code == 200
    assert response.json()["global_parameters"] == {
        "weight": [0.12, 0.25],
        "bias": [0.05],
    }

def test_get_global_model_unknown_client_api(client):
    client.post(
        "/clients/register",
        json={"client_id": "client_1"},
    )

    round_id = client.post("/rounds/start").json()["round_id"]

    client.post(
        f"/rounds/{round_id}/model-updates",
        json={
            "client_id": "client_1",
            "sample_count": 100,
            "parameters": {"weight": [0.2]},
        },
    )

    client.post(f"/rounds/{round_id}/complete")
    client.post(f"/rounds/{round_id}/aggregate")

    response = client.get(
        f"/rounds/{round_id}/global-model",
        params={"client_id": "unknown_client"},
    )

    assert response.status_code == 404

def test_get_global_model_unknown_round_api(client):
    client.post(
        "/clients/register",
        json={"client_id": "client_1"},
    )

    response = client.get(
        "/rounds/999/global-model",
        params={"client_id": "client_1"},
    )

    assert response.status_code == 404

def test_get_global_model_before_aggregation_api(client):
    client.post(
        "/clients/register",
        json={"client_id": "client_1"},
    )

    round_id = client.post("/rounds/start").json()["round_id"]

    response = client.get(
        f"/rounds/{round_id}/global-model",
        params={"client_id": "client_1"},
    )

    assert response.status_code == 409

def test_multiple_clients_retrieve_same_global_model_api(client):
    for client_id in ["client_1", "client_2"]:
        client.post(
            "/clients/register",
            json={"client_id": client_id},
        )

    round_id = client.post("/rounds/start").json()["round_id"]

    client.post(
        f"/rounds/{round_id}/model-updates",
        json={
            "client_id": "client_1",
            "sample_count": 100,
            "parameters": {"weight": [0.12]},
        },
    )

    client.post(
        f"/rounds/{round_id}/model-updates",
        json={
            "client_id": "client_2",
            "sample_count": 150,
            "parameters": {"weight": [0.18]},
        },
    )

    client.post(f"/rounds/{round_id}/complete")
    client.post(f"/rounds/{round_id}/aggregate")

    response1 = client.get(
        f"/rounds/{round_id}/global-model",
        params={"client_id": "client_1"},
    )

    response2 = client.get(
        f"/rounds/{round_id}/global-model",
        params={"client_id": "client_2"},
    )

    assert response1.status_code == 200
    assert response2.status_code == 200

    assert response1.json()["global_parameters"] == {"weight": [0.156]}
    assert response2.json()["global_parameters"] == {"weight": [0.156]}

import json
import os
import urllib.error
import urllib.request
import torch

from clients.local_trainer import train_local_model
from shared.model import FederatedMLP
from shared.model_utils import (
    extract_model_weights,
    load_model_weights,
)

SERVER_URL = os.getenv(
    "SERVER_URL",
    "http://localhost:8000",
).rstrip("/")

CLIENT_ID = os.getenv("CLIENT_ID", "edge-client-1")


def send_request(method, endpoint, payload=None):
    url = f"{SERVER_URL}{endpoint}"

    data = None
    headers = {}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method=method,
    )

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            result = json.loads(response.read().decode("utf-8"))
            print(f"[SUCCESS] {method} {endpoint}")
            print(json.dumps(result, indent=4))
            return result

    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8")

        if error.code == 409:
            print(f"[INFO] {method} {endpoint}: {details}")
        else:
            print(f"[HTTP ERROR] {error.code}: {details}")
            raise

        return None

    except urllib.error.URLError as error:
        print(f"[CONNECTION ERROR] {error.reason}")
        raise


def register_client():
    print(f"\nRegistering edge client: {CLIENT_ID}")

    result = send_request(
        "POST",
        "/clients/register",
        {"client_id": CLIENT_ID},
    )

    if result is None:
        print("[INFO] Client may already be registered.")

    return result


def start_round():
    print("\nStarting federated training round...")

    result = send_request(
        "POST",
        "/rounds/start",
    )

    if result is None:
        raise RuntimeError("Could not start federated round.")

    return result["round_id"]


def submit_update(round_id):
    print("\nSubmitting client update metadata...")

    return send_request(
        "POST",
        f"/rounds/{round_id}/updates",
        {
            "client_id": CLIENT_ID,
            "sample_count": 100,
            "parameter_keys": ["weight", "bias"],
        },
    )


def submit_model_update(round_id, model, sample_count=100):
    """Submit actual PyTorch model parameters to the federated server."""

    print("\nExtracting local PyTorch model weights...")

    parameters = extract_model_weights(model)

    print("[SUCCESS] Model weights extracted.")

    print("\nSubmitting PyTorch model update...")

    payload = {
        "client_id": CLIENT_ID,
        "sample_count": sample_count,
        "parameters": parameters,
    }

    return send_request(
        "POST",
        f"/rounds/{round_id}/model-updates",
        payload,
    )


def get_round_summary(round_id):
    print("\nRetrieving federated round summary...")

    return send_request(
        "GET",
        f"/rounds/{round_id}",
    )


def get_global_model(round_id):
    """Retrieve the aggregated global model from the federated server."""

    print("\nRetrieving aggregated global model...")

    return send_request(
        "GET",
        f"/rounds/{round_id}/global-model?client_id={CLIENT_ID}",
    )


def create_client_model():
    """Initialize the local PyTorch model for an edge client."""

    print("\nInitializing local PyTorch model...")

    model = FederatedMLP()

    print("[SUCCESS] Local PyTorch model initialized.")

    return model


def train_client_model(
    model,
    features,
    labels,
    epochs=5,
    batch_size=16,
    learning_rate=0.01,
):
    """Train the edge client's model using its local dataset."""

    print("\nStarting local model training...")

    result = train_local_model(
        model=model,
        features=features,
        labels=labels,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )

    print("\n[SUCCESS] Local training completed.")
    print(f"Samples trained: {result['samples_trained']}")
    print(f"Final training loss: {result['final_loss']:.4f}")

    return result


def train_and_submit_model(
    round_id,
    model,
    features,
    labels,
    epochs=5,
    batch_size=16,
    learning_rate=0.01,
):
    """Train locally and submit the trained model to the server."""

    training_result = train_client_model(
        model=model,
        features=features,
        labels=labels,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )

    response = submit_model_update(
        round_id=round_id,
        model=model,
        sample_count=len(features),
    )

    return {
        "training_result": training_result,
        "submission_response": response,
    }


def load_global_model_into_client(model, global_response):
    """Load received global parameters into the local PyTorch model."""

    if global_response is None:
        raise ValueError("Global model response is unavailable.")

    global_parameters = global_response.get("global_parameters")

    if not isinstance(global_parameters, dict):
        raise ValueError("Invalid global model parameters.")

    load_model_weights(model, global_parameters)

    print("[SUCCESS] Global model loaded into local PyTorch model.")

    return model


def main():
    print("========================================")
    print(" Federated Edge Client")
    print("========================================")

    print(f"Server: {SERVER_URL}")

    health = send_request("GET", "/health")

    if health is None or health.get("status") != "healthy":
        raise RuntimeError("Federated server is not healthy.")

    register_client()

    # Initialize local model
    model = create_client_model()

    # Create local training data
    features = torch.randn(100, 10)
    labels = torch.randint(0, 2, (100,))

    # Start federated round
    round_id = start_round()

    # Train locally and submit model parameters
    result = train_and_submit_model(
        round_id=round_id,
        model=model,
        features=features,
        labels=labels,
        epochs=5,
        batch_size=16,
        learning_rate=0.01,
    )

    get_round_summary(round_id)

    print("\n========================================")
    print(" Edge Client Workflow Completed")
    print("========================================")


if __name__ == "__main__":
    main()

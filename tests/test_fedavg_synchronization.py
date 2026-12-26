
import torch
from torch import nn

from server.coordinator import FederatedCoordinator
from server.weight_extractor import extract_local_weights


def create_model(weight, bias):
    model = nn.Linear(1, 1)

    with torch.no_grad():
        model.weight.fill_(weight)
        model.bias.fill_(bias)

    return model


def test_clients_synchronize_with_global_model():
    # Two clients begin with different local models.
    client_1 = create_model(1.0, 2.0)
    client_2 = create_model(3.0, 4.0)

    # Prepare local updates for the federated server.
    update_1 = extract_local_weights(
        client_1, "client_1", 100
    )
    update_2 = extract_local_weights(
        client_2, "client_2", 300
    )

    # Aggregate client updates using FedAvg.
    coordinator = FederatedCoordinator()
    coordinator.run_round([update_1, update_2])

    # Obtain the global model package.
    package = coordinator.get_global_model_package()

    assert package["round_number"] == 1
    assert package["total_samples"] == 400

    # Simulate two clients receiving the global model.
    synchronized_client_1 = create_model(0.0, 0.0)
    synchronized_client_2 = create_model(0.0, 0.0)

    synchronized_client_1.load_state_dict(
        package["model_weights"]
    )
    synchronized_client_2.load_state_dict(
        package["model_weights"]
    )

    # Verify both clients have identical global parameters.
    for key in package["model_weights"]:
        assert torch.equal(
            synchronized_client_1.state_dict()[key],
            synchronized_client_2.state_dict()[key],
        )

    # Verify the weighted global model values.
    assert torch.allclose(
        synchronized_client_1.weight,
        torch.tensor([[2.5]])
    )

    assert torch.allclose(
        synchronized_client_1.bias,
        torch.tensor([3.5])
    )


def test_synchronized_clients_match_server_model():
    coordinator = FederatedCoordinator()

    client_1 = create_model(2.0, 3.0)
    client_2 = create_model(4.0, 5.0)

    updates = [
        extract_local_weights(client_1, "client_1", 100),
        extract_local_weights(client_2, "client_2", 100),
    ]

    coordinator.run_round(updates)

    global_package = coordinator.get_global_model_package()

    receiving_client = create_model(0.0, 0.0)
    receiving_client.load_state_dict(
        global_package["model_weights"]
    )

    server_model = coordinator.get_global_model()

    for key, value in receiving_client.state_dict().items():
        assert torch.equal(value, server_model[key])

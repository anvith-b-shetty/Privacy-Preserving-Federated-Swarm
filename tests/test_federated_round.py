
import torch
from torch import nn

from server.weight_extractor import extract_local_weights
from server.coordinator import FederatedCoordinator


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 1)


def create_trained_model(weight_value, bias_value):
    model = SimpleModel()

    with torch.no_grad():
        model.linear.weight.fill_(weight_value)
        model.linear.bias.fill_(bias_value)

    return model


def test_complete_federated_learning_round():
    # Step 1: Create locally trained client models
    client_model_1 = create_trained_model(1.0, 2.0)
    client_model_2 = create_trained_model(3.0, 4.0)

    # Step 2: Extract local model weights
    update_1 = extract_local_weights(
        client_model_1,
        "client_1",
        100,
    )

    update_2 = extract_local_weights(
        client_model_2,
        "client_2",
        300,
    )

    # Step 3: Initialize the federated coordinator
    coordinator = FederatedCoordinator()

    # Step 4: Run federated aggregation
    global_model = coordinator.run_round(
        [update_1, update_2]
    )

    # Step 5: Verify weighted global model
    assert torch.allclose(
        global_model["linear.weight"],
        torch.full((1, 2), 2.5),
    )

    assert torch.allclose(
        global_model["linear.bias"],
        torch.tensor([3.5]),
    )

    # Step 6: Verify round information
    info = coordinator.get_round_info()

    assert info["current_round"] == 1
    assert info["total_samples"] == 400


def test_global_model_distribution_after_round():
    model_1 = create_trained_model(1.0, 2.0)
    model_2 = create_trained_model(3.0, 4.0)

    updates = [
        extract_local_weights(model_1, "client_1", 100),
        extract_local_weights(model_2, "client_2", 300),
    ]

    coordinator = FederatedCoordinator()
    coordinator.run_round(updates)

    package = coordinator.get_global_model_package()

    assert package["round_number"] == 1
    assert package["total_samples"] == 400

    assert torch.allclose(
        package["model_weights"]["linear.weight"],
        torch.full((1, 2), 2.5),
    )


def test_multiple_federated_rounds():
    coordinator = FederatedCoordinator()

    first_updates = [
        extract_local_weights(
            create_trained_model(1.0, 2.0),
            "client_1",
            100,
        ),
        extract_local_weights(
            create_trained_model(3.0, 4.0),
            "client_2",
            300,
        ),
    ]

    second_updates = [
        extract_local_weights(
            create_trained_model(2.0, 3.0),
            "client_1",
            100,
        ),
        extract_local_weights(
            create_trained_model(4.0, 5.0),
            "client_2",
            300,
        ),
    ]

    coordinator.run_round(first_updates)
    global_model = coordinator.run_round(second_updates)

    assert coordinator.current_round == 2

    assert torch.allclose(
        global_model["linear.weight"],
        torch.full((1, 2), 3.5),
    )

    assert torch.allclose(
        global_model["linear.bias"],
        torch.tensor([4.5]),
    )

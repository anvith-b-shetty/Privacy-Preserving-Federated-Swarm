
import pytest
import torch

from server.coordinator import FederatedCoordinator


def create_update(client_id, weight, sample_count):
    return {
        "client_id": client_id,
        "model_weights": {
            "weight": torch.tensor([weight], dtype=torch.float32)
        },
        "sample_count": sample_count,
    }


def test_initial_coordinator_state():
    coordinator = FederatedCoordinator()

    assert coordinator.current_round == 0
    assert coordinator.total_samples == 0

    with pytest.raises(ValueError, match="not initialized"):
        coordinator.get_global_model()


def test_run_first_federated_round():
    coordinator = FederatedCoordinator()

    updates = [
        create_update("client_1", 0.8, 100),
        create_update("client_2", 0.6, 200),
    ]

    global_model = coordinator.run_round(updates)

    assert torch.allclose(
        global_model["weight"],
        torch.tensor([0.6666667]),
        atol=1e-6,
    )
    assert coordinator.current_round == 1
    assert coordinator.total_samples == 300


def test_run_multiple_federated_rounds():
    coordinator = FederatedCoordinator()

    first_updates = [
        create_update("client_1", 0.8, 100),
        create_update("client_2", 0.6, 200),
    ]

    second_updates = [
        create_update("client_1", 0.9, 100),
        create_update("client_2", 0.7, 200),
    ]

    coordinator.run_round(first_updates)
    global_model = coordinator.run_round(second_updates)

    assert torch.allclose(
        global_model["weight"],
        torch.tensor([0.7666667]),
        atol=1e-6,
    )
    assert coordinator.current_round == 2


def test_get_global_model_returns_copy():
    coordinator = FederatedCoordinator()

    coordinator.run_round([
        create_update("client_1", 0.8, 100)
    ])

    retrieved_model = coordinator.get_global_model()
    retrieved_model["weight"][0] = 99.0

    original_model = coordinator.get_global_model()

    assert original_model["weight"].item() == pytest.approx(0.8)


def test_invalid_round_does_not_increment_counter():
    coordinator = FederatedCoordinator()

    with pytest.raises(ValueError):
        coordinator.run_round([])

    assert coordinator.current_round == 0


def test_get_round_info():
    coordinator = FederatedCoordinator()

    coordinator.run_round([
        create_update("client_1", 0.8, 100),
        create_update("client_2", 0.6, 200),
    ])

    info = coordinator.get_round_info()

    assert info == {
        "current_round": 1,
        "total_samples": 300,
    }


def test_get_global_model_package():
    coordinator = FederatedCoordinator()

    coordinator.run_round([
        create_update("client_1", 0.8, 100),
        create_update("client_2", 0.6, 200),
    ])

    package = coordinator.get_global_model_package()

    assert package["round_number"] == 1
    assert package["total_samples"] == 300

    assert torch.allclose(
        package["model_weights"]["weight"],
        torch.tensor([0.6666667]),
        atol=1e-6,
    )


def test_global_model_package_returns_independent_copy():
    coordinator = FederatedCoordinator()

    coordinator.run_round([
        create_update("client_1", 0.8, 100)
    ])

    package = coordinator.get_global_model_package()

    package["model_weights"]["weight"][0] = 99.0

    original_model = coordinator.get_global_model()

    assert original_model["weight"].item() == pytest.approx(0.8)

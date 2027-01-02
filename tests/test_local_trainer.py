
import pytest
import torch

from clients.local_trainer import train_local_model
from shared.model import FederatedMLP


@pytest.fixture
def training_data():
    torch.manual_seed(42)

    features = torch.randn(100, 10)
    labels = torch.randint(0, 2, (100,))

    return features, labels


def test_local_training_updates_model_weights(training_data):
    features, labels = training_data
    model = FederatedMLP()

    initial_weights = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    result = train_local_model(
        model,
        features,
        labels,
        epochs=5,
    )

    weights_changed = any(
        not torch.equal(initial_weights[name], parameter)
        for name, parameter in model.named_parameters()
    )

    assert weights_changed
    assert result["samples_trained"] == 100
    assert result["epochs"] == 5


def test_local_training_returns_loss_history(training_data):
    features, labels = training_data
    model = FederatedMLP()

    result = train_local_model(
        model,
        features,
        labels,
        epochs=3,
    )

    assert len(result["epoch_losses"]) == 3
    assert result["final_loss"] == result["epoch_losses"][-1]


def test_local_training_rejects_invalid_epochs(training_data):
    features, labels = training_data
    model = FederatedMLP()

    with pytest.raises(ValueError, match="Epochs must be positive"):
        train_local_model(model, features, labels, epochs=0)


def test_local_training_rejects_invalid_batch_size(training_data):
    features, labels = training_data
    model = FederatedMLP()

    with pytest.raises(ValueError, match="Batch size must be positive"):
        train_local_model(
            model,
            features,
            labels,
            batch_size=0,
        )


def test_local_training_rejects_empty_dataset():
    model = FederatedMLP()

    features = torch.empty((0, 10))
    labels = torch.empty((0,), dtype=torch.long)

    with pytest.raises(ValueError, match="Training dataset cannot be empty"):
        train_local_model(model, features, labels)

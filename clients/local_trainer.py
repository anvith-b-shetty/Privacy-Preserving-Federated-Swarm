
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from shared.model import FederatedMLP


def train_local_model(
    model: FederatedMLP,
    features: torch.Tensor,
    labels: torch.Tensor,
    epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 0.01,
) -> dict:
    """
    Train a PyTorch model using locally available client data.
    """

    if epochs <= 0:
        raise ValueError("Epochs must be positive.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    if features.size(0) == 0:
        raise ValueError("Training dataset cannot be empty.")

    dataset = TensorDataset(features, labels)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
    )

    model.train()
    epoch_losses = []

    for epoch in range(epochs):
        total_loss = 0.0

        for batch_features, batch_labels in loader:
            optimizer.zero_grad()

            predictions = model(batch_features)
            loss = criterion(predictions, batch_labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(loader)
        epoch_losses.append(average_loss)

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"- Loss: {average_loss:.4f}"
        )

    return {
        "epochs": epochs,
        "final_loss": epoch_losses[-1],
        "epoch_losses": epoch_losses,
        "samples_trained": len(dataset),
    }

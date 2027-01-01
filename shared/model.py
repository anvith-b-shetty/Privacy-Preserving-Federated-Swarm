
import torch
import torch.nn as nn


class FederatedMLP(nn.Module):
    """
    Shared neural network model for federated learning clients.
    """

    def __init__(
        self,
        input_features: int = 10,
        hidden_features: int = 16,
        output_features: int = 2,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, output_features),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)

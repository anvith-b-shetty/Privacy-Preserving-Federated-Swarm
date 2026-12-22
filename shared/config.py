
from dataclasses import dataclass


@dataclass(frozen=True)
class FederatedConfig:
    num_clients: int = 5
    local_epochs: int = 2
    learning_rate: float = 0.01
    min_clients_per_round: int = 2
    total_rounds: int = 10
    aggregation_algorithm: str = "FedAvg"

    def __post_init__(self):
        if self.num_clients <= 0:
            raise ValueError("Number of clients must be positive.")

        if self.local_epochs <= 0:
            raise ValueError("Local epochs must be positive.")

        if self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if not 1 <= self.min_clients_per_round <= self.num_clients:
            raise ValueError(
                "Minimum clients must be between 1 and num_clients."
            )

        if self.total_rounds <= 0:
            raise ValueError("Total rounds must be positive.")


DEFAULT_CONFIG = FederatedConfig()

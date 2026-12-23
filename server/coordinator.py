
from typing import Dict, List, Optional

import torch

from server.aggregation import aggregate_client_updates


class FederatedCoordinator:
    """
    Coordinates federated learning rounds and maintains
    the latest global model.
    """

    def __init__(self):
        self.global_model: Optional[Dict[str, torch.Tensor]] = None
        self.current_round = 0
        self.total_samples = 0

    def run_round(
        self,
        client_updates: List[Dict],
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate client updates and update the global model.
        """

        global_model, total_samples = aggregate_client_updates(
            client_updates
        )

        self.global_model = global_model
        self.total_samples = total_samples
        self.current_round += 1

        return self.get_global_model()

    def get_global_model(self) -> Dict[str, torch.Tensor]:
        """
        Return a copy of the latest global model.
        """

        if self.global_model is None:
            raise ValueError("Global model is not initialized.")

        return {
            key: tensor.clone()
            for key, tensor in self.global_model.items()
        }

    def get_global_model_package(self) -> Dict:
        """
        Prepare the latest global model for distribution
        to participating edge clients.
        """

        if self.global_model is None:
            raise ValueError("Global model is not initialized.")

        return {
            "round_number": self.current_round,
            "total_samples": self.total_samples,
            "model_weights": self.get_global_model(),
        }

    def get_round_info(self) -> Dict[str, int]:
        """
        Return information about the latest federated round.
        """

        return {
            "current_round": self.current_round,
            "total_samples": self.total_samples,
        }


from copy import deepcopy
from threading import RLock
from datetime import datetime, timezone

from server.aggregation import federated_average

from shared.schemas import (
    ClientInfo,
    ClientUpdateInfo,
    ModelUpdate,
    RoundInfo,
    RoundStatus,
)


class WorkflowState:
    """Manage clients and federated training round metadata and updates."""

    def __init__(self):
        self.clients: dict[str, ClientInfo] = {}
        self.rounds: dict[int, RoundInfo] = {}
        self.current_round = 0
        self._lock = RLock()

    def register_client(self, client_id: str) -> None:
        if not client_id or not client_id.strip():
            raise ValueError("Client ID cannot be empty.")

        with self._lock:
            if client_id in self.clients:
                raise ValueError(f"Client {client_id} is already registered.")

            self.clients[client_id] = ClientInfo(client_id=client_id)

    def start_round(self) -> int:
        with self._lock:
            if any(
                round_info.status == RoundStatus.RUNNING
                for round_info in self.rounds.values()
            ):
                raise RuntimeError("A training round is already running.")

            self.current_round += 1

            self.rounds[self.current_round] = RoundInfo(
                round_id=self.current_round,
                status=RoundStatus.RUNNING,
            )

            return self.current_round

    def record_client_update(
        self,
        round_id: int,
        client_id: str,
        sample_count: int,
        parameter_keys: tuple[str, ...],
    ) -> None:
        with self._lock:
            if client_id not in self.clients:
                raise ValueError(f"Unknown client: {client_id}")

            if round_id not in self.rounds:
                raise ValueError(f"Unknown round: {round_id}")

            round_info = self.rounds[round_id]

            if round_info.status != RoundStatus.RUNNING:
                raise RuntimeError("Round is not running.")

            if client_id in round_info.updates:
                raise ValueError("Client has already submitted an update.")

            if sample_count <= 0:
                raise ValueError("Sample count must be positive.")

            if not parameter_keys:
                raise ValueError("Parameter keys cannot be empty.")

            round_info.updates[client_id] = ClientUpdateInfo(
                client_id=client_id,
                sample_count=sample_count,
                parameter_keys=parameter_keys,
            )

    def record_model_update(
        self,
        round_id: int,
        client_id: str,
        sample_count: int,
        parameters: dict,
    ) -> None:
        """Store actual model parameters submitted by an edge client."""

        with self._lock:
            if client_id not in self.clients:
                raise ValueError(f"Unknown client: {client_id}")

            if round_id not in self.rounds:
                raise ValueError(f"Unknown round: {round_id}")

            round_info = self.rounds[round_id]

            if round_info.status != RoundStatus.RUNNING:
                raise RuntimeError("Round is not running.")

            if client_id in round_info.model_updates:
                raise ValueError(
                    "Client has already submitted a model update."
                )

            if sample_count <= 0:
                raise ValueError("Sample count must be positive.")

            if not isinstance(parameters, dict) or not parameters:
                raise ValueError(
                    "Model parameters must be a non-empty dictionary."
                )

            round_info.model_updates[client_id] = ModelUpdate(
                client_id=client_id,
                round_id=round_id,
                sample_count=sample_count,
                parameters=parameters,
            )

    def complete_round(self, round_id: int) -> None:
        with self._lock:
            if round_id not in self.rounds:
                raise ValueError(f"Unknown round: {round_id}")

            round_info = self.rounds[round_id]

            if round_info.status != RoundStatus.RUNNING:
                raise RuntimeError("Round is not running.")

            if not round_info.updates and not round_info.model_updates:
                raise RuntimeError("Cannot complete a round without updates.")

            round_info.status = RoundStatus.COMPLETED
            round_info.completed_at = datetime.now(timezone.utc)

    def aggregate_round(self, round_id: int) -> dict:
        """Aggregate submitted client model updates using FedAvg."""

        with self._lock:
            if round_id not in self.rounds:
                raise ValueError(f"Unknown round: {round_id}")

            round_info = self.rounds[round_id]

            if round_info.status != RoundStatus.COMPLETED:
                raise RuntimeError(
                    "Round must be completed before aggregation."
                )

            if not round_info.model_updates:
                raise RuntimeError(
                    "Cannot aggregate a round without model updates."
                )

            if round_info.aggregated_parameters is not None:
                raise RuntimeError(
                    "Round has already been aggregated."
                )

            model_updates = [
                {
                    "sample_count": update.sample_count,
                    "parameters": update.parameters,
                }
                for update in round_info.model_updates.values()
            ]

            aggregated_parameters = federated_average(model_updates)

            round_info.aggregated_parameters = aggregated_parameters

            return aggregated_parameters.copy()

    def get_global_model(
        self,
        round_id: int,
        client_id: str,
    ) -> dict:
        """Return aggregated global model parameters to a registered client."""

        with self._lock:
            if client_id not in self.clients:
                raise ValueError(f"Unknown client: {client_id}")

            if round_id not in self.rounds:
                raise ValueError(f"Unknown round: {round_id}")

            round_info = self.rounds[round_id]

            if round_info.aggregated_parameters is None:
                raise RuntimeError(
                    "Global model is not available. "
                    "Complete aggregation first."
                )

            return deepcopy(round_info.aggregated_parameters)

    def get_round_summary(self, round_id: int) -> dict:
        with self._lock:
            if round_id not in self.rounds:
                raise ValueError(f"Unknown round: {round_id}")

            round_info = self.rounds[round_id]

            return {
                "round_id": round_info.round_id,
                "status": round_info.status.value,
                "submitted_clients": list(round_info.updates.keys()),
                "total_clients": len(self.clients),
                "sample_count": sum(
                    update.sample_count
                    for update in round_info.updates.values()
                ),
                "model_update_clients": list(
                    round_info.model_updates.keys()
                ),
                "model_update_sample_count": sum(
                    update.sample_count
                    for update in round_info.model_updates.values()
                ),
            }

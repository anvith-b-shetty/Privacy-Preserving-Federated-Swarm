from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Tuple


class RoundStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ClientInfo:
    client_id: str
    registered_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


@dataclass
class ClientUpdateInfo:
    client_id: str
    sample_count: int
    parameter_keys: Tuple[str, ...]
    submitted_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


@dataclass
class ModelUpdate:
    client_id: str
    round_id: int
    sample_count: int
    parameters: dict[str, Any]
    submitted_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


@dataclass
class RoundInfo:
    round_id: int
    status: RoundStatus = RoundStatus.PENDING
    updates: dict[str, ClientUpdateInfo] = field(default_factory=dict)
    model_updates: dict[str, ModelUpdate] = field(default_factory=dict)
    aggregated_parameters: dict[str, Any] | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
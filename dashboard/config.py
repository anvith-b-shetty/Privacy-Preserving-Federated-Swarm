"""Configuration for the federated swarm monitoring dashboard."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DashboardConfig:
    """Runtime settings loaded from environment variables with safe defaults."""

    app_title: str = "Federated Swarm Intelligence Dashboard"
    api_base_url: str = os.getenv("FL_SERVER_API_URL", "http://localhost:8000").rstrip("/")
    api_timeout_sec: float = float(os.getenv("FL_API_TIMEOUT_SEC", "2.0"))
    telemetry_file: Path = Path(
        os.getenv("FL_TELEMETRY_FILE", str(PROJECT_ROOT / "logs" / "telemetry.json"))
    )
    events_log_file: Path = Path(
        os.getenv("FL_EVENTS_LOG_FILE", str(PROJECT_ROOT / "logs" / "events.jsonl"))
    )
    heartbeat_timeout_sec: float = float(os.getenv("FL_HEARTBEAT_TIMEOUT_SEC", "30.0"))
    sample_telemetry_file: Path = PROJECT_ROOT / "dashboard" / "sample_data" / "sample_telemetry.json"
    contract_schema_file: Path = PROJECT_ROOT / "docs" / "dashboard-data-contract.json"
    default_refresh_sec: int = int(os.getenv("FL_DASHBOARD_REFRESH_SEC", "10"))


DEFAULT_CONFIG = DashboardConfig()

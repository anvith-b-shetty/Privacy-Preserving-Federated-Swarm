"""Telemetry loading, schema validation, KPI computation, and filtering helpers.

This module intentionally has zero Streamlit dependency so it can be unit-tested
directly and reused by future monitoring or reporting scripts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import jsonschema
import pandas as pd

from dashboard.config import DEFAULT_CONFIG, DashboardConfig

FORBIDDEN_TOP_LEVEL_KEYS = {"raw_data", "raw_samples", "secret_key", "private_key", "gradients"}
CLIENT_STATUS_OPTIONS = ("online", "training", "idle", "timeout", "quarantined", "offline")
LOG_LEVEL_OPTIONS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


@dataclass
class TelemetryBundle:
    """Validated telemetry snapshot along with source metadata and warnings."""

    data: dict[str, Any]
    source: str
    warnings: list[str] = field(default_factory=list)

    @property
    def training_rounds(self) -> list[dict[str, Any]]:
        return self.data.get("training_rounds", [])

    @property
    def clients(self) -> list[dict[str, Any]]:
        return self.data.get("clients", [])

    @property
    def security_events(self) -> list[dict[str, Any]]:
        return self.data.get("security_events", [])

    @property
    def logs(self) -> list[dict[str, Any]]:
        return self.data.get("logs", [])


def empty_snapshot() -> dict[str, Any]:
    """Return a minimal empty structure conforming to the contract shape."""
    return {
        "schema_version": "1.0.0",
        "generated_at": "",
        "run_id": "none",
        "training_rounds": [],
        "clients": [],
        "security_events": [],
        "logs": [],
    }


def load_contract_schema(schema_path: Path | None = None) -> dict[str, Any]:
    """Load the JSON Schema Draft 2020-12 dashboard data contract."""
    path = schema_path or DEFAULT_CONFIG.contract_schema_file
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_telemetry_payload(
    payload: Any,
    schema: dict[str, Any] | None = None,
) -> list[str]:
    """Validate a telemetry snapshot against the contract schema.

    Returns a list of validation error messages (empty list means valid).
    """
    if not isinstance(payload, dict):
        return ["Telemetry payload must be a JSON object."]

    exposed = FORBIDDEN_TOP_LEVEL_KEYS.intersection(payload.keys())
    if exposed:
        return [f"Forbidden privacy-sensitive key(s) present: {', '.join(sorted(exposed))}"]

    active_schema = schema if schema is not None else load_contract_schema()
    validator = jsonschema.Draft202012Validator(active_schema)
    errors = sorted(validator.iter_errors(payload), key=lambda err: list(err.path))
    return [
        f"{'.'.join(str(p) for p in err.path) or '<root>'}: {err.message}"
        for err in errors
    ]


def load_telemetry_from_file(
    file_path: Path,
    schema: dict[str, Any] | None = None,
) -> TelemetryBundle:
    """Load and validate telemetry from a local JSON file."""
    with file_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    errors = validate_telemetry_payload(payload, schema=schema)
    if errors:
        return TelemetryBundle(
            data=empty_snapshot(),
            source=f"Invalid File ({file_path.name})",
            warnings=[f"Telemetry validation failed for {file_path.name}: {err}" for err in errors[:5]],
        )
    return TelemetryBundle(data=payload, source=f"File ({file_path.name})")


def load_telemetry_from_api(
    config: DashboardConfig = DEFAULT_CONFIG,
    schema: dict[str, Any] | None = None,
) -> TelemetryBundle:
    """Attempt to assemble telemetry from the federated server FastAPI endpoints."""
    base = config.api_base_url
    timeout = config.api_timeout_sec
    with httpx.Client(timeout=timeout) as client:
        rounds_resp = client.get(f"{base}/metrics/rounds")
        clients_resp = client.get(f"{base}/clients")
        events_resp = client.get(f"{base}/security/events")
        logs_resp = client.get(f"{base}/logs")

    for resp in (rounds_resp, clients_resp, events_resp, logs_resp):
        resp.raise_for_status()

    rounds = rounds_resp.json()
    payload = {
        "schema_version": "1.0.0",
        "generated_at": rounds[-1]["timestamp"] if rounds else "1970-01-01T00:00:00Z",
        "run_id": "live",
        "training_rounds": rounds,
        "clients": clients_resp.json(),
        "security_events": events_resp.json(),
        "logs": logs_resp.json(),
    }
    errors = validate_telemetry_payload(payload, schema=schema)
    if errors:
        return TelemetryBundle(
            data=empty_snapshot(),
            source="Invalid API Response",
            warnings=[f"API telemetry failed schema check: {err}" for err in errors[:5]],
        )
    return TelemetryBundle(data=payload, source=f"Live API ({base})")


def load_telemetry(
    config: DashboardConfig = DEFAULT_CONFIG,
    prefer_source: str = "auto",
) -> TelemetryBundle:
    """Load telemetry with safe fallback: API -> local file -> sample data.

    Args:
        config: Dashboard configuration object.
        prefer_source: One of ``"auto"``, ``"api"``, ``"file"``, or ``"sample"``.
    """
    warnings: list[str] = []
    schema = load_contract_schema(config.contract_schema_file)

    if prefer_source in ("auto", "api"):
        try:
            return load_telemetry_from_api(config=config, schema=schema)
        except Exception as exc:
            if prefer_source == "api":
                warnings.append(f"Live API unavailable ({exc}); falling back to sample data.")
            else:
                warnings.append(f"Live API unreachable ({config.api_base_url}).")

    if prefer_source in ("auto", "file"):
        if config.telemetry_file.exists():
            bundle = load_telemetry_from_file(config.telemetry_file, schema=schema)
            bundle.warnings = warnings + bundle.warnings
            if not bundle.warnings or bundle.source.startswith("File"):
                return bundle
            warnings = bundle.warnings
        elif prefer_source == "file":
            warnings.append(f"Telemetry file not found: {config.telemetry_file}.")

    if config.sample_telemetry_file.exists():
        sample = load_telemetry_from_file(config.sample_telemetry_file, schema=schema)
        sample.source = "Sample Mode (Simulated Data)"
        sample.warnings = warnings + sample.warnings
        return sample

    warnings.append("No sample telemetry file available.")
    return TelemetryBundle(data=empty_snapshot(), source="Empty", warnings=warnings)


def compute_kpis(bundle: TelemetryBundle) -> dict[str, Any]:
    """Compute top-level KPI summary values and deltas from a telemetry bundle."""
    rounds = sorted(bundle.training_rounds, key=lambda item: item["round"])
    clients = bundle.clients
    events = bundle.security_events

    if rounds:
        latest = rounds[-1]
        prev = rounds[-2] if len(rounds) > 1 else None
        total_clients = latest["total_clients"] or len(clients)
        active_clients = latest["active_clients"]
        participation_rate = (
            round((active_clients / total_clients) * 100.0, 2) if total_clients > 0 else 0.0
        )
        prev_participation = (
            round((prev["active_clients"] / prev["total_clients"]) * 100.0, 2)
            if prev and prev["total_clients"] > 0
            else None
        )
        accuracy = float(latest["global_accuracy"])
        loss = float(latest["global_loss"])
        current_round = int(latest["round"])
        accuracy_delta = round(accuracy - float(prev["global_accuracy"]), 4) if prev else None
        loss_delta = round(loss - float(prev["global_loss"]), 4) if prev else None
        participation_delta = (
            round(participation_rate - prev_participation, 2) if prev_participation is not None else None
        )
        fhe_enabled = bool(latest.get("fhe_enabled", False))
        dp_enabled = bool(latest.get("dp_enabled", False))
    else:
        total_clients = len(clients)
        active_clients = sum(1 for c in clients if c.get("status") in ("online", "training", "idle"))
        participation_rate = (
            round((active_clients / total_clients) * 100.0, 2) if total_clients > 0 else 0.0
        )
        accuracy = 0.0
        loss = 0.0
        current_round = 0
        accuracy_delta = None
        loss_delta = None
        participation_delta = None
        fhe_enabled = False
        dp_enabled = False

    flagged_actors = len({c["client_id"] for c in clients if c.get("is_flagged")})
    if not flagged_actors and events:
        flagged_actors = len(
            {e["client_id"] for e in events if e.get("action_taken") in ("flagged", "dropped", "quarantined")}
        )

    return {
        "current_round": current_round,
        "global_accuracy": accuracy,
        "accuracy_delta": accuracy_delta,
        "global_loss": loss,
        "loss_delta": loss_delta,
        "active_clients": active_clients,
        "total_clients": total_clients,
        "participation_rate": participation_rate,
        "participation_delta": participation_delta,
        "flagged_actors": flagged_actors,
        "security_event_count": len(events),
        "fhe_enabled": fhe_enabled,
        "dp_enabled": dp_enabled,
        "bft_enabled": bool(events) or any(r.get("rejected_clients_count", 0) > 0 for r in rounds),
    }


def filter_logs(
    logs: list[dict[str, Any]],
    levels: list[str] | None = None,
    modules: list[str] | None = None,
    client_id: str | None = None,
    search_text: str = "",
) -> list[dict[str, Any]]:
    """Filter structured log entries deterministically."""
    level_set = {lvl.upper() for lvl in levels} if levels else None
    module_set = {mod.lower() for mod in modules} if modules else None
    query = search_text.strip().lower()
    target_client = client_id.strip().lower() if client_id else ""

    filtered: list[dict[str, Any]] = []
    for entry in logs:
        if level_set and str(entry.get("level", "")).upper() not in level_set:
            continue
        if module_set and str(entry.get("module", "")).lower() not in module_set:
            continue
        if target_client and str(entry.get("client_id") or "").lower() != target_client:
            continue
        if query and query not in str(entry.get("message", "")).lower():
            continue
        filtered.append(entry)
    return filtered


def build_class_distribution_df(clients: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a per-client aggregate class count DataFrame (metadata only)."""
    rows: list[dict[str, Any]] = []
    for client in clients:
        dist = client.get("class_distribution")
        if not dist:
            continue
        row: dict[str, Any] = {"client_id": client["client_id"]}
        for label, count in sorted(dist.items(), key=lambda kv: str(kv[0])):
            row[f"class_{label}"] = int(count)
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).fillna(0).set_index("client_id")

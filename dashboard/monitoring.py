"""Client monitoring and structured metadata-only logging.

Tracks edge-client registrations, heartbeats, timeouts, training rounds, and
security events, emitting telemetry snapshots validated against
``docs/dashboard-data-contract.json``.

Privacy invariant: raw datasets, raw gradients, and secret keys are never
accepted, logged, or persisted.
"""

from __future__ import annotations

import json
import os
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dashboard.config import DEFAULT_CONFIG
from dashboard.data_loader import (
    CLIENT_STATUS_OPTIONS,
    FORBIDDEN_TOP_LEVEL_KEYS,
    LOG_LEVEL_OPTIONS,
    load_contract_schema,
    validate_telemetry_payload,
)

VALID_MODULES = ("clients", "server", "privacy", "security", "dashboard", "data", "experiments")
VALID_EVENT_TYPES = (
    "poisoned_update",
    "gradient_anomaly",
    "label_flip_suspected",
    "stale_update",
    "invalid_payload",
    "client_timeout",
)
VALID_SEVERITIES = ("low", "medium", "high", "critical")
VALID_ACTIONS = ("logged", "flagged", "dropped", "quarantined")
ACTIVE_STATUSES = ("online", "training", "idle")


def utc_now() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def format_iso_utc(dt: datetime) -> str:
    """Format a datetime as an ISO 8601 UTC timestamp string."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_iso_utc(timestamp: str) -> datetime:
    """Parse an ISO 8601 timestamp string into a UTC datetime."""
    normalized = timestamp.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _check_forbidden_keys(mapping: dict[str, Any] | None, context: str) -> None:
    """Raise ValueError if privacy-sensitive keys appear in metadata."""
    if not mapping:
        return
    exposed = FORBIDDEN_TOP_LEVEL_KEYS.intersection(mapping.keys())
    if exposed:
        keys = ", ".join(sorted(exposed))
        raise ValueError(f"Forbidden privacy-sensitive key(s) in {context}: {keys}")


class StructuredLogger:
    """Thread-safe structured logger emitting contract-compliant JSONL entries."""

    def __init__(
        self,
        log_file: Path | None = None,
        max_entries: int = 1000,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.log_file = log_file
        self._entries: deque[dict[str, Any]] = deque(maxlen=max_entries)
        self._lock = threading.Lock()

    def log(
        self,
        level: str,
        module: str,
        message: str,
        *,
        round_num: int | None = None,
        client_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Record a single structured log entry in memory and optional JSONL file."""
        norm_level = level.upper()
        norm_module = module.lower()
        if norm_level not in LOG_LEVEL_OPTIONS:
            raise ValueError(f"Invalid log level '{level}'. Expected one of {LOG_LEVEL_OPTIONS}.")
        if norm_module not in VALID_MODULES:
            raise ValueError(f"Invalid module '{module}'. Expected one of {VALID_MODULES}.")
        if not message or not message.strip():
            raise ValueError("Log message must be non-empty.")
        if round_num is not None and round_num < 0:
            raise ValueError("round_num must be >= 0.")

        _check_forbidden_keys(metadata, context="log metadata")

        entry: dict[str, Any] = {
            "timestamp": format_iso_utc(timestamp or utc_now()),
            "level": norm_level,
            "module": norm_module,
            "round": round_num,
            "client_id": client_id,
            "message": message.strip(),
        }

        with self._lock:
            self._entries.append(entry)
            if self.log_file is not None:
                self.log_file.parent.mkdir(parents=True, exist_ok=True)
                with self.log_file.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry) + "\n")

        return dict(entry)

    def get_entries(self) -> list[dict[str, Any]]:
        """Return a shallow copy of buffered structured log entries."""
        with self._lock:
            return [dict(item) for item in self._entries]

    def info(self, module: str, message: str, **kwargs: Any) -> dict[str, Any]:
        return self.log("INFO", module, message, **kwargs)

    def warning(self, module: str, message: str, **kwargs: Any) -> dict[str, Any]:
        return self.log("WARNING", module, message, **kwargs)

    def error(self, module: str, message: str, **kwargs: Any) -> dict[str, Any]:
        return self.log("ERROR", module, message, **kwargs)

    def critical(self, module: str, message: str, **kwargs: Any) -> dict[str, Any]:
        return self.log("CRITICAL", module, message, **kwargs)


class ClientMonitor:
    """Thread-safe monitor for edge-node health, rounds, and security events."""

    def __init__(
        self,
        logger: StructuredLogger | None = None,
        heartbeat_timeout_sec: float = DEFAULT_CONFIG.heartbeat_timeout_sec,
        schema_path: Path | None = None,
    ) -> None:
        if heartbeat_timeout_sec <= 0:
            raise ValueError("heartbeat_timeout_sec must be > 0")
        self.logger = logger or StructuredLogger()
        self.heartbeat_timeout_sec = heartbeat_timeout_sec
        self._schema_path = schema_path or DEFAULT_CONFIG.contract_schema_file
        self._schema = load_contract_schema(self._schema_path)
        self._clients: dict[str, dict[str, Any]] = {}
        self._rounds: list[dict[str, Any]] = []
        self._security_events: list[dict[str, Any]] = []
        self._event_counter = 0
        self._lock = threading.Lock()

    def register_client(
        self,
        client_id: str,
        sample_count: int,
        class_distribution: dict[str, int] | None = None,
        *,
        status: str = "online",
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Register or update an edge client with metadata-only statistics."""
        if not client_id or not client_id.strip():
            raise ValueError("client_id must be non-empty.")
        if sample_count < 0:
            raise ValueError("sample_count must be >= 0.")
        if status not in CLIENT_STATUS_OPTIONS:
            raise ValueError(f"Invalid status '{status}'. Expected one of {CLIENT_STATUS_OPTIONS}.")

        _check_forbidden_keys(class_distribution, context="class_distribution")

        clean_dist: dict[str, int] = {}
        if class_distribution:
            for label, count in class_distribution.items():
                if int(count) < 0:
                    raise ValueError(f"Class count for '{label}' must be >= 0.")
                clean_dist[str(label)] = int(count)

        now = timestamp or utc_now()
        record: dict[str, Any] = {
            "client_id": client_id.strip(),
            "status": status,
            "last_heartbeat": format_iso_utc(now),
            "sample_count": int(sample_count),
            "class_distribution": clean_dist,
            "rounds_participated": 0,
            "last_round_seen": None,
            "avg_training_time_sec": None,
            "anomaly_score": None,
            "is_flagged": False,
        }

        with self._lock:
            self._clients[record["client_id"]] = record

        self.logger.info(
            "clients",
            f"Registered client {record['client_id']} ({record['sample_count']} local samples).",
            client_id=record["client_id"],
            timestamp=now,
        )
        return dict(record)

    def record_heartbeat(
        self,
        client_id: str,
        *,
        status: str = "online",
        round_num: int | None = None,
        training_time_sec: float | None = None,
        anomaly_score: float | None = None,
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Record a client heartbeat and update operational metrics."""
        if status not in CLIENT_STATUS_OPTIONS:
            raise ValueError(f"Invalid status '{status}'. Expected one of {CLIENT_STATUS_OPTIONS}.")
        if training_time_sec is not None and training_time_sec < 0:
            raise ValueError("training_time_sec must be >= 0.")
        if anomaly_score is not None and anomaly_score < 0:
            raise ValueError("anomaly_score must be >= 0.")

        now = timestamp or utc_now()
        with self._lock:
            if client_id not in self._clients:
                raise KeyError(f"Unknown client_id: '{client_id}'. Register client first.")
            client = self._clients[client_id]
            client["last_heartbeat"] = format_iso_utc(now)
            # Keep quarantined status sticky unless explicitly overridden via set_client_status.
            if not (client["is_flagged"] and client["status"] == "quarantined" and status in ACTIVE_STATUSES):
                client["status"] = status
            if round_num is not None:
                if round_num < 0:
                    raise ValueError("round_num must be >= 0.")
                if client["last_round_seen"] != round_num:
                    client["rounds_participated"] += 1
                client["last_round_seen"] = round_num
            if training_time_sec is not None:
                prev_avg = client["avg_training_time_sec"]
                if prev_avg is None:
                    client["avg_training_time_sec"] = round(float(training_time_sec), 3)
                else:
                    n = max(1, client["rounds_participated"])
                    updated = ((prev_avg * (n - 1)) + float(training_time_sec)) / n
                    client["avg_training_time_sec"] = round(updated, 3)
            if anomaly_score is not None:
                client["anomaly_score"] = round(float(anomaly_score), 4)
            snapshot = dict(client)

        return snapshot

    def set_client_status(
        self,
        client_id: str,
        status: str,
        *,
        is_flagged: bool | None = None,
        reason: str = "",
        round_num: int | None = None,
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Explicitly update client status and optional flagged state."""
        if status not in CLIENT_STATUS_OPTIONS:
            raise ValueError(f"Invalid status '{status}'. Expected one of {CLIENT_STATUS_OPTIONS}.")
        now = timestamp or utc_now()
        with self._lock:
            if client_id not in self._clients:
                raise KeyError(f"Unknown client_id: '{client_id}'. Register client first.")
            client = self._clients[client_id]
            client["status"] = status
            if is_flagged is not None:
                client["is_flagged"] = bool(is_flagged)
            snapshot = dict(client)

        detail = f" ({reason})" if reason else ""
        level = "WARNING" if status in ("timeout", "quarantined", "offline") else "INFO"
        self.logger.log(
            level,
            "clients",
            f"Client {client_id} status changed to '{status}'{detail}.",
            round_num=round_num,
            client_id=client_id,
            timestamp=now,
        )
        return snapshot

    def record_security_event(
        self,
        round_num: int,
        client_id: str,
        event_type: str,
        severity: str,
        action_taken: str,
        *,
        anomaly_score: float | None = None,
        details: str = "",
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Record a contract-compliant security or timeout event."""
        if round_num < 0:
            raise ValueError("round_num must be >= 0.")
        if event_type not in VALID_EVENT_TYPES:
            raise ValueError(f"Invalid event_type '{event_type}'. Expected one of {VALID_EVENT_TYPES}.")
        if severity not in VALID_SEVERITIES:
            raise ValueError(f"Invalid severity '{severity}'. Expected one of {VALID_SEVERITIES}.")
        if action_taken not in VALID_ACTIONS:
            raise ValueError(f"Invalid action_taken '{action_taken}'. Expected one of {VALID_ACTIONS}.")
        if anomaly_score is not None and anomaly_score < 0:
            raise ValueError("anomaly_score must be >= 0.")

        now = timestamp or utc_now()
        with self._lock:
            self._event_counter += 1
            event: dict[str, Any] = {
                "event_id": f"evt-{self._event_counter:03d}",
                "timestamp": format_iso_utc(now),
                "round": int(round_num),
                "client_id": client_id,
                "event_type": event_type,
                "severity": severity,
                "action_taken": action_taken,
                "anomaly_score": round(float(anomaly_score), 4) if anomaly_score is not None else None,
                "details": details,
            }
            self._security_events.append(event)

            if client_id in self._clients:
                if anomaly_score is not None:
                    self._clients[client_id]["anomaly_score"] = round(float(anomaly_score), 4)
                if action_taken in ("flagged", "dropped", "quarantined"):
                    self._clients[client_id]["is_flagged"] = True
                if action_taken == "quarantined":
                    self._clients[client_id]["status"] = "quarantined"

        log_level = "CRITICAL" if severity == "critical" else "ERROR" if severity == "high" else "WARNING"
        module = "clients" if event_type == "client_timeout" else "security"
        msg = details or f"Security event {event_type} for {client_id} (action={action_taken})."
        self.logger.log(
            log_level,
            module,
            msg,
            round_num=round_num,
            client_id=client_id,
            timestamp=now,
        )
        return dict(event)

    def check_timeouts(
        self,
        *,
        round_num: int = 0,
        timeout_sec: float | None = None,
        now: datetime | None = None,
    ) -> list[str]:
        """Mark clients with stale heartbeats as ``timeout`` and emit events."""
        current = now or utc_now()
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        threshold = self.heartbeat_timeout_sec if timeout_sec is None else timeout_sec
        if threshold <= 0:
            raise ValueError("timeout_sec must be > 0")

        timed_out: list[tuple[str, float]] = []
        with self._lock:
            for client_id, client in self._clients.items():
                if client["status"] not in ACTIVE_STATUSES:
                    continue
                last_seen = _parse_iso_utc(client["last_heartbeat"])
                elapsed = (current - last_seen).total_seconds()
                if elapsed > threshold:
                    client["status"] = "timeout"
                    timed_out.append((client_id, elapsed))

        for client_id, elapsed in timed_out:
            self.record_security_event(
                round_num=round_num,
                client_id=client_id,
                event_type="client_timeout",
                severity="medium",
                action_taken="logged",
                details=f"No heartbeat received for {elapsed:.1f}s (threshold={threshold:.1f}s).",
                timestamp=current,
            )

        return [client_id for client_id, _ in timed_out]

    def record_training_round(
        self,
        round_num: int,
        global_accuracy: float,
        global_loss: float,
        active_clients: int,
        total_clients: int,
        *,
        round_duration_sec: float = 0.0,
        payload_size_mb: float = 0.0,
        centralized_baseline_accuracy: float | None = None,
        compression_ratio: float | None = None,
        fhe_enabled: bool = False,
        fhe_scheme: str | None = None,
        encryption_overhead_sec: float | None = None,
        dp_enabled: bool = False,
        dp_epsilon: float | None = None,
        dp_delta: float | None = None,
        rejected_clients_count: int = 0,
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Record aggregate metrics for one federated training round."""
        if total_clients < 0 or active_clients < 0:
            raise ValueError("Client counts must be >= 0.")
        participation_rate = (
            round(min(100.0, (active_clients / total_clients) * 100.0), 2)
            if total_clients > 0
            else 0.0
        )
        now = timestamp or utc_now()
        record: dict[str, Any] = {
            "round": int(round_num),
            "timestamp": format_iso_utc(now),
            "global_accuracy": round(float(global_accuracy), 6),
            "global_loss": round(float(global_loss), 6),
            "centralized_baseline_accuracy": centralized_baseline_accuracy,
            "active_clients": int(active_clients),
            "total_clients": int(total_clients),
            "participation_rate": participation_rate,
            "round_duration_sec": round(float(round_duration_sec), 3),
            "payload_size_mb": round(float(payload_size_mb), 3),
            "compression_ratio": compression_ratio,
            "fhe_enabled": bool(fhe_enabled),
            "fhe_scheme": fhe_scheme,
            "encryption_overhead_sec": encryption_overhead_sec,
            "dp_enabled": bool(dp_enabled),
            "dp_epsilon": dp_epsilon,
            "dp_delta": dp_delta,
            "rejected_clients_count": int(rejected_clients_count),
        }

        with self._lock:
            self._rounds = [r for r in self._rounds if r["round"] != record["round"]]
            self._rounds.append(record)
            self._rounds.sort(key=lambda r: r["round"])

        self.logger.info(
            "server",
            (
                f"Round {record['round']} completed: accuracy={record['global_accuracy']:.4f}, "
                f"loss={record['global_loss']:.4f}, participation={record['participation_rate']:.1f}% "
                f"({record['active_clients']}/{record['total_clients']})."
            ),
            round_num=record["round"],
            timestamp=now,
        )
        return dict(record)

    def build_snapshot(
        self,
        *,
        run_id: str = "local-monitoring",
        generated_at: datetime | None = None,
        validate: bool = True,
    ) -> dict[str, Any]:
        """Build a full telemetry snapshot conforming to the dashboard contract."""
        now = generated_at or utc_now()
        with self._lock:
            snapshot: dict[str, Any] = {
                "schema_version": "1.0.0",
                "generated_at": format_iso_utc(now),
                "run_id": run_id,
                "training_rounds": [dict(r) for r in self._rounds],
                "clients": [dict(c) for c in self._clients.values()],
                "security_events": [dict(e) for e in self._security_events],
                "logs": self.logger.get_entries(),
            }

        if validate:
            errors = validate_telemetry_payload(snapshot, schema=self._schema)
            if errors:
                raise ValueError(f"Telemetry snapshot failed contract validation: {'; '.join(errors)}")
        return snapshot

    def save_snapshot(
        self,
        output_path: Path | None = None,
        *,
        run_id: str = "local-monitoring",
        generated_at: datetime | None = None,
    ) -> Path:
        """Atomically validate and write the telemetry snapshot JSON file."""
        target = output_path or DEFAULT_CONFIG.telemetry_file
        snapshot = self.build_snapshot(run_id=run_id, generated_at=generated_at, validate=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(f"{target.suffix}.tmp")
        tmp_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        os.replace(tmp_path, target)
        return target

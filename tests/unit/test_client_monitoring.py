"""Unit tests for client monitoring, heartbeat timeout detection, and structured logging."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from dashboard.data_loader import load_telemetry_from_file, validate_telemetry_payload
from dashboard.monitoring import ClientMonitor, StructuredLogger
from dashboard.simulate_monitoring import run_simulation


@pytest.mark.unit
def test_structured_logger_writes_jsonl_and_bounds_buffer(tmp_path: Path) -> None:
    log_file = tmp_path / "events.jsonl"
    logger = StructuredLogger(log_file=log_file, max_entries=2)

    logger.info("clients", "first", client_id="client-01")
    logger.warning("server", "second", round_num=1)
    logger.error("security", "third", round_num=1, client_id="client-02")

    entries = logger.get_entries()
    assert len(entries) == 2
    assert [e["message"] for e in entries] == ["second", "third"]

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    parsed = json.loads(lines[0])
    assert parsed["level"] == "INFO"
    assert parsed["module"] == "clients"


@pytest.mark.unit
def test_structured_logger_rejects_invalid_inputs_and_sensitive_metadata() -> None:
    logger = StructuredLogger()

    with pytest.raises(ValueError, match="Invalid log level"):
        logger.log("TRACE", "clients", "nope")

    with pytest.raises(ValueError, match="Invalid module"):
        logger.log("INFO", "unknown_mod", "nope")

    with pytest.raises(ValueError, match="Forbidden privacy-sensitive"):
        logger.info("clients", "leak", metadata={"raw_data": [1, 2, 3]})


@pytest.mark.unit
def test_client_monitor_rejects_forbidden_keys_in_distribution() -> None:
    monitor = ClientMonitor()
    with pytest.raises(ValueError, match="raw_samples"):
        monitor.register_client(
            "client-01",
            sample_count=10,
            class_distribution={"raw_samples": 10},  # type: ignore[dict-item]
        )


@pytest.mark.unit
def test_client_monitor_heartbeat_and_timeout_detection() -> None:
    base = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
    monitor = ClientMonitor(heartbeat_timeout_sec=30.0)

    monitor.register_client("client-01", 100, {"0": 70, "1": 30}, timestamp=base)
    monitor.register_client("client-02", 80, {"1": 60, "2": 20}, timestamp=base)

    # client-01 sends a heartbeat at t+25s; client-02 stays silent.
    monitor.record_heartbeat(
        "client-01",
        round_num=1,
        training_time_sec=1.5,
        anomaly_score=0.09,
        timestamp=base + timedelta(seconds=25),
    )

    timed_out = monitor.check_timeouts(round_num=1, now=base + timedelta(seconds=40))
    assert timed_out == ["client-02"]

    snapshot = monitor.build_snapshot(generated_at=base + timedelta(seconds=40))
    assert validate_telemetry_payload(snapshot) == []

    by_id = {c["client_id"]: c for c in snapshot["clients"]}
    assert by_id["client-01"]["status"] == "online"
    assert by_id["client-01"]["rounds_participated"] == 1
    assert by_id["client-02"]["status"] == "timeout"
    assert len(snapshot["security_events"]) == 1
    assert snapshot["security_events"][0]["event_type"] == "client_timeout"


@pytest.mark.unit
def test_client_monitor_flags_malicious_client_and_saves_atomic_snapshot(tmp_path: Path) -> None:
    base = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
    monitor = ClientMonitor()
    monitor.register_client("client-01", 120, {"0": 100, "1": 20}, timestamp=base)
    monitor.register_client("client-02", 90, {"2": 90}, timestamp=base)

    monitor.record_security_event(
        round_num=2,
        client_id="client-02",
        event_type="gradient_anomaly",
        severity="high",
        action_taken="quarantined",
        anomaly_score=0.92,
        details="Outlier update quarantined.",
        timestamp=base + timedelta(seconds=10),
    )
    monitor.record_training_round(
        round_num=2,
        global_accuracy=0.62,
        global_loss=1.15,
        active_clients=1,
        total_clients=2,
        rejected_clients_count=1,
        timestamp=base + timedelta(seconds=12),
    )

    # Zero total clients edge case must safely yield 0.0% participation.
    r0 = monitor.record_training_round(0, 0.1, 2.3, 0, 0, timestamp=base)
    assert r0["participation_rate"] == 0.0

    out_path = tmp_path / "telemetry.json"
    monitor.save_snapshot(out_path, run_id="unit-test", generated_at=base + timedelta(seconds=15))

    bundle = load_telemetry_from_file(out_path)
    assert bundle.warnings == []
    assert bundle.source == "File (telemetry.json)"
    by_id = {c["client_id"]: c for c in bundle.clients}
    assert by_id["client-02"]["is_flagged"] is True
    assert by_id["client-02"]["status"] == "quarantined"


@pytest.mark.unit
def test_simulation_generates_valid_telemetry_and_jsonl_logs(tmp_path: Path) -> None:
    telemetry_path = tmp_path / "telemetry.json"
    log_path = tmp_path / "events.jsonl"

    summary = run_simulation(
        num_clients=5,
        num_rounds=3,
        telemetry_path=telemetry_path,
        log_path=log_path,
        seed=7,
    )

    assert summary["clients"] == 5
    assert summary["rounds"] == 3
    assert telemetry_path.exists()
    assert log_path.exists()

    bundle = load_telemetry_from_file(telemetry_path)
    assert bundle.warnings == []
    assert len(bundle.training_rounds) == 3
    assert len(bundle.clients) == 5
    assert len(bundle.security_events) >= 1
    assert len(bundle.logs) >= 5

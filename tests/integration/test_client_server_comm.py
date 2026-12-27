"""Integration tests for client-server communication, timeouts, and telemetry API."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pytest

from dashboard.config import DashboardConfig
from dashboard.data_loader import (
    compute_kpis,
    load_telemetry,
    load_telemetry_from_api,
)
from dashboard.monitoring import ClientMonitor, StructuredLogger
from tests.integration.helpers import (
    build_mock_api_transport,
    fedavg_reference,
    inspect_payload_privacy,
    make_mock_httpx_client_factory,
)


@pytest.mark.integration
def test_client_registration_heartbeat_and_round_sync() -> None:
    """TC-CL-04 / TC-SV-01: Clients register, heartbeat, and sync sample-weighted FedAvg."""
    base_time = datetime(2026, 12, 27, 11, 0, 0, tzinfo=timezone.utc)
    monitor = ClientMonitor(logger=StructuredLogger(), heartbeat_timeout_sec=30.0)

    local_counts = {"client-01": 100, "client-02": 300, "client-03": 100}
    local_weights = {
        "client-01": np.array([1.0, 2.0]),
        "client-02": np.array([3.0, 0.0]),
        "client-03": np.array([1.0, 6.0]),
    }

    for cid, count in local_counts.items():
        monitor.register_client(cid, sample_count=count, class_distribution={"0": count}, timestamp=base_time)

    # Round 1: full participation (500 total samples)
    r1_time = base_time + timedelta(seconds=10)
    for cid in local_counts:
        monitor.record_heartbeat(cid, status="online", round_num=1, training_time_sec=1.2, timestamp=r1_time)

    expected_w = fedavg_reference(list(local_weights.values()), list(local_counts.values()))
    np.testing.assert_allclose(expected_w, np.array([2.2, 1.6]), atol=1e-6)

    monitor.record_training_round(
        round_num=1,
        global_accuracy=0.58,
        global_loss=1.32,
        active_clients=3,
        total_clients=3,
        round_duration_sec=4.0,
        payload_size_mb=1.35,
        timestamp=r1_time,
    )

    # Round 2: partial participation (client-03 silent)
    r2_time = base_time + timedelta(seconds=25)
    for cid in ("client-01", "client-02"):
        monitor.record_heartbeat(cid, status="online", round_num=2, training_time_sec=1.4, timestamp=r2_time)

    partial_w = fedavg_reference(
        [local_weights["client-01"], local_weights["client-02"]],
        [local_counts["client-01"], local_counts["client-02"]],
    )
    np.testing.assert_allclose(partial_w, np.array([2.5, 0.5]), atol=1e-6)

    monitor.record_training_round(
        round_num=2,
        global_accuracy=0.69,
        global_loss=0.98,
        active_clients=2,
        total_clients=3,
        round_duration_sec=3.2,
        payload_size_mb=0.90,
        timestamp=r2_time,
    )

    snapshot = monitor.build_snapshot(run_id="comm-sync-test", generated_at=r2_time)
    assert inspect_payload_privacy(snapshot) == []
    by_id = {c["client_id"]: c for c in snapshot["clients"]}
    assert by_id["client-01"]["rounds_participated"] == 2
    assert by_id["client-03"]["rounds_participated"] == 1
    assert by_id["client-01"]["avg_training_time_sec"] == pytest.approx(1.3, abs=1e-3)


@pytest.mark.integration
def test_client_timeout_recovery_and_rejoin() -> None:
    """TC-CL-03: Silent client times out, emits alert, then recovers cleanly on heartbeat."""
    base_time = datetime(2026, 12, 27, 11, 0, 0, tzinfo=timezone.utc)
    monitor = ClientMonitor(heartbeat_timeout_sec=20.0)
    monitor.register_client("client-01", sample_count=80, timestamp=base_time)
    monitor.register_client("client-02", sample_count=80, timestamp=base_time)

    monitor.record_heartbeat("client-01", round_num=1, timestamp=base_time + timedelta(seconds=15))
    timed_out = monitor.check_timeouts(round_num=1, now=base_time + timedelta(seconds=25))
    assert timed_out == ["client-02"]

    # Client-02 reconnects on round 2.
    rejoin = monitor.record_heartbeat("client-02", status="online", round_num=2, timestamp=base_time + timedelta(seconds=35))
    assert rejoin["status"] == "online"
    assert rejoin["last_round_seen"] == 2

    snapshot = monitor.build_snapshot(generated_at=base_time + timedelta(seconds=35))
    assert any(e["event_type"] == "client_timeout" and e["client_id"] == "client-02" for e in snapshot["security_events"])
    assert any(l["level"] == "WARNING" and l["client_id"] == "client-02" for l in snapshot["logs"])


@pytest.mark.integration
def test_duplicate_round_heartbeat_does_not_double_count() -> None:
    """TC-SV-03: Duplicate submissions for the same round do not inflate participation counts."""
    base_time = datetime(2026, 12, 27, 11, 0, 0, tzinfo=timezone.utc)
    monitor = ClientMonitor()
    monitor.register_client("client-01", sample_count=50, timestamp=base_time)

    monitor.record_heartbeat("client-01", round_num=1, timestamp=base_time + timedelta(seconds=1))
    updated = monitor.record_heartbeat("client-01", round_num=1, timestamp=base_time + timedelta(seconds=2))
    assert updated["rounds_participated"] == 1


@pytest.mark.integration
def test_quarantined_client_stays_quarantined_on_heartbeat() -> None:
    """A quarantined node cannot self-clear quarantine status by sending a heartbeat."""
    base_time = datetime(2026, 12, 27, 11, 0, 0, tzinfo=timezone.utc)
    monitor = ClientMonitor()
    monitor.register_client("client-05", sample_count=60, timestamp=base_time)
    monitor.record_security_event(
        round_num=2,
        client_id="client-05",
        event_type="poisoned_update",
        severity="high",
        action_taken="quarantined",
        anomaly_score=0.95,
        timestamp=base_time + timedelta(seconds=5),
    )

    after = monitor.record_heartbeat("client-05", status="online", timestamp=base_time + timedelta(seconds=10))
    assert after["status"] == "quarantined"
    assert after["is_flagged"] is True


@pytest.mark.integration
def test_dashboard_api_client_consumes_mock_fastapi_endpoints(
    sample_telemetry: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TC-SV-04: load_telemetry_from_api parses and validates live HTTP responses end-to-end."""
    transport = build_mock_api_transport(sample_telemetry)
    monkeypatch.setattr(httpx, "Client", make_mock_httpx_client_factory(transport))

    cfg = DashboardConfig(api_base_url="http://mock-server:8000", api_timeout_sec=1.0)
    bundle = load_telemetry_from_api(config=cfg)

    assert bundle.source == "Live API (http://mock-server:8000)"
    assert bundle.warnings == []
    assert inspect_payload_privacy(bundle.data) == []

    kpis = compute_kpis(bundle)
    assert kpis["current_round"] == 3
    assert kpis["active_clients"] == 4
    assert kpis["total_clients"] == 5
    assert kpis["participation_rate"] == pytest.approx(80.0)


@pytest.mark.integration
@pytest.mark.parametrize(
    "transport_kwargs,expected_fragment",
    [
        ({"error_paths": {"/metrics/rounds": 503}}, "503"),
        ({"timeout_paths": {"/clients"}}, "Simulated timeout"),
    ],
)
def test_dashboard_api_handles_server_error_and_timeout_with_fallback(
    sample_telemetry: dict,
    project_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport_kwargs: dict,
    expected_fragment: str,
) -> None:
    """HTTP 503 or read timeouts fall back cleanly without crashing the dashboard."""
    transport = build_mock_api_transport(sample_telemetry, **transport_kwargs)
    monkeypatch.setattr(httpx, "Client", make_mock_httpx_client_factory(transport))

    cfg = DashboardConfig(
        api_base_url="http://mock-server:8000",
        api_timeout_sec=0.5,
        telemetry_file=tmp_path / "absent.json",
        sample_telemetry_file=project_root / "dashboard" / "sample_data" / "sample_telemetry.json",
        contract_schema_file=project_root / "docs" / "dashboard-data-contract.json",
    )
    bundle = load_telemetry(config=cfg, prefer_source="api")
    assert bundle.source == "Sample Mode (Simulated Data)"
    assert any(expected_fragment in w for w in bundle.warnings), bundle.warnings


@pytest.mark.integration
def test_dashboard_api_rejects_malformed_response_payload(
    sample_telemetry: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed JSON from /clients fails schema validation and surfaces warnings."""
    transport = build_mock_api_transport(
        sample_telemetry,
        override_payloads={"/clients": [{"client_id": "broken-node"}]},
    )
    monkeypatch.setattr(httpx, "Client", make_mock_httpx_client_factory(transport))

    cfg = DashboardConfig(api_base_url="http://mock-server:8000", api_timeout_sec=1.0)
    bundle = load_telemetry_from_api(config=cfg)
    assert bundle.source == "Invalid API Response"
    assert len(bundle.warnings) >= 1

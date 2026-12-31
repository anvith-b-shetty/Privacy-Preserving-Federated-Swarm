"""Week 2 integration test cases: active E2E pipeline tests + queued FHE stubs.

Catalog reference: docs/week2-integration-test-cases.md
- INT-E2E-01..06: Active now (no TenSEAL dependency required).
- INT-TX-*, INT-AGG-*, INT-CMP-*: Queued stubs for subsequent Week 2 milestones.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

import dashboard.config as dashboard_config
from dashboard.config import DashboardConfig
from dashboard.data_loader import (
    compute_kpis,
    filter_logs,
    load_telemetry_from_api,
    load_telemetry_from_file,
)
from dashboard.monitoring import ClientMonitor, StructuredLogger
from tests.integration.helpers import (
    build_mock_api_transport,
    inspect_payload_privacy,
    make_mock_httpx_client_factory,
)


def _build_fhe_monitor(log_file: Path | None = None) -> tuple[ClientMonitor, datetime]:
    """Create a deterministic monitor populated with FHE-enabled round telemetry."""
    base = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    logger = StructuredLogger(log_file=log_file)
    monitor = ClientMonitor(logger=logger, heartbeat_timeout_sec=30.0)

    for idx, dist in enumerate(
        [{"0": 70, "1": 30}, {"1": 60, "2": 40}, {"2": 50, "3": 50}],
        start=1,
    ):
        monitor.register_client(
            f"client-0{idx}",
            sample_count=sum(dist.values()),
            class_distribution=dist,
            timestamp=base,
        )

    for rnd, acc, loss, overhead in (
        (1, 0.48, 1.62, 1.45),
        (2, 0.61, 1.21, 1.52),
        (3, 0.72, 0.89, 1.48),
    ):
        ts = base + timedelta(seconds=rnd * 20)
        for idx in (1, 2, 3):
            monitor.record_heartbeat(
                f"client-0{idx}",
                status="online",
                round_num=rnd,
                training_time_sec=1.5,
                timestamp=ts,
            )
        logger.info(
            "privacy",
            f"Encrypted update batch validated for round {rnd} (scheme=CKKS).",
            round_num=rnd,
            timestamp=ts,
        )
        monitor.record_training_round(
            round_num=rnd,
            global_accuracy=acc,
            global_loss=loss,
            active_clients=3,
            total_clients=3,
            round_duration_sec=8.2,
            payload_size_mb=9.6,
            fhe_enabled=True,
            fhe_scheme="CKKS",
            encryption_overhead_sec=overhead,
            timestamp=ts,
        )

    return monitor, base + timedelta(seconds=70)


@pytest.mark.integration
def test_int_e2e_01_fhe_snapshot_round_trip(tmp_path: Path) -> None:
    """INT-E2E-01: FHE-enabled round telemetry saves, reloads, validates, and computes KPIs."""
    monitor, gen_at = _build_fhe_monitor()
    out_path = tmp_path / "fhe_telemetry.json"
    monitor.save_snapshot(out_path, run_id="week2-fhe-e2e", generated_at=gen_at)

    bundle = load_telemetry_from_file(out_path)
    assert bundle.warnings == []
    assert inspect_payload_privacy(bundle.data) == []

    kpis = compute_kpis(bundle)
    assert kpis["current_round"] == 3
    assert kpis["fhe_enabled"] is True
    assert kpis["global_accuracy"] == pytest.approx(0.72)
    assert kpis["accuracy_delta"] == pytest.approx(0.11)
    assert kpis["participation_rate"] == pytest.approx(100.0)
    assert bundle.training_rounds[-1]["fhe_scheme"] == "CKKS"
    assert bundle.training_rounds[-1]["encryption_overhead_sec"] == pytest.approx(1.48)


@pytest.mark.integration
def test_int_e2e_02_multi_module_log_correlation(tmp_path: Path) -> None:
    """INT-E2E-02: Logs from clients, privacy, server, and dashboard correlate deterministically."""
    log_file = tmp_path / "events.jsonl"
    monitor, gen_at = _build_fhe_monitor(log_file=log_file)
    monitor.logger.info("dashboard", "Loaded FHE snapshot for review.", round_num=3, timestamp=gen_at)

    snapshot = monitor.build_snapshot(run_id="week2-log-corr", generated_at=gen_at)
    assert inspect_payload_privacy(snapshot) == []

    logs = snapshot["logs"]
    assert len(filter_logs(logs, modules=["privacy"])) == 3
    assert len(filter_logs(logs, modules=["server"])) == 3
    assert len(filter_logs(logs, modules=["clients"])) == 3
    assert len(filter_logs(logs, modules=["dashboard"])) == 1
    assert len(filter_logs(logs, search_text="CKKS")) == 3

    jsonl_lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == len(logs)
    assert all("timestamp" in json.loads(line) for line in jsonl_lines)


@pytest.mark.integration
def test_int_e2e_03_mixed_node_fault_round() -> None:
    """INT-E2E-03: Healthy, timed-out, and invalid-payload nodes aggregate consistently."""
    base = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    monitor = ClientMonitor(heartbeat_timeout_sec=25.0)
    for idx in range(1, 5):
        monitor.register_client(f"client-0{idx}", sample_count=100, class_distribution={"0": 100}, timestamp=base)

    r1 = base + timedelta(seconds=15)
    monitor.record_heartbeat("client-01", status="online", round_num=1, timestamp=r1)
    monitor.record_heartbeat("client-02", status="online", round_num=1, timestamp=r1)
    # client-03 stays silent -> timeout; client-04 sends malformed encrypted payload.
    monitor.record_security_event(
        round_num=1,
        client_id="client-04",
        event_type="invalid_payload",
        severity="high",
        action_taken="dropped",
        details="Malformed ciphertext rejected before aggregation.",
        timestamp=r1,
    )
    timed_out = monitor.check_timeouts(round_num=1, now=base + timedelta(seconds=35))
    assert "client-03" in timed_out

    monitor.record_training_round(
        round_num=1,
        global_accuracy=0.51,
        global_loss=1.45,
        active_clients=2,
        total_clients=4,
        fhe_enabled=True,
        fhe_scheme="CKKS",
        rejected_clients_count=1,
        timestamp=base + timedelta(seconds=36),
    )

    snapshot = monitor.build_snapshot(generated_at=base + timedelta(seconds=40))
    assert inspect_payload_privacy(snapshot) == []
    by_id = {c["client_id"]: c for c in snapshot["clients"]}
    assert by_id["client-03"]["status"] == "timeout"
    assert by_id["client-04"]["is_flagged"] is True

    event_types = {e["event_type"] for e in snapshot["security_events"]}
    assert {"client_timeout", "invalid_payload"}.issubset(event_types)


@pytest.mark.integration
def test_int_e2e_04_concurrent_monitoring_thread_safety(tmp_path: Path) -> None:
    """INT-E2E-04: Concurrent thread updates keep client state and JSONL logs intact."""
    log_file = tmp_path / "concurrent.jsonl"
    monitor = ClientMonitor(logger=StructuredLogger(log_file=log_file))
    base = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)

    def worker(idx: int) -> None:
        cid = f"client-{idx:02d}"
        monitor.register_client(cid, sample_count=50 + idx, class_distribution={"0": 50, "1": idx}, timestamp=base)
        monitor.record_heartbeat(cid, status="online", round_num=1, training_time_sec=1.0, timestamp=base)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(1, 9)))

    snapshot = monitor.build_snapshot(generated_at=base)
    assert len(snapshot["clients"]) == 8
    assert all(c["rounds_participated"] == 1 for c in snapshot["clients"])
    jsonl_lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == 8
    for line in jsonl_lines:
        parsed = json.loads(line)
        assert parsed["module"] == "clients"


@pytest.mark.integration
def test_int_e2e_05_fhe_telemetry_over_mock_http_api(monkeypatch: pytest.MonkeyPatch) -> None:
    """INT-E2E-05: FHE metadata survives HTTP serialization and schema checks end-to-end."""
    monitor, gen_at = _build_fhe_monitor()
    snapshot = monitor.build_snapshot(run_id="week2-http-e2e", generated_at=gen_at)

    transport = build_mock_api_transport(snapshot)
    monkeypatch.setattr(httpx, "Client", make_mock_httpx_client_factory(transport))

    cfg = DashboardConfig(api_base_url="http://mock-fhe-server:8000", api_timeout_sec=1.0)
    bundle = load_telemetry_from_api(config=cfg)

    assert bundle.warnings == []
    assert bundle.source == "Live API (http://mock-fhe-server:8000)"
    assert inspect_payload_privacy(bundle.data) == []
    assert compute_kpis(bundle)["fhe_enabled"] is True
    assert bundle.training_rounds[-1]["fhe_scheme"] == "CKKS"


@pytest.mark.integration
def test_int_e2e_06_dashboard_renders_active_fhe_badge(
    project_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INT-E2E-06: Streamlit dashboard shows FHE: Active when loading FHE-enabled telemetry."""
    monitor, gen_at = _build_fhe_monitor()
    tpath = tmp_path / "telemetry.json"
    lpath = tmp_path / "events.jsonl"
    monitor.save_snapshot(tpath, run_id="week2-ui-e2e", generated_at=gen_at)

    patched_cfg = DashboardConfig(telemetry_file=tpath, events_log_file=lpath)
    monkeypatch.setattr(dashboard_config, "DEFAULT_CONFIG", patched_cfg)

    at = AppTest.from_file(str(project_root / "dashboard" / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception, f"Initial load exception: {at.exception}"

    at.selectbox(key="source_mode").select("file").run()
    assert not at.exception, f"File mode exception: {at.exception}"

    success_text = " | ".join(el.value for el in at.success)
    assert "File (telemetry.json)" in success_text, success_text
    assert "FHE: **Active**" in success_text, success_text


# ---------------------------------------------------------------------------
# Queued Week 2 test cases (implemented in subsequent Week 2 milestones)
# INT-TX-01..06 are active in tests/integration/test_encrypted_transmission.py.
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.security
@pytest.mark.skip(reason="INT-AGG-01: Pending Week 2 ciphertext aggregation & TenSEAL.")
def test_int_agg_01_server_aggregates_without_secret_key() -> None:
    """INT-AGG-01: Aggregator performs homomorphic averaging using public context only."""


@pytest.mark.integration
@pytest.mark.security
@pytest.mark.skip(reason="INT-AGG-02: Pending Week 2 ciphertext aggregation & TenSEAL.")
def test_int_agg_02_partial_participation_encrypted_aggregation() -> None:
    """INT-AGG-02: Encrypted FedAvg normalizes correctly under partial participation."""


@pytest.mark.integration
@pytest.mark.security
@pytest.mark.skip(reason="INT-AGG-03: Pending Week 2 ciphertext aggregation & TenSEAL.")
def test_int_agg_03_duplicate_or_stale_ciphertext_ignored() -> None:
    """INT-AGG-03: Duplicate/stale round ciphertexts do not corrupt aggregation."""


@pytest.mark.integration
@pytest.mark.security
@pytest.mark.skip(reason="INT-CMP-01: Pending Week 2 encrypted vs plaintext comparison.")
def test_int_cmp_01_single_round_encrypted_plaintext_parity() -> None:
    """INT-CMP-01: Decrypted FHE FedAvg matches plaintext FedAvg within tolerance."""


@pytest.mark.integration
@pytest.mark.security
@pytest.mark.skip(reason="INT-CMP-02: Pending Week 2 encrypted vs plaintext comparison.")
def test_int_cmp_02_multi_round_convergence_parity() -> None:
    """INT-CMP-02: Multi-round FHE accuracy/loss matches plaintext baseline within tolerance."""

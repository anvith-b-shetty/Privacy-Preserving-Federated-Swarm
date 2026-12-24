"""Unit tests for dashboard data loading, KPI calculation, and log filtering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dashboard.config import DashboardConfig
from dashboard.data_loader import (
    TelemetryBundle,
    build_class_distribution_df,
    compute_kpis,
    empty_snapshot,
    filter_logs,
    load_telemetry,
    load_telemetry_from_file,
)


@pytest.mark.unit
def test_compute_kpis_from_sample_snapshot(sample_telemetry: dict[str, Any]) -> None:
    bundle = TelemetryBundle(data=sample_telemetry, source="sample")
    kpis = compute_kpis(bundle)

    assert kpis["current_round"] == 3
    assert kpis["global_accuracy"] == pytest.approx(0.67)
    assert kpis["accuracy_delta"] == pytest.approx(0.11)
    assert kpis["global_loss"] == pytest.approx(1.02)
    assert kpis["loss_delta"] == pytest.approx(-0.36)
    assert kpis["active_clients"] == 4
    assert kpis["total_clients"] == 5
    assert kpis["participation_rate"] == pytest.approx(80.0)
    assert kpis["participation_delta"] == pytest.approx(-20.0)
    assert kpis["flagged_actors"] == 1
    assert kpis["fhe_enabled"] is False
    assert kpis["dp_enabled"] is False
    assert kpis["bft_enabled"] is True


@pytest.mark.unit
def test_compute_kpis_empty_snapshot_is_safe() -> None:
    kpis = compute_kpis(TelemetryBundle(data=empty_snapshot(), source="empty"))

    assert kpis["current_round"] == 0
    assert kpis["total_clients"] == 0
    assert kpis["participation_rate"] == 0.0
    assert kpis["accuracy_delta"] is None
    assert kpis["flagged_actors"] == 0


@pytest.mark.unit
def test_filter_logs_by_level_module_client_and_keyword(sample_telemetry: dict[str, Any]) -> None:
    logs = sample_telemetry["logs"]

    assert len(filter_logs(logs, levels=["ERROR"])) == 1
    assert len(filter_logs(logs, modules=["server"])) == 2
    assert len(filter_logs(logs, client_id="client-04")) == 1
    assert len(filter_logs(logs, search_text="dropped")) == 1
    assert filter_logs(logs, levels=["CRITICAL"]) == []


@pytest.mark.unit
def test_build_class_distribution_df_metadata_only(sample_telemetry: dict[str, Any]) -> None:
    df = build_class_distribution_df(sample_telemetry["clients"])
    assert len(df) == 5
    assert "class_0" in df.columns
    assert int(df.loc["client-01", "class_0"]) == 80


@pytest.mark.unit
def test_load_telemetry_from_valid_file(tmp_telemetry_file: Path) -> None:
    bundle = load_telemetry_from_file(tmp_telemetry_file)
    assert bundle.source.startswith("File (")
    assert bundle.warnings == []
    assert len(bundle.training_rounds) == 3


@pytest.mark.unit
def test_load_telemetry_from_invalid_file_returns_warnings(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps({"unexpected": True}), encoding="utf-8")

    bundle = load_telemetry_from_file(bad_file)
    assert bundle.source.startswith("Invalid File")
    assert len(bundle.warnings) >= 1


@pytest.mark.unit
def test_load_telemetry_auto_falls_back_to_sample(
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = DashboardConfig(
        api_base_url="http://127.0.0.1:9",
        api_timeout_sec=0.2,
        telemetry_file=tmp_path / "missing.json",
        sample_telemetry_file=project_root / "dashboard" / "sample_data" / "sample_telemetry.json",
        contract_schema_file=project_root / "docs" / "dashboard-data-contract.json",
    )
    bundle = load_telemetry(config=cfg, prefer_source="auto")
    assert bundle.source == "Sample Mode (Simulated Data)"
    assert len(bundle.warnings) >= 1

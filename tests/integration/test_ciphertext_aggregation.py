"""Integration tests for ciphertext aggregation validation (INT-AGG-01..INT-AGG-06).

Catalog reference: docs/week2-integration-test-cases.md
Uses real TenSEAL CKKS automatically when ``tenseal`` is installed; otherwise uses
the blind masked-additive test fixture in ``fhe_aggregator.py``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from dashboard.data_loader import load_telemetry_from_file
from dashboard.monitoring import ClientMonitor
from tests.integration.fhe_aggregator import (
    CiphertextAggregator,
    create_aggregation_context,
    decrypt_aggregated_envelope,
    encrypt_for_aggregation,
)
from tests.integration.helpers import inspect_payload_privacy


@pytest.mark.integration
def test_int_agg_01_server_aggregates_without_secret_key() -> None:
    """INT-AGG-01: Aggregator averages ciphertexts with public-only context and no secret key."""
    secret_ctx = create_aggregation_context("ctx-agg-01")
    public_ctx = secret_ctx.public_only()

    # Aggregator must refuse a secret-bearing context.
    with pytest.raises(ValueError, match="public-only"):
        CiphertextAggregator(secret_ctx, target_round=1, registered_clients=3)

    aggregator = CiphertextAggregator(public_ctx, target_round=1, registered_clients=3)
    for idx, values in enumerate(
        (
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 4.0, 6.0, 8.0],
            [3.0, 6.0, 9.0, 12.0],
        ),
        start=1,
    ):
        env = encrypt_for_aggregation(
            secret_ctx, np.array(values), client_id=f"client-0{idx}", round_num=1, sample_count=100
        )
        ok, reason = aggregator.submit(env)
        assert ok is True, reason

    agg_env, summary = aggregator.aggregate()
    assert summary["active_clients"] == 3
    assert summary["fhe_enabled"] is True

    # Server cannot decrypt using public_ctx.
    with pytest.raises(PermissionError, match="secret-bearing"):
        decrypt_aggregated_envelope(public_ctx, agg_env)

    # Test harness (holding secret_ctx) confirms exact finite aggregated vector.
    decrypted = decrypt_aggregated_envelope(secret_ctx, agg_env)
    assert decrypted.shape == (4,)
    assert np.all(np.isfinite(decrypted))
    np.testing.assert_allclose(decrypted, np.array([2.0, 4.0, 6.0, 8.0]), atol=1e-3)


@pytest.mark.integration
def test_int_agg_02_partial_participation_encrypted_aggregation() -> None:
    """INT-AGG-02: Partial participation (3/5 clients) normalizes across active samples only."""
    secret_ctx = create_aggregation_context("ctx-agg-02")
    aggregator = CiphertextAggregator(secret_ctx.public_only(), target_round=2, registered_clients=5)

    updates = [
        ("client-01", 100, np.array([1.0, 0.0, 2.0])),
        ("client-02", 300, np.array([3.0, 4.0, 2.0])),
        ("client-04", 100, np.array([5.0, 0.0, 2.0])),
    ]
    for cid, count, vec in updates:
        env = encrypt_for_aggregation(secret_ctx, vec, client_id=cid, round_num=2, sample_count=count)
        assert aggregator.submit(env)[0] is True

    agg_env, summary = aggregator.aggregate()
    assert summary["active_clients"] == 3
    assert summary["total_clients"] == 5
    assert summary["total_samples"] == 500
    assert summary["participation_rate"] == pytest.approx(60.0)

    # Expected: (100*[1,0,2] + 300*[3,4,2] + 100*[5,0,2]) / 500 = [3.0, 2.4, 2.0]
    decrypted = decrypt_aggregated_envelope(secret_ctx, agg_env)
    np.testing.assert_allclose(decrypted, np.array([3.0, 2.4, 2.0]), atol=1e-3)


@pytest.mark.integration
def test_int_agg_03_duplicate_or_stale_ciphertext_ignored() -> None:
    """INT-AGG-03: Duplicate same-round and stale prior-round updates are dropped cleanly."""
    secret_ctx = create_aggregation_context("ctx-agg-03")
    monitor = ClientMonitor()
    for cid in ("client-01", "client-02"):
        monitor.register_client(cid, sample_count=100, class_distribution={"0": 100})

    aggregator = CiphertextAggregator(
        secret_ctx.public_only(), target_round=2, registered_clients=2, monitor=monitor
    )

    c1_valid = encrypt_for_aggregation(secret_ctx, np.array([2.0, 2.0]), client_id="client-01", round_num=2, sample_count=100)
    c1_dup = encrypt_for_aggregation(secret_ctx, np.array([999.0, 999.0]), client_id="client-01", round_num=2, sample_count=100)
    c2_stale = encrypt_for_aggregation(secret_ctx, np.array([888.0, 888.0]), client_id="client-02", round_num=1, sample_count=100)
    c2_valid = encrypt_for_aggregation(secret_ctx, np.array([6.0, 4.0]), client_id="client-02", round_num=2, sample_count=100)

    assert aggregator.submit(c1_valid)[0] is True
    assert aggregator.submit(c1_dup)[0] is False
    assert aggregator.submit(c2_stale)[0] is False
    assert aggregator.submit(c2_valid)[0] is True

    agg_env, summary = aggregator.aggregate()
    assert summary["rejected_clients_count"] == 2
    decrypted = decrypt_aggregated_envelope(secret_ctx, agg_env)
    np.testing.assert_allclose(decrypted, np.array([4.0, 3.0]), atol=1e-3)

    events = monitor.build_snapshot()["security_events"]
    assert sum(1 for e in events if e["event_type"] == "stale_update") == 2


@pytest.mark.integration
def test_int_agg_04_mismatched_dimension_rejected() -> None:
    """INT-AGG-04: Encrypted vector with mismatched dimension is rejected and flagged."""
    secret_ctx = create_aggregation_context("ctx-agg-04")
    monitor = ClientMonitor()
    for cid in ("client-01", "client-02", "client-03"):
        monitor.register_client(cid, sample_count=50, class_distribution={"1": 50})

    aggregator = CiphertextAggregator(
        secret_ctx.public_only(), target_round=1, registered_clients=3, monitor=monitor
    )

    e1 = encrypt_for_aggregation(secret_ctx, np.array([1.0, 3.0, 5.0, 7.0]), client_id="client-01", round_num=1, sample_count=50)
    e2_bad = encrypt_for_aggregation(secret_ctx, np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), client_id="client-02", round_num=1, sample_count=50)
    e3 = encrypt_for_aggregation(secret_ctx, np.array([3.0, 5.0, 7.0, 9.0]), client_id="client-03", round_num=1, sample_count=50)

    assert aggregator.submit(e1)[0] is True
    ok_bad, reason = aggregator.submit(e2_bad)
    assert ok_bad is False and "Dimension mismatch" in reason
    assert aggregator.submit(e3)[0] is True

    agg_env, summary = aggregator.aggregate()
    assert summary["active_clients"] == 2
    assert summary["rejected_clients_count"] == 1
    np.testing.assert_allclose(decrypt_aggregated_envelope(secret_ctx, agg_env), np.array([2.0, 4.0, 6.0, 8.0]), atol=1e-3)

    by_id = {c["client_id"]: c for c in monitor.build_snapshot()["clients"]}
    assert by_id["client-02"]["is_flagged"] is True
    assert by_id["client-01"]["is_flagged"] is False


@pytest.mark.integration
def test_int_agg_05_multi_round_ciphertext_stability() -> None:
    """INT-AGG-05: Three consecutive encrypted aggregation rounds remain finite and stable."""
    secret_ctx = create_aggregation_context("ctx-agg-05")
    public_ctx = secret_ctx.public_only()
    global_weights = np.array([0.0, 0.5, -0.5, 1.0, -1.0, 0.25], dtype=np.float64)

    for rnd in range(1, 4):
        aggregator = CiphertextAggregator(public_ctx, target_round=rnd, registered_clients=3)
        for idx, shift in enumerate((-0.1, 0.0, 0.2), start=1):
            local = global_weights + (0.05 * rnd) + shift
            env = encrypt_for_aggregation(
                secret_ctx, local, client_id=f"client-0{idx}", round_num=rnd, sample_count=100
            )
            assert aggregator.submit(env)[0] is True

        agg_env, summary = aggregator.aggregate()
        assert summary["active_clients"] == 3
        global_weights = decrypt_aggregated_envelope(secret_ctx, agg_env)
        assert np.all(np.isfinite(global_weights))

    # Mean shift per round = ( -0.1 + 0.0 + 0.2 ) / 3 = +1/30; sum(0.05*r for r=1..3)=0.3; total=+0.4
    expected = np.array([0.0, 0.5, -0.5, 1.0, -1.0, 0.25]) + 0.4
    np.testing.assert_allclose(global_weights, expected, atol=1e-2)


@pytest.mark.integration
def test_int_agg_06_aggregation_timing_and_telemetry_contract(tmp_path: Path) -> None:
    """INT-AGG-06: Aggregation overhead and FHE flags persist cleanly to dashboard telemetry."""
    secret_ctx = create_aggregation_context("ctx-agg-06")
    monitor = ClientMonitor()
    for idx in (1, 2):
        monitor.register_client(f"client-0{idx}", sample_count=128, class_distribution={"0": 128})

    aggregator = CiphertextAggregator(
        secret_ctx.public_only(), target_round=1, registered_clients=2, monitor=monitor
    )
    for idx in (1, 2):
        vec = np.linspace(-1.0, 1.0, 32, dtype=np.float64) + idx * 0.1
        env = encrypt_for_aggregation(secret_ctx, vec, client_id=f"client-0{idx}", round_num=1, sample_count=128)
        assert aggregator.submit(env)[0] is True

    _, summary = aggregator.aggregate()
    assert summary["encryption_overhead_sec"] >= 0.0
    assert summary["payload_size_mb"] >= 0.0

    monitor.record_training_round(
        round_num=1,
        global_accuracy=0.64,
        global_loss=1.09,
        active_clients=summary["active_clients"],
        total_clients=summary["total_clients"],
        payload_size_mb=summary["payload_size_mb"],
        fhe_enabled=summary["fhe_enabled"],
        fhe_scheme=summary["fhe_scheme"],
        encryption_overhead_sec=summary["encryption_overhead_sec"],
        rejected_clients_count=summary["rejected_clients_count"],
        timestamp=datetime(2027, 1, 1, 13, 55, 0, tzinfo=timezone.utc),
    )

    out_path = tmp_path / "agg_telemetry.json"
    monitor.save_snapshot(out_path, run_id="week2-agg-06")
    bundle = load_telemetry_from_file(out_path)
    assert bundle.warnings == []
    assert inspect_payload_privacy(bundle.data) == []
    r1 = bundle.training_rounds[0]
    assert r1["fhe_enabled"] is True
    assert r1["fhe_scheme"] == "CKKS"
    assert r1["encryption_overhead_sec"] >= 0.0

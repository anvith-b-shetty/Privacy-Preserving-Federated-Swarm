"""Integration tests for encrypted model-weight transmission (INT-TX-01..INT-TX-06).

Catalog reference: docs/week2-integration-test-cases.md
Uses real TenSEAL CKKS automatically when ``tenseal`` is installed; otherwise uses
the deterministic opaque transport envelope fixture in ``fhe_transport.py``.
"""

from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from dashboard.data_loader import load_telemetry_from_file
from dashboard.monitoring import ClientMonitor, StructuredLogger
from tests.integration.fhe_transport import (
    MockEncryptedUploadServer,
    create_test_context,
    encrypt_weight_envelope,
    scan_wire_payload_for_leaks,
    transmit_encrypted_update,
)
from tests.integration.helpers import inspect_payload_privacy


@pytest.mark.integration
def test_int_tx_01_serialized_ciphertext_envelope() -> None:
    """INT-TX-01: Client encrypts/serializes weights and server accepts via HTTP POST."""
    client_ctx = create_test_context("ctx-ckks-tx01")
    server = MockEncryptedUploadServer(server_ctx=client_ctx)
    weights = np.array([0.123456, -1.987654, 3.141592, 0.555555], dtype=np.float64)

    envelope, elapsed = encrypt_weight_envelope(
        client_ctx,
        weights,
        client_id="client-01",
        round_num=1,
        sample_count=120,
    )
    ok, status_code, body = transmit_encrypted_update(
        "http://mock-server:8000/updates/encrypted",
        envelope,
        server.transport(),
    )

    assert elapsed >= 0.0
    assert ok is True
    assert status_code == 200
    assert body == {
        "status": "accepted",
        "client_id": "client-01",
        "round": 1,
        "context_id": "ctx-ckks-tx01",
    }
    assert len(server.accepted_updates) == 1
    assert server.accepted_updates[0]["sample_count"] == 120


@pytest.mark.integration
def test_int_tx_02_no_plaintext_weights_or_secret_keys_on_wire() -> None:
    """INT-TX-02: Wire payload holds opaque ciphertext only; leaked keys are rejected (403)."""
    ctx = create_test_context("ctx-ckks-tx02")
    server = MockEncryptedUploadServer(server_ctx=ctx)
    weights = np.array([42.1337, -99.8765, 12.345678], dtype=np.float64)

    envelope, _ = encrypt_weight_envelope(
        ctx,
        weights,
        client_id="client-01",
        round_num=1,
        sample_count=100,
    )
    ok, status_code, _ = transmit_encrypted_update(
        "http://mock-server:8000/updates/encrypted",
        envelope,
        server.transport(),
    )
    assert ok is True and status_code == 200

    # Inspect the exact bytes sent across HTTP transport.
    raw_body = server.last_raw_request_body.decode("utf-8")
    parsed_body = json.loads(raw_body)
    assert scan_wire_payload_for_leaks(parsed_body) == []
    for val in ("42.1337", "-99.8765", "12.345678"):
        assert val not in raw_body

    # Smuggling secret_key or plaintext_weights must be rejected with HTTP 403.
    leaky = dict(envelope, secret_key="leaked-secret", plaintext_weights=weights.tolist())
    ok_bad, bad_status, bad_body = transmit_encrypted_update(
        "http://mock-server:8000/updates/encrypted",
        leaky,
        server.transport(),
    )
    assert ok_bad is False
    assert bad_status == 403
    assert "Forbidden" in bad_body["reason"]


@pytest.mark.integration
def test_int_tx_03_corrupted_ciphertext_rejected() -> None:
    """INT-TX-03: Bit-flipped, truncated, and non-base64 ciphertexts are rejected (400)."""
    ctx = create_test_context("ctx-ckks-tx03")
    monitor = ClientMonitor()
    monitor.register_client("client-01", sample_count=100, class_distribution={"0": 100})
    monitor.register_client("client-02", sample_count=100, class_distribution={"1": 100})
    server = MockEncryptedUploadServer(server_ctx=ctx, monitor=monitor)

    good_env, _ = encrypt_weight_envelope(
        ctx, np.array([0.5, -0.5, 1.0]), client_id="client-01", round_num=1, sample_count=100
    )

    # 1. Bit-flipped ciphertext (SHA-256 mismatch)
    raw = bytearray(base64.b64decode(good_env["ciphertext_b64"]))
    raw[-1] ^= 0xFF
    flipped_env = dict(good_env, client_id="client-02", ciphertext_b64=base64.b64encode(bytes(raw)).decode("ascii"))

    # 2. Truncated ciphertext
    truncated = bytes(raw[:10])
    truncated_env = dict(good_env, client_id="client-02", ciphertext_b64=base64.b64encode(truncated).decode("ascii"))

    # 3. Non-base64 garbage
    garbage_env = dict(good_env, client_id="client-02", ciphertext_b64="!!!not-base64!!!")

    # Valid upload succeeds; all 3 corrupted uploads fail with 400.
    assert transmit_encrypted_update("http://mock-server:8000/updates/encrypted", good_env, server.transport())[1] == 200
    for bad_env in (flipped_env, truncated_env, garbage_env):
        ok, status, body = transmit_encrypted_update(
            "http://mock-server:8000/updates/encrypted", bad_env, server.transport()
        )
        assert ok is False and status == 400
        assert body["status"] == "rejected"

    assert len(server.accepted_updates) == 1
    assert len(server.rejected_updates) == 3

    snap = monitor.build_snapshot()
    by_id = {c["client_id"]: c for c in snap["clients"]}
    assert by_id["client-01"]["is_flagged"] is False
    assert by_id["client-02"]["is_flagged"] is True
    assert sum(1 for e in snap["security_events"] if e["event_type"] == "invalid_payload") == 3


@pytest.mark.integration
def test_int_tx_04_wrong_context_rejected() -> None:
    """INT-TX-04: Ciphertext created under a foreign context ID is rejected (403)."""
    server_ctx = create_test_context("ctx-ckks-server")
    foreign_ctx = create_test_context("ctx-ckks-foreign")
    monitor = ClientMonitor()
    monitor.register_client("client-03", sample_count=80, class_distribution={"2": 80})
    server = MockEncryptedUploadServer(server_ctx=server_ctx, monitor=monitor)

    foreign_env, _ = encrypt_weight_envelope(
        foreign_ctx, np.array([1.0, 2.0, 3.0]), client_id="client-03", round_num=2, sample_count=80
    )
    ok, status, body = transmit_encrypted_update(
        "http://mock-server:8000/updates/encrypted", foreign_env, server.transport()
    )

    assert ok is False
    assert status == 403
    assert "Context mismatch" in body["reason"]
    assert len(server.accepted_updates) == 0
    assert monitor.build_snapshot()["security_events"][0]["event_type"] == "invalid_payload"


@pytest.mark.integration
def test_int_tx_05_transmission_timeout_and_retry() -> None:
    """INT-TX-05: Transient timeout recovers on retry; persistent timeout logs event cleanly."""
    ctx = create_test_context("ctx-ckks-tx05")
    env, _ = encrypt_weight_envelope(
        ctx, np.array([0.25, 0.75]), client_id="client-04", round_num=1, sample_count=60
    )

    # Case A: Fails once, succeeds on retry 2.
    logger_ok = StructuredLogger()
    server_flaky = MockEncryptedUploadServer(server_ctx=ctx, fail_first_n_timeouts=1)
    ok, status, _ = transmit_encrypted_update(
        "http://mock-server:8000/updates/encrypted",
        env,
        server_flaky.transport(),
        logger=logger_ok,
        max_retries=2,
    )
    assert ok is True and status == 200
    assert server_flaky.attempts == 2
    assert any(entry["level"] == "WARNING" for entry in logger_ok.get_entries())
    assert any(entry["level"] == "INFO" and entry["module"] == "privacy" for entry in logger_ok.get_entries())

    # Case B: Always times out beyond max_retries -> logs client_timeout event safely.
    logger_fail = StructuredLogger()
    monitor = ClientMonitor(logger=logger_fail)
    monitor.register_client("client-04", sample_count=60, class_distribution={"0": 60})
    server_down = MockEncryptedUploadServer(server_ctx=ctx, fail_first_n_timeouts=5)
    ok_fail, status_fail, body_fail = transmit_encrypted_update(
        "http://mock-server:8000/updates/encrypted",
        env,
        server_down.transport(),
        logger=logger_fail,
        monitor=monitor,
        max_retries=1,
    )
    assert ok_fail is False and status_fail == 0
    assert body_fail["status"] == "timeout"
    assert server_down.attempts == 2
    assert any(e["event_type"] == "client_timeout" for e in monitor.build_snapshot()["security_events"])


@pytest.mark.integration
def test_int_tx_06_encrypted_payload_size_telemetry(tmp_path: Path) -> None:
    """INT-TX-06: Ciphertext expansion size and FHE flags persist cleanly to dashboard telemetry."""
    ctx = create_test_context("ctx-ckks-tx06")
    weights = np.linspace(-1.0, 1.0, 64, dtype=np.float64)
    env, elapsed = encrypt_weight_envelope(
        ctx, weights, client_id="client-01", round_num=1, sample_count=150
    )

    assert env["encrypted_bytes"] > env["plaintext_bytes"]
    payload_mb = round(env["encrypted_bytes"] / (1024 * 1024), 6)

    monitor = ClientMonitor()
    monitor.register_client("client-01", sample_count=150, class_distribution={"0": 100, "1": 50})
    monitor.record_training_round(
        round_num=1,
        global_accuracy=0.61,
        global_loss=1.22,
        active_clients=1,
        total_clients=1,
        payload_size_mb=payload_mb,
        fhe_enabled=True,
        fhe_scheme=ctx.scheme,
        encryption_overhead_sec=elapsed,
        timestamp=datetime(2026, 12, 31, 16, 0, 0, tzinfo=timezone.utc),
    )

    out = tmp_path / "tx_telemetry.json"
    monitor.save_snapshot(out, run_id="week2-tx-06")

    bundle = load_telemetry_from_file(out)
    assert bundle.warnings == []
    assert inspect_payload_privacy(bundle.data) == []
    round_1 = bundle.training_rounds[0]
    assert round_1["fhe_enabled"] is True
    assert round_1["fhe_scheme"] == "CKKS"
    assert round_1["payload_size_mb"] == pytest.approx(round(payload_mb, 3))
    assert round_1["encryption_overhead_sec"] >= 0.0

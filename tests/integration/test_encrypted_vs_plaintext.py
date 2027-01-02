"""Encrypted vs. plaintext FedAvg parity & overhead tests (INT-CMP-01..INT-CMP-04).

Catalog reference: docs/week2-integration-test-cases.md
Uses real TenSEAL CKKS automatically when ``tenseal`` is installed; otherwise uses
the blind masked-additive test fixture in ``fhe_aggregator.py``.
"""

from __future__ import annotations

import time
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
from tests.integration.helpers import (
    create_synthetic_non_iid_partitions,
    fedavg_reference,
    inspect_payload_privacy,
)


def _generate_linear_binary_data(
    num_samples: int = 400,
    num_features: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a reproducible binary classification dataset split into train/val."""
    rng = np.random.default_rng(seed)
    true_w = rng.normal(0.0, 1.0, size=num_features)
    x = rng.normal(0.0, 1.0, size=(num_samples, num_features))
    logits = x @ true_w + rng.normal(0.0, 0.25, size=num_samples)
    y = (logits > 0.0).astype(np.float64)
    split = int(num_samples * 0.8)
    return x[:split], y[:split], x[split:], y[split:]


def _local_logistic_update(
    weights: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    lr: float = 0.25,
    steps: int = 3,
) -> np.ndarray:
    """Run deterministic local gradient descent steps for a binary logistic model."""
    w = weights.copy()
    n = max(1, len(x))
    for _ in range(steps):
        z = np.clip(x @ w, -30.0, 30.0)
        preds = 1.0 / (1.0 + np.exp(-z))
        grad = (x.T @ (preds - y)) / n
        w -= lr * grad
    return w


def _eval_logistic(weights: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Compute validation accuracy and binary cross-entropy loss."""
    z = np.clip(x @ weights, -30.0, 30.0)
    probs = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-7, 1.0 - 1e-7)
    preds = (probs >= 0.5).astype(np.float64)
    acc = float(np.mean(preds == y))
    loss = float(-np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs)))
    return acc, loss


def run_parity_comparison(
    *,
    num_clients: int = 4,
    num_rounds: int = 5,
    seed: int = 42,
) -> dict:
    """Run identical federated training in plaintext and encrypted modes and compare."""
    x_train, y_train, x_val, y_val = _generate_linear_binary_data(
        num_samples=400, num_features=8, seed=seed
    )
    rng = np.random.default_rng(seed)
    indices = np.arange(len(x_train))
    rng.shuffle(indices)
    splits = np.array_split(indices, num_clients)
    client_counts = [len(s) for s in splits]

    secret_ctx = create_aggregation_context("ctx-ckks-cmp")
    public_ctx = secret_ctx.public_only()

    w_plain = np.zeros(x_train.shape[1], dtype=np.float64)
    w_enc = np.zeros(x_train.shape[1], dtype=np.float64)
    round_rows: list[dict] = []

    for rnd in range(1, num_rounds + 1):
        # Plaintext round
        t0 = time.perf_counter()
        plain_updates = [
            _local_logistic_update(w_plain, x_train[s], y_train[s]) for s in splits
        ]
        w_plain = fedavg_reference(plain_updates, client_counts)
        plain_sec = time.perf_counter() - t0
        plain_acc, plain_loss = _eval_logistic(w_plain, x_val, y_val)

        # Encrypted round (same local training rule, blind public-only aggregator)
        t1 = time.perf_counter()
        aggregator = CiphertextAggregator(
            public_ctx, target_round=rnd, registered_clients=num_clients
        )
        plain_bytes = 0
        enc_bytes = 0
        for idx, (s, count) in enumerate(zip(splits, client_counts), start=1):
            local_w = _local_logistic_update(w_enc, x_train[s], y_train[s])
            env = encrypt_for_aggregation(
                secret_ctx, local_w, client_id=f"client-0{idx}", round_num=rnd, sample_count=count
            )
            plain_bytes += env["plaintext_bytes"]
            enc_bytes += env["encrypted_bytes"]
            assert aggregator.submit(env)[0] is True

        agg_env, summary = aggregator.aggregate()
        w_enc = decrypt_aggregated_envelope(secret_ctx, agg_env)
        enc_sec = time.perf_counter() - t1
        enc_acc, enc_loss = _eval_logistic(w_enc, x_val, y_val)

        diff = np.abs(w_enc - w_plain)
        round_rows.append(
            {
                "round": rnd,
                "plain_acc": round(plain_acc, 6),
                "enc_acc": round(enc_acc, 6),
                "acc_diff": round(abs(enc_acc - plain_acc), 6),
                "plain_loss": round(plain_loss, 6),
                "enc_loss": round(enc_loss, 6),
                "loss_diff": round(abs(enc_loss - plain_loss), 6),
                "weight_mae": round(float(np.mean(diff)), 8),
                "weight_max_err": round(float(np.max(diff)), 8),
                "plain_bytes": plain_bytes,
                "enc_bytes": enc_bytes,
                "size_ratio": round(enc_bytes / max(1, plain_bytes), 4),
                "plain_sec": round(plain_sec, 6),
                "enc_sec": round(enc_sec, 6),
                "aggregation_overhead_sec": summary["encryption_overhead_sec"],
            }
        )

    return {
        "backend": secret_ctx.backend,
        "scheme": secret_ctx.scheme,
        "num_clients": num_clients,
        "num_rounds": num_rounds,
        "rounds": round_rows,
    }


@pytest.mark.integration
def test_int_cmp_01_single_round_encrypted_plaintext_parity() -> None:
    """INT-CMP-01: Single-round decrypted FHE FedAvg matches plaintext FedAvg within tolerance."""
    rng = np.random.default_rng(101)
    sample_counts = [100, 150, 200, 50]
    client_weights = [rng.normal(0.0, 1.0, size=64) for _ in sample_counts]

    expected = fedavg_reference(client_weights, sample_counts)

    secret_ctx = create_aggregation_context("ctx-cmp-01")
    aggregator = CiphertextAggregator(
        secret_ctx.public_only(), target_round=1, registered_clients=len(sample_counts)
    )
    for idx, (vec, count) in enumerate(zip(client_weights, sample_counts), start=1):
        env = encrypt_for_aggregation(
            secret_ctx, vec, client_id=f"client-0{idx}", round_num=1, sample_count=count
        )
        assert aggregator.submit(env)[0] is True

    agg_env, _ = aggregator.aggregate()
    actual = decrypt_aggregated_envelope(secret_ctx, agg_env)

    assert np.all(np.isfinite(actual))
    abs_err = np.abs(actual - expected)
    assert float(np.mean(abs_err)) < 1e-3
    assert float(np.max(abs_err)) < 1e-2


@pytest.mark.integration
def test_int_cmp_02_multi_round_convergence_parity() -> None:
    """INT-CMP-02: Multi-round encrypted training tracks plaintext accuracy & loss tightly."""
    report = run_parity_comparison(num_clients=4, num_rounds=5, seed=42)
    rows = report["rounds"]

    assert len(rows) == 5
    # Both plaintext and encrypted training must improve over rounds.
    assert rows[-1]["plain_acc"] >= rows[0]["plain_acc"]
    assert rows[-1]["enc_acc"] >= rows[0]["enc_acc"]
    assert rows[-1]["plain_loss"] < rows[0]["plain_loss"]
    assert rows[-1]["enc_loss"] < rows[0]["enc_loss"]

    # Round-by-round parity bounds.
    for row in rows:
        assert row["acc_diff"] <= 0.02
        assert row["loss_diff"] <= 0.05
        assert row["weight_mae"] < 1e-3
        assert row["weight_max_err"] < 1e-2


@pytest.mark.integration
def test_int_cmp_03_skewed_non_iid_weighting_parity() -> None:
    """INT-CMP-03: Highly skewed sample counts produce identical weighting in FHE vs plaintext."""
    _, partitions, _ = create_synthetic_non_iid_partitions(
        num_samples=500, num_classes=5, num_clients=4, alpha=0.2, seed=9
    )
    sample_counts = [max(1, len(idxs)) for idxs in partitions.values()]
    rng = np.random.default_rng(9)
    client_weights = [rng.normal(idx * 0.5, 0.4, size=24) for idx in range(len(sample_counts))]

    expected = fedavg_reference(client_weights, sample_counts)

    secret_ctx = create_aggregation_context("ctx-cmp-03")
    aggregator = CiphertextAggregator(
        secret_ctx.public_only(), target_round=1, registered_clients=len(sample_counts)
    )
    for idx, (vec, count) in enumerate(zip(client_weights, sample_counts), start=1):
        env = encrypt_for_aggregation(
            secret_ctx, vec, client_id=f"client-0{idx}", round_num=1, sample_count=count
        )
        assert aggregator.submit(env)[0] is True

    agg_env, _ = aggregator.aggregate()
    actual = decrypt_aggregated_envelope(secret_ctx, agg_env)

    abs_err = np.abs(actual - expected)
    assert float(np.mean(abs_err)) < 1e-3
    assert float(np.max(abs_err)) < 1e-2


@pytest.mark.integration
def test_int_cmp_04_overhead_ratio_and_telemetry(tmp_path: Path) -> None:
    """INT-CMP-04: Overhead ratios are finite, positive, and persist cleanly to telemetry."""
    report = run_parity_comparison(num_clients=3, num_rounds=3, seed=7)
    last = report["rounds"][-1]

    assert last["enc_bytes"] >= last["plain_bytes"] > 0
    assert np.isfinite(last["size_ratio"]) and last["size_ratio"] >= 1.0
    assert np.isfinite(last["enc_sec"]) and last["enc_sec"] >= 0.0
    assert np.isfinite(last["plain_sec"]) and last["plain_sec"] >= 0.0

    monitor = ClientMonitor()
    for idx in range(1, 4):
        monitor.register_client(f"client-0{idx}", sample_count=100, class_distribution={"0": 100})

    for row in report["rounds"]:
        monitor.record_training_round(
            round_num=row["round"],
            global_accuracy=row["enc_acc"],
            global_loss=row["enc_loss"],
            centralized_baseline_accuracy=row["plain_acc"],
            active_clients=3,
            total_clients=3,
            payload_size_mb=round(row["enc_bytes"] / (1024 * 1024), 6),
            fhe_enabled=True,
            fhe_scheme=report["scheme"],
            encryption_overhead_sec=row["aggregation_overhead_sec"],
            timestamp=datetime(2027, 1, 2, 12, 20, row["round"], tzinfo=timezone.utc),
        )

    out_path = tmp_path / "cmp_telemetry.json"
    monitor.save_snapshot(out_path, run_id="week2-cmp-04")
    bundle = load_telemetry_from_file(out_path)
    assert bundle.warnings == []
    assert inspect_payload_privacy(bundle.data) == []
    assert bundle.training_rounds[-1]["centralized_baseline_accuracy"] == pytest.approx(last["plain_acc"])
    assert bundle.training_rounds[-1]["fhe_enabled"] is True

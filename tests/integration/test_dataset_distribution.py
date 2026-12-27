"""Integration tests for non-IID dataset distribution and metadata privacy."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from dashboard.data_loader import (
    build_class_distribution_df,
    load_telemetry_from_file,
    validate_telemetry_payload,
)
from dashboard.monitoring import ClientMonitor
from tests.integration.helpers import (
    check_partition_invariants,
    compute_label_entropy,
    create_synthetic_non_iid_partitions,
    inspect_payload_privacy,
)


@pytest.mark.integration
@pytest.mark.parametrize("seed,num_clients", [(1, 5), (42, 8), (99, 12)])
def test_non_iid_partitions_are_disjoint_and_complete(seed: int, num_clients: int) -> None:
    """Every sample is assigned to exactly one client with no overlap or loss."""
    total_samples = 600
    labels, partitions, class_dists = create_synthetic_non_iid_partitions(
        num_samples=total_samples,
        num_classes=5,
        num_clients=num_clients,
        alpha=0.25,
        seed=seed,
    )

    assert len(labels) == total_samples
    assert check_partition_invariants(total_samples, partitions) == []
    assert sum(sum(dist.values()) for dist in class_dists.values()) == total_samples


@pytest.mark.integration
def test_non_iid_label_skew_differs_from_iid() -> None:
    """Low Dirichlet alpha produces markedly lower label entropy than near-IID splits."""
    num_classes = 5
    _, _, non_iid_dists = create_synthetic_non_iid_partitions(
        num_samples=1000, num_classes=num_classes, num_clients=10, alpha=0.15, seed=7
    )
    _, _, iid_dists = create_synthetic_non_iid_partitions(
        num_samples=1000, num_classes=num_classes, num_clients=10, alpha=100.0, seed=7
    )

    non_iid_entropies = [compute_label_entropy(d, num_classes) for d in non_iid_dists.values() if d]
    iid_entropies = [compute_label_entropy(d, num_classes) for d in iid_dists.values() if d]

    assert sum(non_iid_entropies) / len(non_iid_entropies) < 0.65
    assert sum(iid_entropies) / len(iid_entropies) > 0.90


@pytest.mark.integration
def test_non_iid_distribution_ingests_cleanly_into_monitor_and_dashboard() -> None:
    """Non-IID metadata flows cleanly from partitioning -> ClientMonitor -> DataFrame."""
    base_time = datetime(2026, 12, 27, 10, 0, 0, tzinfo=timezone.utc)
    _, partitions, class_dists = create_synthetic_non_iid_partitions(
        num_samples=400, num_classes=5, num_clients=6, alpha=0.3, seed=21
    )

    monitor = ClientMonitor()
    for cid, indices in partitions.items():
        monitor.register_client(
            client_id=cid,
            sample_count=len(indices),
            class_distribution=class_dists[cid],
            timestamp=base_time,
        )

    snapshot = monitor.build_snapshot(run_id="non-iid-check", generated_at=base_time)
    assert validate_telemetry_payload(snapshot) == []
    assert inspect_payload_privacy(snapshot) == []

    df = build_class_distribution_df(snapshot["clients"])
    assert int(df.to_numpy().sum()) == 400
    for cid, dist in class_dists.items():
        for label, count in dist.items():
            assert int(df.loc[cid, f"class_{label}"]) == count


@pytest.mark.integration
def test_non_iid_edge_case_handles_empty_shard() -> None:
    """Empty client shards must not crash monitoring or class distribution rendering."""
    base_time = datetime(2026, 12, 27, 10, 0, 0, tzinfo=timezone.utc)
    monitor = ClientMonitor()
    monitor.register_client("client-01", sample_count=0, class_distribution={}, timestamp=base_time)
    monitor.register_client("client-02", sample_count=25, class_distribution={"0": 20, "1": 5}, timestamp=base_time)

    snapshot = monitor.build_snapshot(generated_at=base_time)
    assert validate_telemetry_payload(snapshot) == []

    df = build_class_distribution_df(snapshot["clients"])
    assert len(df) == 1
    assert int(df.loc["client-02", "class_0"]) == 20


@pytest.mark.integration
def test_no_raw_data_in_outbound_client_payload() -> None:
    """TC-CL-01: Outbound telemetry contains only metadata; nested leaks are caught."""
    base_time = datetime(2026, 12, 27, 10, 0, 0, tzinfo=timezone.utc)
    monitor = ClientMonitor()
    monitor.register_client("client-01", sample_count=50, class_distribution={"0": 40, "1": 10}, timestamp=base_time)
    clean_snapshot = monitor.build_snapshot(generated_at=base_time)
    assert inspect_payload_privacy(clean_snapshot) == []

    nested_leak = {
        "client_id": "client-01",
        "payload": {"meta": {"raw_features": [[0.1, 0.2]]}, "secret_key": "exposed"},
    }
    violations = inspect_payload_privacy(nested_leak)
    assert any("raw_features" in v for v in violations)
    assert any("secret_key" in v for v in violations)


@pytest.mark.integration
def test_partition_reproducibility_with_fixed_seed() -> None:
    """Identical random seeds must yield identical client splits and label distributions."""
    _, part_a, dist_a = create_synthetic_non_iid_partitions(num_samples=300, alpha=0.3, seed=123)
    _, part_b, dist_b = create_synthetic_non_iid_partitions(num_samples=300, alpha=0.3, seed=123)
    _, part_c, _ = create_synthetic_non_iid_partitions(num_samples=300, alpha=0.3, seed=456)

    assert part_a == part_b
    assert dist_a == dist_b
    assert part_a != part_c


@pytest.mark.integration
def test_generated_telemetry_file_distribution_is_consistent(project_root: Path) -> None:
    """Validate logs/telemetry.json metadata consistency whenever present locally."""
    telemetry_path = project_root / "logs" / "telemetry.json"
    if not telemetry_path.exists():
        pytest.skip("logs/telemetry.json not generated yet; run dashboard.simulate_monitoring.")

    bundle = load_telemetry_from_file(telemetry_path)
    assert bundle.warnings == []
    assert inspect_payload_privacy(bundle.data) == []
    assert len(bundle.clients) >= 1

    for client in bundle.clients:
        dist = client.get("class_distribution") or {}
        if dist:
            assert sum(dist.values()) == client["sample_count"]

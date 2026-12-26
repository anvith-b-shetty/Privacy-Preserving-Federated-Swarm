"""Generate local client monitoring and logging telemetry for the dashboard.

Usage:
    python -m dashboard.simulate_monitoring --clients 6 --rounds 5
"""

from __future__ import annotations

import argparse
import random
from datetime import timedelta
from pathlib import Path

from dashboard.config import DEFAULT_CONFIG
from dashboard.monitoring import ClientMonitor, StructuredLogger, utc_now


def run_simulation(
    *,
    num_clients: int = 6,
    num_rounds: int = 5,
    telemetry_path: Path = DEFAULT_CONFIG.telemetry_file,
    log_path: Path = DEFAULT_CONFIG.events_log_file,
    timeout_sec: float = DEFAULT_CONFIG.heartbeat_timeout_sec,
    seed: int = 42,
) -> dict[str, int | str]:
    """Run a deterministic local monitoring & logging simulation."""
    rng = random.Random(seed)
    start_time = utc_now() - timedelta(seconds=(num_rounds + 2) * 20)

    # Start with a fresh JSONL file for this simulation run.
    if log_path.exists():
        log_path.unlink()

    logger = StructuredLogger(log_file=log_path)
    monitor = ClientMonitor(logger=logger, heartbeat_timeout_sec=timeout_sec)

    client_ids = [f"client-{idx:02d}" for idx in range(1, num_clients + 1)]
    for idx, cid in enumerate(client_ids):
        primary_class = idx % 5
        secondary_class = (idx + 1) % 5
        tertiary_class = (idx + 2) % 5
        dist = {
            str(primary_class): rng.randint(65, 110),
            str(secondary_class): rng.randint(20, 45),
            str(tertiary_class): rng.randint(5, 15),
        }
        monitor.register_client(
            client_id=cid,
            sample_count=sum(dist.values()),
            class_distribution=dist,
            timestamp=start_time,
        )

    dropout_client = client_ids[-1] if num_clients >= 2 else None
    flagged_client = client_ids[-2] if num_clients >= 3 else None

    accuracy = 0.36
    loss = 1.95
    for rnd in range(1, num_rounds + 1):
        round_time = start_time + timedelta(seconds=rnd * 20)
        active = 0
        rejected = 0

        for cid in client_ids:
            # Simulate one client dropping out on round 2+.
            if cid == dropout_client and rnd >= 2:
                continue

            anomaly = round(rng.uniform(0.05, 0.22), 4)
            if cid == flagged_client and rnd == num_rounds:
                anomaly = 0.89
                monitor.record_security_event(
                    round_num=rnd,
                    client_id=cid,
                    event_type="gradient_anomaly",
                    severity="high",
                    action_taken="dropped",
                    anomaly_score=anomaly,
                    details=f"Simulated outlier update dropped in round {rnd}.",
                    timestamp=round_time,
                )
                monitor.set_client_status(
                    cid,
                    "quarantined",
                    is_flagged=True,
                    reason="anomaly threshold exceeded",
                    round_num=rnd,
                    timestamp=round_time,
                )
                rejected += 1
                continue

            monitor.record_heartbeat(
                cid,
                status="online",
                round_num=rnd,
                training_time_sec=rng.uniform(1.1, 2.3),
                anomaly_score=anomaly,
                timestamp=round_time,
            )
            active += 1

        # Trigger timeout check using a timestamp past threshold for silent nodes.
        monitor.check_timeouts(
            round_num=rnd,
            timeout_sec=timeout_sec,
            now=round_time + timedelta(seconds=12),
        )

        accuracy = min(0.95, accuracy + rng.uniform(0.06, 0.11))
        loss = max(0.18, loss - rng.uniform(0.20, 0.34))
        monitor.record_training_round(
            round_num=rnd,
            global_accuracy=accuracy,
            global_loss=loss,
            active_clients=active,
            total_clients=num_clients,
            round_duration_sec=rng.uniform(4.5, 7.8),
            payload_size_mb=round(active * 0.45, 3),
            rejected_clients_count=rejected,
            timestamp=round_time,
        )

    saved_snapshot = monitor.save_snapshot(
        output_path=telemetry_path,
        run_id=f"local-monitoring-seed-{seed}",
        generated_at=start_time + timedelta(seconds=(num_rounds + 1) * 20),
    )
    return {
        "snapshot_path": str(saved_snapshot),
        "log_path": str(log_path),
        "clients": num_clients,
        "rounds": num_rounds,
        "events": len(monitor.build_snapshot(validate=False)["security_events"]),
        "logs": len(logger.get_entries()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate edge-client monitoring and structured logging into logs/telemetry.json."
    )
    parser.add_argument("--clients", type=int, default=6, help="Number of simulated edge clients.")
    parser.add_argument("--rounds", type=int, default=5, help="Number of federated rounds.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=DEFAULT_CONFIG.heartbeat_timeout_sec,
        help="Heartbeat timeout threshold in seconds.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CONFIG.telemetry_file,
        help="Destination telemetry JSON file path.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=DEFAULT_CONFIG.events_log_file,
        help="Destination structured JSONL log file path.",
    )
    args = parser.parse_args()

    summary = run_simulation(
        num_clients=args.clients,
        num_rounds=args.rounds,
        telemetry_path=args.output,
        log_path=args.log_file,
        timeout_sec=args.timeout_sec,
        seed=args.seed,
    )
    print(
        f"Monitoring run complete: {summary['clients']} clients, {summary['rounds']} rounds, "
        f"{summary['events']} security events, {summary['logs']} logs.\n"
        f"Telemetry snapshot: {summary['snapshot_path']}\n"
        f"Structured logs:    {summary['log_path']}"
    )


if __name__ == "__main__":
    main()

"""CLI comparison report: plaintext FedAvg vs. encrypted ciphertext aggregation.

Usage:
    python -m dashboard.compare_fhe_vs_plaintext --clients 4 --rounds 5
    python -m dashboard.compare_fhe_vs_plaintext --clients 4 --rounds 5 --output logs/fhe_comparison.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tests.integration.test_encrypted_vs_plaintext import run_parity_comparison


def format_report_table(report: dict) -> str:
    """Format round-by-round parity metrics as a readable plain-text table."""
    lines = [
        f"Backend: {report['backend']} | Scheme: {report['scheme']} | "
        f"Clients: {report['num_clients']} | Rounds: {report['num_rounds']}",
        "",
        "Round | Plain Acc | Enc Acc | Acc Diff | Plain Loss | Enc Loss | Weight MAE | Max Err  | Size Ratio",
        "------+-----------+---------+----------+------------+----------+------------+----------+-----------",
    ]
    for row in report["rounds"]:
        lines.append(
            f"{row['round']:5d} | "
            f"{row['plain_acc']:9.4f} | "
            f"{row['enc_acc']:7.4f} | "
            f"{row['acc_diff']:8.4f} | "
            f"{row['plain_loss']:10.4f} | "
            f"{row['enc_loss']:8.4f} | "
            f"{row['weight_mae']:10.2e} | "
            f"{row['weight_max_err']:8.2e} | "
            f"{row['size_ratio']:9.2f}x"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare plaintext FedAvg against encrypted ciphertext aggregation."
    )
    parser.add_argument("--clients", type=int, default=4, help="Number of simulated edge clients.")
    parser.add_argument("--rounds", type=int, default=5, help="Number of federated rounds.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the full JSON comparison report.",
    )
    args = parser.parse_args()

    report = run_parity_comparison(
        num_clients=args.clients,
        num_rounds=args.rounds,
        seed=args.seed,
    )
    print(format_report_table(report))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report: {args.output}")


if __name__ == "__main__":
    main()

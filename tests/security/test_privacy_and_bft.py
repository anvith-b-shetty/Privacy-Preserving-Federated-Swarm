"""Security and privacy test scaffold for Weeks 2–3 (FHE, DP, BFT)."""

from __future__ import annotations

import pytest


@pytest.mark.security
@pytest.mark.skip(reason="Pending Week 2: TenSEAL FHE encrypted aggregation.")
def test_fhe_ciphertext_aggregation_matches_plaintext() -> None:
    """TC-PR-02 / TC-PR-03: Encrypted FedAvg matches plaintext within tolerance."""


@pytest.mark.security
@pytest.mark.skip(reason="Pending Week 3: Differential Privacy noise and budget tracking.")
def test_differential_privacy_budget_accounting() -> None:
    """TC-PR-04: Epsilon/delta budget increases monotonically with calibrated noise."""


@pytest.mark.security
@pytest.mark.skip(reason="Pending Week 3: Byzantine-fault-tolerant aggregation.")
def test_poisoned_updates_are_flagged_and_dropped() -> None:
    """TC-SC-01 / TC-SC-03: Malicious updates are detected, dropped, and logged."""

"""Integration test scaffold for non-IID dataset distribution (Day 4)."""

from __future__ import annotations

import pytest


@pytest.mark.integration
@pytest.mark.skip(reason="Pending Week 1 Day 4: dataset partitioner module.")
def test_non_iid_partitions_are_disjoint_and_complete() -> None:
    """Verify sum of client partitions equals dataset size with no duplicate sample IDs."""


@pytest.mark.integration
@pytest.mark.skip(reason="Pending Week 1 Day 4: dataset partitioner module.")
def test_non_iid_label_skew_matches_configuration() -> None:
    """Verify per-client label distributions show expected non-IID skew."""


@pytest.mark.integration
@pytest.mark.skip(reason="Pending Week 1 Day 4: outbound client payload inspection.")
def test_no_raw_data_in_outbound_client_payload() -> None:
    """TC-CL-01: Verify raw features and labels are never transmitted to the server."""

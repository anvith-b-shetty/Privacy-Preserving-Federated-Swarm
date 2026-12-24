"""Top-level KPI cards and capability status indicators."""

from __future__ import annotations

from typing import Any

import streamlit as st


def render_kpi_cards(kpis: dict[str, Any]) -> None:
    """Render overview metric cards matching FR-01 and FR-03."""
    row1 = st.columns(3)
    acc_delta = f"{kpis['accuracy_delta'] * 100:+.2f}%" if kpis["accuracy_delta"] is not None else None
    loss_delta = f"{kpis['loss_delta']:+.4f}" if kpis["loss_delta"] is not None else None
    part_delta = (
        f"{kpis['participation_delta']:+.1f}%" if kpis["participation_delta"] is not None else None
    )

    row1[0].metric(
        "Global Model Accuracy",
        f"{kpis['global_accuracy'] * 100:.2f}%",
        delta=acc_delta,
    )
    row1[1].metric(
        "Global Loss",
        f"{kpis['global_loss']:.4f}",
        delta=loss_delta,
        delta_color="inverse",
    )
    row1[2].metric("Current Round", f"{kpis['current_round']}")

    row2 = st.columns(3)
    row2[0].metric(
        "Active / Total Nodes",
        f"{kpis['active_clients']} / {kpis['total_clients']}",
    )
    row2[1].metric(
        "Participation Rate",
        f"{kpis['participation_rate']:.1f}%",
        delta=part_delta,
    )
    row2[2].metric(
        "Flagged Malicious Actors",
        f"{kpis['flagged_actors']}",
        delta=f"{kpis['security_event_count']} events" if kpis["security_event_count"] else None,
        delta_color="off",
    )


def render_capability_badges(kpis: dict[str, Any]) -> None:
    """Render active feature mode indicators matching FR-02."""
    cols = st.columns(4)
    cols[0].info("Aggregation: **FedAvg**")
    if kpis["fhe_enabled"]:
        cols[1].success("FHE: **Active**")
    else:
        cols[1].warning("FHE: **Off (Week 2)**")
    if kpis["dp_enabled"]:
        cols[2].success("Differential Privacy: **Active**")
    else:
        cols[2].warning("Differential Privacy: **Off (Week 3)**")
    if kpis["bft_enabled"]:
        cols[3].success("BFT Guard: **Monitoring**")
    else:
        cols[3].warning("BFT Guard: **Standby (Week 3)**")

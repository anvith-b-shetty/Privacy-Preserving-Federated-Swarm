"""Chart rendering components for training progress, fleet skew, and security."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from dashboard.data_loader import build_class_distribution_df


def render_training_charts(rounds: list[dict[str, Any]]) -> None:
    """Render global accuracy, loss, and optional baseline comparison charts (FR-04..FR-06)."""
    if not rounds:
        st.info("No training round metrics available yet.")
        return

    df = pd.DataFrame(rounds).sort_values("round").set_index("round")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Global Accuracy vs. Round")
        acc_cols = ["global_accuracy"]
        if "centralized_baseline_accuracy" in df.columns and df["centralized_baseline_accuracy"].notna().any():
            acc_cols.append("centralized_baseline_accuracy")
        st.line_chart(df[acc_cols])

    with col_right:
        st.subheader("Global Loss vs. Round")
        st.line_chart(df[["global_loss"]])

    st.subheader("Node Participation Rate (%)")
    st.bar_chart(df[["participation_rate"]])


def render_non_iid_distribution(clients: list[dict[str, Any]]) -> None:
    """Render aggregate per-client class counts without raw sample exposure (FR-09)."""
    st.subheader("Non-IID Class Distribution (Aggregate Counts)")
    dist_df = build_class_distribution_df(clients)
    if dist_df.empty:
        st.info("No aggregate class distribution metadata reported yet.")
        return
    st.bar_chart(dist_df)


def render_privacy_security_charts(
    rounds: list[dict[str, Any]],
    security_events: list[dict[str, Any]],
) -> None:
    """Render privacy overhead and anomaly activity charts (FR-10..FR-14)."""
    if rounds:
        df = pd.DataFrame(rounds).sort_values("round").set_index("round")
        cols = st.columns(2)
        with cols[0]:
            st.subheader("Communication Payload (MB)")
            if "payload_size_mb" in df.columns and df["payload_size_mb"].notna().any():
                st.line_chart(df[["payload_size_mb"]])
            else:
                st.info("Payload size metrics will appear once reported by the server.")
        with cols[1]:
            st.subheader("Rejected Clients per Round")
            if "rejected_clients_count" in df.columns:
                st.bar_chart(df[["rejected_clients_count"]])
            else:
                st.info("Byzantine rejection metrics activate in Week 3.")

    st.subheader("Anomaly Scores by Event")
    scored = [e for e in security_events if e.get("anomaly_score") is not None]
    if not scored:
        st.info("No scored security events recorded yet.")
        return
    score_df = pd.DataFrame(scored)[["event_id", "anomaly_score"]].set_index("event_id")
    st.bar_chart(score_df)

"""Table rendering components for nodes, security events, logs, and exports."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from dashboard.data_loader import LOG_LEVEL_OPTIONS, filter_logs


def render_clients_table(clients: list[dict[str, Any]], selected_statuses: list[str]) -> None:
    """Render searchable edge-node health and participation table (FR-07)."""
    st.subheader("Edge Node Fleet Status")
    if not clients:
        st.info("No client status telemetry available yet.")
        return

    timed_out = sum(1 for c in clients if c.get("status") == "timeout")
    quarantined = sum(1 for c in clients if c.get("status") == "quarantined")
    if timed_out or quarantined:
        st.warning(
            f"Client health alert: {timed_out} timed out, {quarantined} quarantined.",
            title="Monitoring Alert",
        )

    filtered = [
        c for c in clients if not selected_statuses or c.get("status") in selected_statuses
    ]
    if not filtered:
        st.warning("No edge nodes match the selected status filter.")
        return

    display_cols = [
        "client_id",
        "status",
        "sample_count",
        "rounds_participated",
        "last_round_seen",
        "avg_training_time_sec",
        "anomaly_score",
        "is_flagged",
        "last_heartbeat",
    ]
    df = pd.DataFrame(filtered)
    available_cols = [col for col in display_cols if col in df.columns]
    st.dataframe(
        df[available_cols],
        hide_index=True,
        alt="Edge node health, participation, and anomaly status table",
    )

    st.download_button(
        label="Download Client Status (CSV)",
        data=df[available_cols].to_csv(index=False),
        file_name="client_status.csv",
        mime="text/csv",
    )


def render_security_events_table(events: list[dict[str, Any]]) -> None:
    """Render detected malicious actors and Byzantine events table (FR-13)."""
    st.subheader("Security & Anomaly Events")
    if not events:
        st.success("No security events recorded in the current snapshot.")
        return

    df = pd.DataFrame(events)
    st.dataframe(
        df,
        hide_index=True,
        alt="Detected security and client timeout events",
    )
    st.download_button(
        label="Download Security Events (CSV)",
        data=df.to_csv(index=False),
        file_name="security_events.csv",
        mime="text/csv",
    )


def render_logs_and_export(logs: list[dict[str, Any]], full_snapshot: dict[str, Any]) -> None:
    """Render filterable structured event logs and export buttons (FR-15, FR-16)."""
    st.subheader("Structured System Logs")
    st.caption(
        "Displays metadata-only structured events from client monitoring, server aggregation, "
        "privacy, and security modules."
    )

    modules = sorted({str(entry.get("module", "")) for entry in logs if entry.get("module")})
    filter_cols = st.columns(4)
    selected_levels = filter_cols[0].multiselect("Level", options=list(LOG_LEVEL_OPTIONS), default=[])
    selected_modules = filter_cols[1].multiselect("Module", options=modules, default=[])
    client_filter = filter_cols[2].text_input("Client ID", placeholder="e.g. client-01")
    search_text = filter_cols[3].text_input("Search message", placeholder="keyword...")

    filtered = filter_logs(
        logs,
        levels=selected_levels,
        modules=selected_modules,
        client_id=client_filter,
        search_text=search_text,
    )

    if filtered:
        df = pd.DataFrame(filtered)
        st.dataframe(
            df,
            hide_index=True,
            alt="Filtered structured operational log entries",
        )
        dl_cols = st.columns(2)
        dl_cols[0].download_button(
            label="Export Filtered Logs (CSV)",
            data=df.to_csv(index=False),
            file_name="filtered_logs.csv",
            mime="text/csv",
        )
        dl_cols[1].download_button(
            label="Export Full Snapshot (JSON)",
            data=json.dumps(full_snapshot, indent=2),
            file_name="telemetry_snapshot.json",
            mime="application/json",
        )
    else:
        st.info("No log entries match the current filters.")

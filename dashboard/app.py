"""Streamlit entry point for the Privacy-Preserving Federated Swarm Dashboard.

Run from the repository root:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.charts import (
    render_non_iid_distribution,
    render_privacy_security_charts,
    render_training_charts,
)
from dashboard.components.metrics import render_capability_badges, render_kpi_cards
from dashboard.components.tables import (
    render_clients_table,
    render_logs_and_export,
    render_security_events_table,
)
from dashboard.config import DEFAULT_CONFIG
from dashboard.data_loader import CLIENT_STATUS_OPTIONS, compute_kpis, load_telemetry


def main() -> None:
    st.set_page_config(
        page_title=DEFAULT_CONFIG.app_title,
        page_icon="🛡️",
        layout="wide",
    )

    st.title(DEFAULT_CONFIG.app_title)
    st.caption(
        "Metadata-only observability for federated learning rounds, edge-node participation, "
        "privacy telemetry, and Byzantine security events. Raw client data and secret keys are never exposed."
    )

    with st.sidebar:
        st.header("Controls")
        source_mode = st.selectbox(
            "Telemetry Source",
            options=["auto", "api", "file", "sample"],
            index=0,
            key="source_mode",
            help="auto checks FastAPI first, then local telemetry JSON, then simulated sample data.",
        )
        selected_statuses = st.multiselect(
            "Filter Node Status",
            options=list(CLIENT_STATUS_OPTIONS),
            default=[],
            key="status_filter",
        )
        st.caption(f"API Target: `{DEFAULT_CONFIG.api_base_url}`")
        st.caption(f"Telemetry File: `{DEFAULT_CONFIG.telemetry_file.name}`")
        st.caption(f"Event Log File: `{DEFAULT_CONFIG.events_log_file.name}`")
        st.caption(f"Heartbeat Timeout: `{DEFAULT_CONFIG.heartbeat_timeout_sec:.0f}s`")
        if st.button("Refresh Now", key="refresh_now"):
            st.rerun()

    bundle = load_telemetry(config=DEFAULT_CONFIG, prefer_source=source_mode)
    kpis = compute_kpis(bundle)

    if bundle.source.startswith("Sample Mode"):
        st.info(f"Active Source: **{bundle.source}** — simulated contract-compliant snapshot for scaffold preview.")
    elif bundle.source.startswith("Invalid") or bundle.source == "Empty":
        st.error(f"Active Source: **{bundle.source}**")
    else:
        st.success(f"Active Source: **{bundle.source}**")

    for warning in bundle.warnings:
        st.warning(warning)

    rounds = bundle.training_rounds
    with st.sidebar:
        if rounds:
            round_numbers = sorted(int(r["round"]) for r in rounds)
            min_r, max_r = round_numbers[0], round_numbers[-1]
            if min_r < max_r:
                r_low, r_high = st.slider("Round Range", min_r, max_r, (min_r, max_r))
                rounds = [r for r in rounds if r_low <= int(r["round"]) <= r_high]

    tabs = st.tabs(
        [
            "Overview & KPIs",
            "Training Progress",
            "Edge Nodes & Data Skew",
            "Privacy & Security",
            "Logs & Reports",
        ]
    )

    with tabs[0]:
        render_kpi_cards(kpis)
        st.divider()
        render_capability_badges(kpis)

    with tabs[1]:
        render_training_charts(rounds)

    with tabs[2]:
        render_clients_table(bundle.clients, selected_statuses)
        st.divider()
        render_non_iid_distribution(bundle.clients)

    with tabs[3]:
        render_privacy_security_charts(rounds, bundle.security_events)
        st.divider()
        render_security_events_table(bundle.security_events)

    with tabs[4]:
        render_logs_and_export(bundle.logs, bundle.data)


if __name__ == "__main__":
    main()

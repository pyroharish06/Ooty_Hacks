"""Biodiversity Monitoring & Alerts dashboard derived strictly from real SQLite observations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.observation_history import get_dashboard_metrics
from database.storage import DatabaseStorage


def render_biodiversity(storage: DatabaseStorage) -> None:
    st.header("Biodiversity Monitoring")
    st.caption("Aggregated trends and alerts from stored observations only. Camera-trap detection counts are NOT population estimates.")

    metrics = get_dashboard_metrics(storage)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Observations", metrics["total_observations"])
    c2.metric("Detected Regions", metrics["detected_regions"])
    c3.metric("Identified Labels", metrics["identified_labels"])
    c4.metric("Unknown Observations", metrics["unknown_observations"])
    c5.metric("Open Alerts", metrics["open_alerts"])

    alerts = metrics["active_alerts"]
    if alerts:
        with st.expander(f"Active Alerts ({len(alerts)})", expanded=True):
            for a in alerts:
                cols = st.columns([4, 1])
                with cols[0]:
                    st.warning(f"**[{a['severity']}] {a['category']}** (`{a['created_at_utc']}`) — {a['message']}")
                with cols[1]:
                    if st.button("Acknowledge", key=f"bio_ack_{a['alert_id']}"):
                        storage.acknowledge_alert(a["alert_id"])
                        st.rerun()

    st.divider()

    if metrics["total_observations"] == 0:
        st.info("No observations recorded yet. Analyze photos or audio to populate biodiversity trends.")
        return

    left, right = st.columns(2)
    with left:
        st.subheader("Observations by Modality")
        mod_df = pd.DataFrame(
            [{"Modality": k, "Count": v} for k, v in metrics["modality_distribution"].items()]
        )
        if not mod_df.empty:
            st.bar_chart(mod_df.set_index("Modality"))
    with right:
        st.subheader("Observed Coarse Labels / Statuses")
        lbl_df = pd.DataFrame(
            [{"Label": k, "Count": v} for k, v in metrics["label_distribution"].items()]
        )
        if not lbl_df.empty:
            st.bar_chart(lbl_df.set_index("Label"))

    st.caption(
        "Reminder: Do not infer migration, invasion, or population abundance from isolated "
        "detections or duplicate camera-trap frames."
    )

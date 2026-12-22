"""Biodiversity Monitoring dashboard derived strictly from real SQLite observations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.observation_history import get_dashboard_metrics
from database.storage import DatabaseStorage


def render_biodiversity(storage: DatabaseStorage) -> None:
    st.header("Biodiversity Monitoring")
    st.caption("Aggregated trends from stored observations only. Camera-trap detection counts are NOT population estimates.")

    metrics = get_dashboard_metrics(storage)
    if metrics["total_observations"] == 0:
        st.info("No observations recorded yet. Analyze photos or audio to populate biodiversity trends.")
        return

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Observations by Modality")
        mod_df = pd.DataFrame(
            [{"Modality": k, "Count": v} for k, v in metrics["modality_distribution"].items()]
        )
        if not mod_df.empty:
            st.bar_chart(mod_df.set_index("Modality"))
    with c2:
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

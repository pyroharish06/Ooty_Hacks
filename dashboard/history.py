"""Observation History page with search, filtering, inspection, and deletion."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.observation_history import search_observations
from database.storage import DatabaseStorage


def render_history(storage: DatabaseStorage) -> None:
    st.header("Observation History")
    st.caption("Search and inspect real observations persisted in SQLite (`data/wildwatch.db`).")

    c1, c2, c3 = st.columns([2, 1, 1])
    query = c1.text_input("Search ID, filename, label, or status")
    mod_filter = c2.selectbox("Modality", ["all", "photo", "audio", "combined"])
    only_unknown = c3.checkbox("Only Unknown", value=False)

    rows = search_observations(
        storage,
        query=query,
        input_type=None if mod_filter == "all" else mod_filter,
        only_unknown=only_unknown,
    )
    if not rows:
        st.info("No matching observations found.")
        return

    df = pd.DataFrame(
        [
            {
                "ID": r["observation_id"],
                "Time (UTC)": r["created_at_utc"],
                "Type": r["input_type"],
                "File": r["file_name"],
                "Regions": r["detected_regions_count"],
                "Label": r["primary_label"],
                "Status": r["identification_status"],
                "Verification": r.get("verification_status", "unverified"),
                "Location": r["location_masked"] or "Not provided",
            }
            for r in rows
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    selected_id = st.selectbox("Inspect observation", [r["observation_id"] for r in rows])
    selected = storage.get_observation(selected_id)
    if selected:
        v1, v2 = st.columns([2, 1])
        new_status = v1.selectbox(
            "Expert Verification Status",
            ["unverified", "needs_review", "expert_confirmed", "rejected"],
            index=["unverified", "needs_review", "expert_confirmed", "rejected"].index(
                selected.get("verification_status", "unverified")
            ),
        )
        if v2.button("Save Verification"):
            storage.update_verification_status(selected_id, new_status)
            st.success(f"Updated {selected_id} to `{new_status}`.")
            st.rerun()
        with st.expander(f"Full JSON Record — {selected_id}", expanded=False):
            st.json(selected)
        if st.button(f"Delete {selected_id}"):
            storage.delete_observation(selected_id)
            st.success(f"Deleted {selected_id}.")
            st.rerun()

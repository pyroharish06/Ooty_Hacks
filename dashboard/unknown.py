"""Unknown Species & Pattern Discovery page powered by DBSCAN clustering."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.novelty_detection import cluster_unknown_observations
from database.storage import DatabaseStorage


def render_unknown(storage: DatabaseStorage) -> None:
    st.header("Unknown Species & Pattern Discovery")
    st.caption(
        "Open-set recognition foundation using DBSCAN cosine clustering on lightweight CPU "
        "feature vectors stored from unfamiliar observations."
    )

    c1, c2 = st.columns(2)
    eps = c1.slider("Cosine distance eps", 0.05, 0.80, 0.25, 0.05)
    min_samples = c2.number_input("Minimum observations per cluster", min_value=2, max_value=10, value=2)

    features = storage.list_unknown_features()
    result = cluster_unknown_observations(features, eps=eps, min_samples=int(min_samples))

    k1, k2, k3 = st.columns(3)
    k1.metric("Stored Unknown Vectors", result["total_records"])
    k2.metric("Recurring Clusters", len(result["clusters"]))
    k3.metric("Unclustered Outliers", result["unclustered_count"])

    st.info(result["note"])

    if not result["clusters"]:
        st.write(
            "No recurring clusters yet. Upload at least two similar unfamiliar photos or audio "
            "clips to see DBSCAN group them into candidate patterns for expert review."
        )
        return

    df = pd.DataFrame(
        [
            {
                "Cluster": c["cluster_id"],
                "Modality": c["modality"],
                "Size": c["size"],
                "Biological Members": c["biological_members"],
                "Priority": c["priority"],
                "Label Hints": ", ".join(c["label_hints"]),
                "Observations": ", ".join(c["observation_ids"]),
            }
            for c in result["clusters"]
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.warning("Unfamiliar clusters are candidates for human investigation — NEVER label a cluster as a newly discovered species without scientific validation.")

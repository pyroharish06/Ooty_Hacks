"""Home Dashboard showing live metrics from SQLite (zero fabricated data)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from adaption.client import AdaptionClient
from database.observation_history import get_dashboard_metrics
from database.storage import DatabaseStorage
from image.animal_detection import get_detector


def render_home(storage: DatabaseStorage) -> None:
    st.title("WILD EXPLORER AI")
    st.caption("Global Biodiversity Discovery & Wildlife Intelligence Platform · Ooty Hacks 2026 (Mission 02: Beyond the Canopy)")

    metrics = get_dashboard_metrics(storage)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Observations", metrics["total_observations"])
    c2.metric("Detected Regions", metrics["detected_regions"])
    c3.metric("Identified Labels", metrics["identified_labels"])
    c4.metric("Unknown Observations", metrics["unknown_observations"])
    c5.metric("Open Alerts", metrics["open_alerts"])

    st.divider()

    # System readiness strip
    detector = get_detector()
    det_ready = detector.load()
    adaption_status = AdaptionClient().get_status()

    s1, s2, s3 = st.columns(3)
    with s1:
        if det_ready:
            st.success(f"Image Detector: `{detector.model_name}` (ONNX CPU)")
        else:
            st.warning(f"Image Detector: Unavailable ({detector.status_message})")
    with s2:
        st.info("Audio Engine: CPU DSP (`LIMITED_DSP_ONLY` — optional YAMNet ONNX)")
    with s3:
        if adaption_status["configured"]:
            st.success(f"Adaption AI: Configured (`{adaption_status['model']}`)")
        else:
            st.warning("Adaption AI: No API key (local grounded fallback active)")

    left, right = st.columns([1.4, 1.0])
    with left:
        st.subheader("Recent Activity")
        recent = metrics["recent_observations"]
        if not recent:
            st.info(
                "No observations recorded yet. Go to **Photo Analysis**, **Audio Analysis**, "
                "or **Combined Photo + Audio** to analyze your first real wildlife sample."
            )
        else:
            df = pd.DataFrame(
                [
                    {
                        "ID": r["observation_id"],
                        "Time (UTC)": r["created_at_utc"],
                        "Type": r["input_type"],
                        "File": r["file_name"],
                        "Regions": r["detected_regions_count"],
                        "Status": r["identification_status"],
                    }
                    for r in recent
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

    with right:
        st.subheader("Important Alerts")
        alerts = metrics["active_alerts"]
        if not alerts:
            st.success("No unacknowledged alerts.")
        else:
            for a in alerts:
                st.warning(f"**[{a['severity']}] {a['category']}** — {a['message']}")

    st.caption(
        "All counters above are read directly from the local SQLite database. "
        "No mock or fabricated observations are preloaded. Detected regions do not equal unique individuals or population estimates."
    )

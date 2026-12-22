"""Streamlit page for Mission 02 — 12th-Hour Bonus Mission: THE GHOST POPULATION."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.ghost_population import DEFAULT_DATA_DIR, run_ghost_population_analysis


@st.cache_data(show_spinner=False)
def _cached_analysis(budget: int, min_per_region: int):
    return run_ghost_population_analysis(
        data_dir=DEFAULT_DATA_DIR,
        budget=budget,
        min_per_region=min_per_region,
    )


def render_ghost_population() -> None:
    st.header("The Ghost Population — Sampling-Bias Correction")
    st.caption(
        "Mission 02 / 12th-Hour Bonus Mission · Offline ecological intelligence distinguishing "
        "genuine local species losses from misleading observation/sampling-bias trends."
    )

    if not (DEFAULT_DATA_DIR / "sites.csv").exists():
        st.error(
            f"Ghost Population datasets not found at `{DEFAULT_DATA_DIR}`. "
            "Extract `PS2_THE_GHOST_POPULATION_Datasets_Final.zip` into `data/ghost_population/`."
        )
        return

    c1, c2 = st.columns(2)
    budget = c1.number_input("Field-Verification Budget (resource units)", min_value=6, max_value=100, value=30)
    min_per_region = c2.number_input("Minimum sites per region", min_value=1, max_value=10, value=2)

    with st.spinner("Cleaning datasets, fitting CAL occupancy model (5-fold GroupKFold), and optimizing BLIND sites..."):
        res = _cached_analysis(int(budget), int(min_per_region))

    # Top KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("CAL CV ROC-AUC", f"{res.cv_metrics['roc_auc']:.3f}")
    k2.metric("CAL Brier Score", f"{res.cv_metrics['brier_score']:.3f}")
    k3.metric("BLIND Genuine Declines", int(((res.trends["split"] == "BLIND") & (res.trends["trend_classification"] == "GENUINE_DECLINE")).sum()))
    k4.metric("BLIND Misleading Drops", int(((res.trends["split"] == "BLIND") & (res.trends["trend_classification"] == "MISLEADING_DROP_SAMPLING_BIAS")).sum()))
    k5.metric("Budget Used", f"{res.optimization_summary['total_cost_used']} / {res.optimization_summary['budget']}")

    st.success(
        f"**CAL/BLIND Separation:** Model trained & cross-validated strictly on "
        f"**{res.audit['splits']['cal_sites']} CAL sites** (`reference_occupancy.csv`). "
        f"**{res.audit['splits']['blind_sites']} BLIND sites** scored independently with zero hidden ground truth."
    )

    with st.expander("1. Data Cleaning & Inconsistency Audit Log", expanded=False):
        st.json(res.audit)

    st.subheader("2. Naïve Detection Rate vs. Bias-Corrected Occupancy (W0 → W3)")
    wave_summary = (
        res.predictions[res.predictions["split"] == "BLIND"]
        .groupby("wave", as_index=False)
        .agg(
            naive_raw_detection_rate=("raw_det_rate", "mean"),
            bias_corrected_occupancy=("occupancy_prob", "mean"),
            mean_sensor_effort=("mean_effort", "mean"),
        )
        .set_index("wave")
    )
    st.line_chart(wave_summary)
    st.caption(
        "Mean across all 60 BLIND sites × 10 species. Note how raw detection rate shifts with "
        "sensor effort/uptime while bias-corrected occupancy adjusts for noise, rain, obstruction, firmware, and modality."
    )

    st.subheader("3. Trend Classification (BLIND Sites, W0 → W3)")
    blind_trends = res.trends[res.trends["split"] == "BLIND"].copy()
    trend_counts = blind_trends["trend_classification"].value_counts().reset_index()
    trend_counts.columns = ["Classification", "Site-Species Pairs"]
    st.dataframe(trend_counts, use_container_width=True, hide_index=True)

    with st.expander("Inspect Top Genuine Declines & Misleading Drops (BLIND)", expanded=False):
        focus = blind_trends[
            blind_trends["trend_classification"].isin(["GENUINE_DECLINE", "MISLEADING_DROP_SAMPLING_BIAS"])
        ].sort_values("delta_occ")
        st.dataframe(focus.head(50), use_container_width=True, hide_index=True)

    st.subheader("4. Optimized Field-Verification Plan (BLIND Sites)")
    opt = res.optimization_summary
    if opt["constraints_satisfied"]:
        st.success(
            f"Constraints satisfied! Selected **{opt['sites_selected']} BLIND sites** "
            f"using **{opt['total_cost_used']}/{opt['budget']}** resource units. "
            f"Region counts: `{opt['region_counts']}`."
        )
    else:
        st.warning(f"Constraints partially met: {opt}")

    display_cols = [
        "site_id",
        "region",
        "audit_cost",
        "priority_score",
        "priority_per_cost",
        "mean_entropy",
        "genuine_declines",
        "misleading_drops",
    ]
    st.dataframe(res.selected_sites[display_cols], use_container_width=True, hide_index=True)
    csv_bytes = res.selected_sites[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Selected Sites Plan (CSV)",
        data=csv_bytes,
        file_name="ghost_population_verification_plan.csv",
        mime="text/csv",
    )

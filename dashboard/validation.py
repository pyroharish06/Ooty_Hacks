"""Scientific Validation Dashboard — real measured metrics only (zero fabricated percentages)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
VAL_PATH = ROOT / "docs" / "VALIDATION_REPORT.json"
EXP_PATH = ROOT / "docs" / "ADAPTION_EXPERIMENTS.json"


def render_validation() -> None:
    st.header("Scientific Validation & Experiments")
    st.caption(
        "All metrics below are loaded strictly from real reproducible benchmark outputs "
        "(`docs/VALIDATION_REPORT.json` & `docs/ADAPTION_EXPERIMENTS.json`). No fabricated numbers."
    )

    # 1. Wildlife Vision Benchmark (Stage A/B/C)
    st.subheader("1. Wildlife Vision Cascade — Day / Night / IR / Thermal / Blur / Fog")
    if VAL_PATH.exists():
        val = json.loads(VAL_PATH.read_text(encoding="utf-8"))
        st.caption(f"Pipeline: `{val.get('pipeline', 'n/a')}`")
        s = val["summary"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Evaluations", s["total_evaluated"])
        c2.metric("Detection Recall", f"{s['overall_detection_recall'] * 100:.1f}%")
        c3.metric("Top-1 Accuracy", f"{s['overall_top1_accuracy'] * 100:.1f}%")
        c4.metric("Top-5 Accuracy", f"{s['overall_top5_accuracy'] * 100:.1f}%")

        cond_rows = [{"Condition": k, **v} for k, v in s["by_condition"].items()]
        st.dataframe(pd.DataFrame(cond_rows), use_container_width=True, hide_index=True)

        if val.get("multi_animal_cases"):
            st.subheader("2. Multi-Animal Counting Verification")
            st.dataframe(pd.DataFrame(val["multi_animal_cases"]), use_container_width=True, hide_index=True)

        with st.expander("Full Per-Image Validation Log"):
            st.dataframe(pd.DataFrame(val["results"]), use_container_width=True, hide_index=True)
    else:
        st.info("Validation report not found. Run `PYTHONPATH=. python3 scripts/run_validation_benchmark.py`.")

    st.divider()

    # 2. Controlled Occupancy Experiments & Adaptive Data Audit
    st.subheader("3. Controlled Occupancy Experiments (CAL Sites Only — Zero BLIND Leakage)")
    if EXP_PATH.exists():
        exp = json.loads(EXP_PATH.read_text(encoding="utf-8"))
        st.info(exp["note"])
        st.dataframe(pd.DataFrame(exp["experiments"]), use_container_width=True, hide_index=True)
        st.success(f"Best model by 5-fold GroupKFold ROC-AUC: **`{exp['best_model_by_cv_auc']}`**")

        with st.expander("Adaptive Data Quality Audit (Synthetic Benchmark CSVs)"):
            st.caption(exp["dataset_quality_summary"]["note"])
            tables = [
                {
                    "Dataset": t["dataset_name"],
                    "Rows": t["rows"],
                    "Exact Dups": t["exact_duplicates"],
                    "Key Dups": t["key_duplicates"],
                    "Missing Values": t["missing_values_total"],
                    "Synthetic?": t["is_synthetic"],
                }
                for t in exp["dataset_quality_summary"]["tables"]
            ]
            st.dataframe(pd.DataFrame(tables), use_container_width=True, hide_index=True)
    else:
        st.info("Experiment log not found. Run `PYTHONPATH=. python3 scripts/run_autoscientist_experiments.py`.")

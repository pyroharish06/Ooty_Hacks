"""Controlled offline occupancy model comparison (CAL sites ONLY — zero BLIND leakage).

Compares 3 distinct CPU-friendly architectures using identical 5-fold GroupKFold
grouped by `site_id` on the 60 labeled CAL sites:
  1. LogisticRegression (standardized linear baseline)
  2. RandomForestClassifier (bagged non-linear trees)
  3. HistGradientBoostingClassifier (gradient-boosted trees)

Note: This is a controlled LOCAL scikit-learn experiment suite (zero Adaption
credits consumed). It does NOT claim a hosted Adaption AutoScientist model was trained.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from adaption.adaptive_data import audit_all_project_datasets
from core.ghost_population import (
    DEFAULT_DATA_DIR,
    FEATURE_COLS,
    _build_site_species_wave_features,
    load_and_clean_datasets,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "docs" / "ADAPTION_EXPERIMENTS.json"


def run_experiments() -> Dict[str, Any]:
    tables, audit = load_and_clean_datasets(DEFAULT_DATA_DIR)
    features = _build_site_species_wave_features(tables)
    ref = tables["reference_occupancy"]

    # STRICT CAL-only join (zero BLIND ground truth exists or is accessed)
    cal_df = features.merge(ref, on=["site_id", "species_id", "wave"], how="inner")
    assert set(cal_df["split"].unique()) == {"CAL"}, "LEAKAGE DETECTED: non-CAL row in training data!"

    X = cal_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = cal_df["occupied"].to_numpy(dtype=int)
    groups = cal_df["site_id"].to_numpy()
    gkf = GroupKFold(n_splits=5)

    models = {
        "LogisticRegression_Standardized": lambda: Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))]
        ),
        "RandomForest_200_depth8": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42, n_jobs=2
        ),
        "HistGradientBoosting_lr0.06": lambda: HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=150, max_depth=5, random_state=42
        ),
    }

    experiments: List[Dict[str, Any]] = []
    for name, builder in models.items():
        t0 = time.perf_counter()
        oof = np.zeros(len(cal_df), dtype=np.float32)
        for tr, va in gkf.split(X, y, groups):
            mdl = builder()
            mdl.fit(X[tr], y[tr])
            oof[va] = mdl.predict_proba(X[va])[:, 1]
        elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
        preds_bin = (oof >= 0.5).astype(int)
        exp = {
            "experiment_name": name,
            "backend": "local_scikit_learn (offline)",
            "training_split": "CAL only (60 sites, 2,400 rows, 5-fold GroupKFold by site_id)",
            "blind_leakage_checked": True,
            "roc_auc": round(float(roc_auc_score(y, oof)), 4),
            "brier_score": round(float(brier_score_loss(y, oof)), 4),
            "f1_at_0_5": round(float(f1_score(y, preds_bin)), 4),
            "runtime_ms": elapsed,
            "adaption_credits_consumed": 0,
        }
        experiments.append(exp)
        print(f"[{name}] AUC={exp['roc_auc']} Brier={exp['brier_score']} F1={exp['f1_at_0_5']} ({elapsed} ms)")

    best = max(experiments, key=lambda e: e["roc_auc"])
    report = {
        "note": (
            "Controlled offline experiments on organizer-provided synthetic CAL data using scikit-learn "
            "(5-fold GroupKFold by site_id). Hosted Adaption AutoScientist fine-tuning was not run on this "
            "synthetic tabular occupancy benchmark (0 Adaption credits consumed)."
        ),
        "best_model_by_cv_auc": best["experiment_name"],
        "cal_audit": audit["splits"],
        "dataset_quality_summary": audit_all_project_datasets(ROOT),
        "experiments": experiments,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    run_experiments()

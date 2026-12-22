"""Offline sampling-bias correction & ecological intelligence engine for
Ooty Hacks 2026 — Mission 02 12th-Hour Bonus Mission: THE GHOST POPULATION.

Key guarantees:
1. 100% offline processing using pandas, numpy, and scikit-learn.
2. Strict CAL / BLIND separation: `reference_occupancy.csv` is used ONLY to
   fit and cross-validate on CAL sites. BLIND sites are scored independently.
3. Explicitly fixes and logs dataset inconsistencies (duplicates, casing/whitespace,
   percentage strings, mixed booleans, out-of-range covariates, dead sensors).
4. Solves the 30-unit field-verification budget optimization with >= 2 sites per region.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "ghost_population"
WAVES_ORDER = ["W0", "W1", "W2", "W3"]


def _clean_str_upper(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.upper()


def _clean_str_lower(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def _parse_detection_flag(val: Any) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s in {"1", "1.0", "true", "yes"}:
        return 1.0
    if s in {"0", "0.0", "false", "no"}:
        return 0.0
    return np.nan


def _parse_score(val: Any) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s.endswith("%"):
        try:
            return float(s[:-1].strip()) / 100.0
        except ValueError:
            return np.nan
    try:
        v = float(s)
        return v / 100.0 if v > 1.0 and v <= 100.0 else v
    except ValueError:
        return np.nan


def load_and_clean_datasets(data_dir: Path = DEFAULT_DATA_DIR) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Load, normalize, deduplicate, and audit all 6 Ghost Population CSV files."""
    sites = pd.read_csv(data_dir / "sites.csv")
    species = pd.read_csv(data_dir / "species.csv")
    habitat_raw = pd.read_csv(data_dir / "habitat_by_wave.csv")
    surveys_raw = pd.read_csv(data_dir / "surveys.csv")
    det_raw = pd.read_csv(data_dir / "detector_outputs.csv")
    ref = pd.read_csv(data_dir / "reference_occupancy.csv")

    audit: Dict[str, Any] = {}

    # Sites & Species normalization
    sites["site_id"] = _clean_str_upper(sites["site_id"])
    sites["region"] = _clean_str_upper(sites["region"])
    species["species_id"] = _clean_str_upper(species["species_id"])
    ref["site_id"] = _clean_str_upper(ref["site_id"])
    ref["species_id"] = _clean_str_upper(ref["species_id"])
    ref["wave"] = _clean_str_upper(ref["wave"])

    # Habitat cleaning
    hab = habitat_raw.copy()
    hab["site_id"] = _clean_str_upper(hab["site_id"])
    hab["wave"] = _clean_str_upper(hab["wave"])
    hab_dups = int(hab.duplicated(["site_id", "wave"]).sum())
    hab = hab.drop_duplicates(["site_id", "wave"], keep="first").copy()
    hab_clipped = 0
    for col in ("canopy_fraction", "fragmentation", "disturbance_index", "water_availability"):
        hab[col] = pd.to_numeric(hab[col], errors="coerce")
        oob = int(((hab[col] < 0.0) | (hab[col] > 1.0)).sum())
        hab_clipped += oob
        hab[col] = hab[col].clip(0.0, 1.0)
        hab[col] = hab.groupby("site_id")[col].transform(lambda s: s.fillna(s.median()))
        hab[col] = hab[col].fillna(float(hab[col].median()))

    audit["habitat"] = {
        "raw_rows": int(len(habitat_raw)),
        "duplicates_removed": hab_dups,
        "out_of_range_clipped": hab_clipped,
        "clean_rows": int(len(hab)),
    }

    # Surveys cleaning
    surv = surveys_raw.copy()
    surv["survey_id"] = _clean_str_upper(surv["survey_id"])
    surv["site_id"] = _clean_str_upper(surv["site_id"])
    surv["wave"] = _clean_str_upper(surv["wave"])
    surv["modality"] = _clean_str_lower(surv["modality"])
    surv["firmware"] = _clean_str_upper(surv["firmware"])
    surv["time_of_day"] = _clean_str_lower(surv["time_of_day"])
    surv_dups = int(surv.duplicated(["survey_id"]).sum())
    surv = surv.drop_duplicates(["survey_id"], keep="first").copy()

    for col in ("scheduled_minutes", "active_minutes", "noise_index", "obstruction_index", "rain_index"):
        surv[col] = pd.to_numeric(surv[col], errors="coerce")
    active_gt_sched = int((surv["active_minutes"] > surv["scheduled_minutes"]).sum())
    surv["active_minutes"] = surv["active_minutes"].clip(lower=0.0)
    surv["active_minutes"] = np.minimum(surv["active_minutes"], surv["scheduled_minutes"])
    surv["effort_fraction"] = (surv["active_minutes"] / surv["scheduled_minutes"].replace(0, np.nan)).fillna(0.0).clip(0.0, 1.0)
    zero_effort_count = int((surv["effort_fraction"] <= 0.0).sum())

    for col in ("noise_index", "obstruction_index", "rain_index"):
        surv[col] = surv[col].clip(0.0, 1.0).fillna(float(surv[col].median()))

    audit["surveys"] = {
        "raw_rows": int(len(surveys_raw)),
        "duplicates_removed": surv_dups,
        "active_minutes_capped": active_gt_sched,
        "zero_effort_offline_surveys": zero_effort_count,
        "clean_rows": int(len(surv)),
    }

    # Detector outputs cleaning
    det = det_raw.copy()
    det["survey_id"] = _clean_str_upper(det["survey_id"])
    det["species_id"] = _clean_str_upper(det["species_id"])
    det_dups = int(det.duplicated(["survey_id", "species_id"]).sum())
    det = det.drop_duplicates(["survey_id", "species_id"], keep="first").copy()

    pct_strings = int(det["model_score"].astype(str).str.contains("%", na=False).sum())
    text_bools = int(det["reported_detection"].astype(str).str.strip().str.lower().isin({"true", "false"}).sum())
    det["reported_detection"] = det["reported_detection"].map(_parse_detection_flag)
    det["model_score"] = det["model_score"].map(_parse_score).clip(0.0, 1.0)
    det["event_count"] = pd.to_numeric(det["event_count"], errors="coerce").clip(lower=0.0)

    missing_det_flags = int(det["reported_detection"].isna().sum())
    audit["detector_outputs"] = {
        "raw_rows": int(len(det_raw)),
        "duplicates_removed": det_dups,
        "percent_strings_parsed": pct_strings,
        "text_booleans_normalized": text_bools,
        "missing_detection_flags": missing_det_flags,
        "clean_rows": int(len(det)),
    }

    cal_sites = sorted(ref["site_id"].unique().tolist())
    all_sites = sorted(sites["site_id"].unique().tolist())
    blind_sites = sorted(set(all_sites) - set(cal_sites))
    sites["split"] = np.where(sites["site_id"].isin(cal_sites), "CAL", "BLIND")

    audit["splits"] = {
        "total_sites": len(all_sites),
        "cal_sites": len(cal_sites),
        "blind_sites": len(blind_sites),
        "species_count": int(len(species)),
        "waves": WAVES_ORDER,
    }

    return (
        {
            "sites": sites,
            "species": species,
            "habitat": hab,
            "surveys": surv,
            "detector_outputs": det,
            "reference_occupancy": ref,
        },
        audit,
    )


def _build_site_species_wave_features(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Aggregate clean survey & detector data to (site_id, species_id, wave) with bias covariates."""
    sites = tables["sites"]
    species = tables["species"]
    hab = tables["habitat"]
    surv = tables["surveys"]
    det = tables["detector_outputs"]

    # Join detector outputs with survey covariates and species suitability
    merged = det.merge(surv, on="survey_id", how="inner").merge(species, on="species_id", how="left")
    merged["suitability"] = np.where(
        merged["modality"] == "audio",
        merged["audio_suitability"],
        merged["camera_suitability"],
    )
    merged["is_active"] = (merged["effort_fraction"] > 0.0).astype(float)
    merged["det_valid"] = merged["reported_detection"].notna().astype(float)
    merged["is_f2"] = (merged["firmware"] == "F2").astype(float)
    merged["is_audio"] = (merged["modality"] == "audio").astype(float)
    merged["effective_effort"] = merged["effort_fraction"] * merged["suitability"]

    # Active-only detection indicator (exclude offline/dead sensors with 0 active minutes)
    merged["active_det"] = np.where(merged["is_active"] > 0, merged["reported_detection"], np.nan)
    merged["active_score"] = np.where(merged["is_active"] > 0, merged["model_score"], np.nan)

    agg = (
        merged.groupby(["site_id", "species_id", "wave"], as_index=False)
        .agg(
            total_surveys=("survey_id", "count"),
            active_surveys=("is_active", "sum"),
            valid_det_surveys=("active_det", lambda s: s.notna().sum()),
            raw_det_sum=("reported_detection", lambda s: np.nansum(s)),
            active_det_sum=("active_det", lambda s: np.nansum(s)),
            raw_det_rate=("reported_detection", "mean"),
            active_det_rate=("active_det", "mean"),
            mean_score=("active_score", "mean"),
            max_score=("active_score", "max"),
            mean_effort=("effort_fraction", "mean"),
            effective_effort_sum=("effective_effort", "sum"),
            mean_noise=("noise_index", "mean"),
            mean_obstruction=("obstruction_index", "mean"),
            mean_rain=("rain_index", "mean"),
            f2_share=("is_f2", "mean"),
            audio_share=("is_audio", "mean"),
        )
    )

    # Full cartesian grid so missing (site, species, wave) are represented cleanly
    grid = (
        sites[["site_id", "region", "elevation_m", "initial_canopy", "initial_isolation", "audit_cost", "split"]]
        .assign(_k=1)
        .merge(species.assign(_k=1), on="_k")
        .merge(pd.DataFrame({"wave": WAVES_ORDER, "_k": 1}), on="_k")
        .drop(columns=["_k"])
    )
    df = grid.merge(hab, on=["site_id", "wave"], how="left").merge(
        agg, on=["site_id", "species_id", "wave"], how="left"
    )

    wave_map = {w: i for i, w in enumerate(WAVES_ORDER)}
    df["wave_num"] = df["wave"].map(wave_map).astype(float)
    for col in ("raw_det_rate", "active_det_rate", "mean_score", "max_score", "mean_effort", "effective_effort_sum"):
        df[col] = df[col].fillna(0.0)
    for col in ("total_surveys", "active_surveys", "valid_det_surveys", "raw_det_sum", "active_det_sum"):
        df[col] = df[col].fillna(0.0)
    for col in ("mean_noise", "mean_obstruction", "mean_rain", "f2_share", "audio_share"):
        df[col] = df[col].fillna(float(df[col].median()) if df[col].notna().any() else 0.0)

    # Effort-adjusted detection indicator
    df["ever_detected_active"] = (df["active_det_sum"] > 0).astype(float)
    df["mean_score_x_effort"] = df["mean_score"] * np.log1p(df["effective_effort_sum"])
    df["no_active_data"] = (df["valid_det_surveys"] == 0).astype(float)
    return df


FEATURE_COLS = [
    "ever_detected_active",
    "active_det_rate",
    "mean_score",
    "max_score",
    "mean_score_x_effort",
    "mean_effort",
    "effective_effort_sum",
    "mean_noise",
    "mean_obstruction",
    "mean_rain",
    "f2_share",
    "audio_share",
    "no_active_data",
    "canopy_fraction",
    "fragmentation",
    "disturbance_index",
    "water_availability",
    "elevation_m",
    "initial_isolation",
    "audio_suitability",
    "camera_suitability",
    "wave_num",
]


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(p_clip * np.log2(p_clip) + (1.0 - p_clip) * np.log2(1.0 - p_clip))


def optimize_field_verification_sites(
    site_priority_df: pd.DataFrame,
    budget: int = 30,
    min_per_region: int = 2,
    only_blind: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Select sites maximizing priority score under total cost <= budget and >= min_per_region per region."""
    pool = site_priority_df[site_priority_df["split"] == "BLIND"].copy() if only_blind else site_priority_df.copy()
    pool = pool.sort_values("priority_per_cost", ascending=False).reset_index(drop=True)

    selected_ids: List[str] = []
    remaining_budget = int(budget)
    regions = sorted(pool["region"].unique().tolist())

    # Phase 1: satisfy >= min_per_region in each region with best cost-efficiency feasible picks
    for reg in regions:
        reg_df = pool[pool["region"] == reg].sort_values(
            ["priority_per_cost", "audit_cost"], ascending=[False, True]
        )
        picked = 0
        for _, row in reg_df.iterrows():
            if picked >= min_per_region:
                break
            cost = int(row["audit_cost"])
            if cost <= remaining_budget and row["site_id"] not in selected_ids:
                selected_ids.append(row["site_id"])
                remaining_budget -= cost
                picked += 1

    # Phase 2: greedy fill remaining budget by highest priority_per_cost
    for _, row in pool.iterrows():
        if row["site_id"] in selected_ids:
            continue
        cost = int(row["audit_cost"])
        if cost <= remaining_budget:
            selected_ids.append(row["site_id"])
            remaining_budget -= cost

    selected = pool[pool["site_id"].isin(selected_ids)].copy().sort_values(
        ["region", "priority_score"], ascending=[True, False]
    )
    summary = {
        "budget": int(budget),
        "total_cost_used": int(selected["audit_cost"].sum()),
        "budget_remaining": int(remaining_budget),
        "sites_selected": int(len(selected)),
        "total_priority_captured": round(float(selected["priority_score"].sum()), 3),
        "region_counts": {r: int((selected["region"] == r).sum()) for r in regions},
        "constraints_satisfied": bool(
            int(selected["audit_cost"].sum()) <= budget
            and all(int((selected["region"] == r).sum()) >= min_per_region for r in regions)
        ),
        "pool_split": "BLIND only (no hidden ground truth used)" if only_blind else "ALL sites",
    }
    return selected, summary


@dataclass
class GhostPopulationResult:
    audit: Dict[str, Any]
    cv_metrics: Dict[str, float]
    predictions: pd.DataFrame
    trends: pd.DataFrame
    site_priorities: pd.DataFrame
    selected_sites: pd.DataFrame
    optimization_summary: Dict[str, Any]


def run_ghost_population_analysis(
    data_dir: Path = DEFAULT_DATA_DIR,
    budget: int = 30,
    min_per_region: int = 2,
) -> GhostPopulationResult:
    """Run the complete offline Ghost Population sampling-bias correction pipeline."""
    tables, audit = load_and_clean_datasets(data_dir)
    features = _build_site_species_wave_features(tables)
    ref = tables["reference_occupancy"]

    cal_df = features.merge(ref, on=["site_id", "species_id", "wave"], how="inner")
    X_cal = cal_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_cal = cal_df["occupied"].to_numpy(dtype=int)
    groups = cal_df["site_id"].to_numpy()

    # Honest 5-fold GroupKFold by site_id (prevents site leakage)
    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros(len(cal_df), dtype=np.float32)
    for tr_idx, va_idx in gkf.split(X_cal, y_cal, groups):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=500)),
            ]
        )
        pipe.fit(X_cal[tr_idx], y_cal[tr_idx])
        oof_probs[va_idx] = pipe.predict_proba(X_cal[va_idx])[:, 1]

    cv_metrics = {
        "roc_auc": round(float(roc_auc_score(y_cal, oof_probs)), 4),
        "brier_score": round(float(brier_score_loss(y_cal, oof_probs)), 4),
        "cal_rows": int(len(cal_df)),
        "prevalence": round(float(y_cal.mean()), 4),
    }

    # Fit final model on ALL CAL rows, predict independently on ALL sites (CAL + BLIND)
    final_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500)),
        ]
    )
    final_model.fit(X_cal, y_cal)

    X_all = features[FEATURE_COLS].to_numpy(dtype=np.float32)
    probs = final_model.predict_proba(X_all)[:, 1]

    preds = features[
        [
            "site_id",
            "region",
            "split",
            "species_id",
            "guild",
            "wave",
            "conservation_weight",
            "audit_cost",
            "raw_det_rate",
            "active_det_rate",
            "mean_effort",
            "valid_det_surveys",
        ]
    ].copy()
    preds["occupancy_prob"] = np.round(probs, 4)
    preds["uncertainty_entropy"] = np.round(_binary_entropy(probs), 4)
    preds["weighted_uncertainty"] = preds["uncertainty_entropy"] * preds["conservation_weight"]

    # Compare W0 vs W3 naive detection trend vs bias-corrected occupancy trend
    w0 = preds[preds["wave"] == "W0"][["site_id", "region", "split", "species_id", "guild", "conservation_weight", "raw_det_rate", "occupancy_prob", "mean_effort"]].rename(
        columns={"raw_det_rate": "raw_w0", "occupancy_prob": "occ_w0", "mean_effort": "effort_w0"}
    )
    w3 = preds[preds["wave"] == "W3"][["site_id", "species_id", "raw_det_rate", "occupancy_prob", "mean_effort"]].rename(
        columns={"raw_det_rate": "raw_w3", "occupancy_prob": "occ_w3", "mean_effort": "effort_w3"}
    )
    trends = w0.merge(w3, on=["site_id", "species_id"], how="inner")
    trends["delta_raw"] = np.round(trends["raw_w3"] - trends["raw_w0"], 4)
    trends["delta_occ"] = np.round(trends["occ_w3"] - trends["occ_w0"], 4)
    trends["delta_effort"] = np.round(trends["effort_w3"] - trends["effort_w0"], 4)

    def _classify_trend(r: pd.Series) -> str:
        if r["delta_occ"] <= -0.20:
            return "GENUINE_DECLINE"
        if r["delta_occ"] >= 0.20:
            return "GENUINE_INCREASE"
        if r["delta_raw"] <= -0.08 and r["delta_occ"] > -0.15:
            return "MISLEADING_DROP_SAMPLING_BIAS"
        if r["delta_raw"] >= 0.08 and r["delta_occ"] < 0.15:
            return "MISLEADING_INCREASE_EFFORT_BIAS"
        return "STABLE"

    trends["trend_classification"] = trends.apply(_classify_trend, axis=1)

    # Site-level investigation priority (latest wave W3 + decline pressure)
    w3_unc = (
        preds[preds["wave"] == "W3"]
        .groupby(["site_id", "region", "split", "audit_cost"], as_index=False)
        .agg(
            mean_entropy=("uncertainty_entropy", "mean"),
            sum_weighted_uncertainty=("weighted_uncertainty", "sum"),
            mean_occ_w3=("occupancy_prob", "mean"),
        )
    )
    decline_press = (
        trends.assign(
            decline_risk=np.where(trends["delta_occ"] < 0, -trends["delta_occ"] * trends["conservation_weight"], 0.0)
        )
        .groupby("site_id", as_index=False)
        .agg(
            genuine_declines=("trend_classification", lambda s: int((s == "GENUINE_DECLINE").sum())),
            misleading_drops=("trend_classification", lambda s: int((s == "MISLEADING_DROP_SAMPLING_BIAS").sum())),
            decline_risk=("decline_risk", "sum"),
        )
    )
    site_priorities = w3_unc.merge(decline_press, on="site_id", how="left").fillna(0.0)
    site_priorities["priority_score"] = np.round(
        site_priorities["sum_weighted_uncertainty"] + 1.5 * site_priorities["decline_risk"], 3
    )
    site_priorities["priority_per_cost"] = np.round(
        site_priorities["priority_score"] / site_priorities["audit_cost"].clip(lower=1), 3
    )
    site_priorities = site_priorities.sort_values("priority_score", ascending=False).reset_index(drop=True)

    selected_sites, opt_summary = optimize_field_verification_sites(
        site_priorities,
        budget=budget,
        min_per_region=min_per_region,
        only_blind=True,
    )

    return GhostPopulationResult(
        audit=audit,
        cv_metrics=cv_metrics,
        predictions=preds,
        trends=trends,
        site_priorities=site_priorities,
        selected_sites=selected_sites,
        optimization_summary=opt_summary,
    )

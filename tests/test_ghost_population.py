"""Tests for Mission 02 Bonus Mission: THE GHOST POPULATION offline pipeline."""

from core.ghost_population import DEFAULT_DATA_DIR, run_ghost_population_analysis


def test_ghost_population_end_to_end_constraints():
    assert (DEFAULT_DATA_DIR / "sites.csv").exists()
    res = run_ghost_population_analysis(DEFAULT_DATA_DIR, budget=30, min_per_region=2)

    # 1. Data cleaning verified
    assert res.audit["habitat"]["duplicates_removed"] == 12
    assert res.audit["surveys"]["duplicates_removed"] == 104
    assert res.audit["detector_outputs"]["duplicates_removed"] == 1037
    assert res.audit["detector_outputs"]["percent_strings_parsed"] > 0
    assert res.audit["surveys"]["zero_effort_offline_surveys"] > 0

    # 2. Strict CAL / BLIND split
    assert res.audit["splits"]["cal_sites"] == 60
    assert res.audit["splits"]["blind_sites"] == 60

    # 3. Real cross-validated occupancy performance
    assert 0.50 <= res.cv_metrics["roc_auc"] <= 1.0
    assert 0.0 <= res.cv_metrics["brier_score"] <= 0.35

    # 4. All 4 survey waves present for all 120 sites × 10 species
    assert len(res.predictions) == 120 * 10 * 4
    assert set(res.predictions["wave"].unique()) == {"W0", "W1", "W2", "W3"}

    # 5. Field-verification optimization strictly obeys mission constraints
    opt = res.optimization_summary
    assert opt["constraints_satisfied"] is True
    assert opt["total_cost_used"] <= 30
    for region in ("CENTRAL", "NORTH", "SOUTH"):
        assert opt["region_counts"][region] >= 2
    assert set(res.selected_sites["split"].unique()) == {"BLIND"}

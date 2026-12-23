"""Tests for Adaption AI fallback behavior, ecology lookups, and app startup imports."""

from adaption.client import AdaptionClient
from adaption.report_generator import generate_adaption_report
from core.ecological_intelligence import get_ecological_context


def test_adaption_missing_key_falls_back_gracefully():
    cli = AdaptionClient(api_key="")
    assert cli.is_configured is False
    report = generate_adaption_report(client=cli)
    assert report.status == "UNAVAILABLE_NO_API_KEY"
    assert "Fallback" in report.structured_report_markdown


def test_ecological_context_coarse_taxon():
    ctx = get_ecological_context("elephant", try_live_gbif=False)
    assert ctx.scientific_name == "Elephantidae"
    assert ctx.sensitive_location_warning is True
    assert "IUCN" in ctx.attribution


def test_ecological_context_unknown_does_not_hallucinate():
    ctx = get_ecological_context("definitely_not_a_real_taxon_xyz", try_live_gbif=False)
    assert ctx.data_source == "Unavailable"
    assert ctx.habitat is None
    assert ctx.conservation_status is None


def test_app_module_imports_cleanly():
    import app

    assert app.PAGES == (
        "PHOTO ANALYSIS",
        "SOUND ANALYSIS",
        "PHOTO + AUDIO VERIFICATION",
        "MEDIA AUTHENTICITY CHECK",
        "THE GHOST POPULATION",
        "BIODIVERSITY MONITORING",
        "UNKNOWN OBSERVATIONS",
        "OBSERVATION HISTORY",
        "SPECIES DATABASE",
        "SCIENTIFIC VALIDATION",
        "ABOUT",
    )
    assert app.PAGES[0] == "PHOTO ANALYSIS"
    assert "MEDIA AUTHENTICITY CHECK" in app.PAGES
    assert "THE GHOST POPULATION" in app.PAGES


def test_adaptive_data_auditor_flags_synthetic():
    from adaption.adaptive_data import audit_all_project_datasets

    summary = audit_all_project_datasets()
    assert summary["tables_audited"] == 6
    assert all(t["is_synthetic"] is True for t in summary["tables"])
    assert all(t["usable_as_independent_real_world_test"] is False for t in summary["tables"])


def test_research_intelligence_offline_fallback():
    from adaption.client import AdaptionClient
    from adaption.research_intelligence import RESEARCH_WORKFLOWS, run_research_workflow

    assert len(RESEARCH_WORKFLOWS) == 6
    out = run_research_workflow(
        "EVIDENCE VERIFIER",
        {"photo_analysis": {"file_name": "test.jpg", "detected_regions_count": 1}},
        client=AdaptionClient(api_key=""),
    )
    assert out["status"] == "OFFLINE_NO_API_KEY"
    assert out["workflow"] == "EVIDENCE VERIFIER"
    assert out["credits_consumed"] == 0


def test_tiger_ecology_and_cartoon_skips_adaption():
    from core.contracts import ImageAnalysisResult

    ctx = get_ecological_context("Tiger", try_live_gbif=False, scientific_name="Panthera tigris")
    assert ctx.scientific_name == "Panthera tigris"
    assert ctx.sensitive_location_warning is True

    cartoon_res = ImageAnalysisResult(
        observation_id="IMG-C",
        file_name="cartoon.jpg",
        file_sha256="deadbeef",
        timestamp_utc="2026-12-23T00:00:00Z",
        model_name="authenticity_gate_v2",
        model_status="REJECTED_CARTOON",
        model_license="Built-in",
        detected_regions_count=0,
    )
    rep = generate_adaption_report(photo=cartoon_res, client=AdaptionClient(api_key="dummy-key", base_url="http://127.0.0.1:9"))
    assert rep.status == "SKIPPED_REJECTED_CARTOON"
    assert rep.model_used == "local_grounded_fallback"

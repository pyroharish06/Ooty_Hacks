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
        "AUDIO ANALYSIS",
        "COMBINED ANALYSIS",
        "THE GHOST POPULATION",
        "BIODIVERSITY MONITORING",
        "UNKNOWN OBSERVATIONS",
        "OBSERVATION HISTORY",
        "SPECIES DATABASE",
        "ABOUT",
    )
    assert app.PAGES[0] == "PHOTO ANALYSIS"
    assert "THE GHOST POPULATION" in app.PAGES

"""Structured scientific report generator grounded strictly in actual outputs."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from adaption.client import AdaptionClient
from core.contracts import (
    AdaptionReport,
    AudioAnalysisResult,
    EcologicalContext,
    EvidenceComparison,
    ImageAnalysisResult,
)

SYSTEM_PROMPT = """You are a scientific biodiversity intelligence assistant for WILD EXPLORER AI.
Rules:
1. ONLY use facts, labels, scores, and metadata explicitly provided in the JSON payload.
2. NEVER invent species identities, confidence values, habitats, locations, migration events, or model outputs.
3. Preserve uncertainty honestly: coarse YOLO labels like 'bird' are NOT species identifications.
4. Distinguish sourced ecological facts from model-generated interpretations.
5. Never declare a new species discovery or population estimate from a single observation.
6. Provide clear, concise, actionable verification steps in Markdown.
"""


def _build_local_fallback_report(
    photo: Optional[ImageAnalysisResult],
    audio: Optional[AudioAnalysisResult],
    comparison: Optional[EvidenceComparison],
    ecology: Optional[EcologicalContext],
    status: str,
    error: Optional[str] = None,
) -> AdaptionReport:
    obs_lines: List[str] = []
    if photo:
        obs_lines.append(
            f"Image `{photo.file_name}`: {photo.detected_regions_count} animal region(s) detected "
            f"by `{photo.model_name}` (`{photo.identification_status}`)."
        )
    if audio:
        obs_lines.append(
            f"Audio `{audio.file_name}`: {audio.duration_sec}s @ {audio.sample_rate} Hz, "
            f"status `{audio.identification_status}` (`{audio.model_status}`)."
        )
    obs_summary = " ".join(obs_lines) or "No media supplied."

    candidate_lines: List[str] = []
    if photo and photo.species_candidates:
        for c in photo.species_candidates:
            candidate_lines.append(f"- Photo candidate: {c.common_name} (raw score={c.raw_score}, calibrated={c.is_calibrated_probability})")
    if audio and audio.species_candidates:
        for c in audio.species_candidates:
            candidate_lines.append(f"- Audio candidate: {c.common_name} ({c.evidence})")
    species_exp = "\n".join(candidate_lines) if candidate_lines else "No species-level candidates available."

    evidence_interp = (
        f"Combined status: **{comparison.status}**. {comparison.explanation}"
        if comparison
        else "Single-modality analysis only; no cross-modal comparison performed."
    )
    conflict_text = (
        "\n".join(f"- {s}" for s in comparison.conflicting_signals)
        if comparison and comparison.conflicting_signals
        else "No explicit conflicts recorded (or comparison not run)."
    )

    unc_parts: List[str] = []
    if photo and photo.uncertainty_explanation:
        unc_parts.append(photo.uncertainty_explanation)
    if audio and audio.uncertainty_explanation:
        unc_parts.append(audio.uncertainty_explanation)
    uncertainty_text = " ".join(unc_parts) or "Uncertainty could not be assessed."

    eco_text = (
        f"Source: {ecology.data_source} | Scientific group: {ecology.scientific_name or 'unknown'} | "
        f"Conservation status: {ecology.conservation_status or 'not retrieved'}."
        if ecology
        else "No ecological context attached."
    )

    steps = list(photo.verification_suggestions) if (photo and photo.verification_suggestions) else [
        "Collect additional photographs or cleaner audio recordings.",
        "Record capture date/time, habitat, and region metadata if safe to share.",
        "Request review from a domain expert before citing as a verified record.",
    ]

    priority = "LOW"
    if photo and photo.authenticity and photo.authenticity.requires_manual_review:
        priority = "MEDIUM"
    if (photo and photo.identification_status == "UNKNOWN / UNIDENTIFIED WILDLIFE" and photo.detected_regions_count > 0) or (
        ecology and ecology.sensitive_location_warning
    ):
        priority = "MEDIUM"
    if comparison and comparison.status == "MISMATCH":
        priority = "HIGH"

    md = (
        f"### Structured Scientific Report (Local Grounded Fallback)\n"
        f"**Adaption AI Status:** `{status}`"
        + (f" ({error})" if error else "")
        + f"\n\n"
        f"**Observation Summary:** {obs_summary}\n\n"
        f"**Candidates:**\n{species_exp}\n\n"
        f"**Evidence Interpretation:** {evidence_interp}\n\n"
        f"**Uncertainty:** {uncertainty_text}\n\n"
        f"**Conflicting Signals:**\n{conflict_text}\n\n"
        f"**Ecological Context:** {eco_text}\n\n"
        f"**Investigation Priority:** `{priority}`\n\n"
        f"**Suggested Verification Steps:**\n"
        + "\n".join(f"- {s}" for s in steps)
    )

    return AdaptionReport(
        status=status,
        model_used="local_grounded_fallback",
        observation_summary=obs_summary,
        species_candidate_explanation=species_exp,
        evidence_interpretation=evidence_interp,
        uncertainty_explanation=uncertainty_text,
        conflicting_evidence_analysis=conflict_text,
        ecological_context_summary=eco_text,
        verification_steps=steps,
        investigation_priority=priority,
        structured_report_markdown=md,
        error=error,
    )


def generate_adaption_report(
    photo: Optional[ImageAnalysisResult] = None,
    audio: Optional[AudioAnalysisResult] = None,
    comparison: Optional[EvidenceComparison] = None,
    ecology: Optional[EcologicalContext] = None,
    client: Optional[AdaptionClient] = None,
) -> AdaptionReport:
    """Generate a structured scientific report using Adaption AI when configured."""
    from adaption.research_intelligence import run_research_workflow

    cli = client or AdaptionClient()
    if not cli.is_configured:
        return _build_local_fallback_report(
            photo, audio, comparison, ecology, status="UNAVAILABLE_NO_API_KEY"
        )

    # Never send CARTOON_OR_ILLUSTRATION images into wildlife Adaption workflows
    if photo and photo.model_status == "REJECTED_CARTOON":
        return _build_local_fallback_report(
            photo, audio, comparison, ecology, status="SKIPPED_REJECTED_CARTOON"
        )

    payload: Dict[str, Any] = {
        "photo_analysis": {
            "observation_id": photo.observation_id,
            "file_name": photo.file_name,
            "model": photo.model_name,
            "lighting_condition": photo.lighting_condition,
            "detected_regions_count": photo.detected_regions_count,
            "species_counts": photo.species_counts,
            "identification_status": photo.identification_status,
            "detections": [d.to_dict() for d in photo.detections],
            "candidates": [c.to_dict() for c in photo.species_candidates],
            "authenticity": photo.authenticity.to_dict() if photo.authenticity else None,
            "quality": photo.quality.to_dict() if photo.quality else None,
            "uncertainty": photo.uncertainty_explanation,
        }
        if photo
        else None,
        "audio_analysis": {
            "observation_id": audio.observation_id,
            "file_name": audio.file_name,
            "model": audio.model_name,
            "model_status": audio.model_status,
            "duration_sec": audio.duration_sec,
            "identification_status": audio.identification_status,
            "events": [e.to_dict() for e in audio.sound_events[:10]],
            "candidates": [c.to_dict() for c in audio.species_candidates],
            "environmental_sounds": audio.environmental_sounds,
            "uncertainty": audio.uncertainty_explanation,
        }
        if audio
        else None,
        "combined_comparison": comparison.to_dict() if comparison else None,
        "ecological_context": ecology.to_dict() if ecology else None,
    }

    if photo and audio and comparison:
        workflow = "EVIDENCE VERIFIER"
    elif photo:
        workflow = "WILDLIFE RESEARCHER"
    elif audio:
        workflow = "AUDIO INTERPRETER"
    else:
        workflow = "SCIENTIFIC REPORT GENERATOR"

    img_path = photo.original_image_path if (photo and photo.model_status != "REJECTED_CARTOON") else None
    out = run_research_workflow(workflow, payload, client=cli, image_path=img_path)
    if out.get("status") != "GENERATED_VIA_ADAPTION_RESPONSES_API":
        return _build_local_fallback_report(
            photo, audio, comparison, ecology, status="API_ERROR", error=out.get("error")
        )

    fallback = _build_local_fallback_report(photo, audio, comparison, ecology, status="GENERATED")
    fallback.model_used = cli.model
    fallback.structured_report_markdown = str(out.get("markdown") or fallback.structured_report_markdown)
    return fallback

"""Uncertainty explanations and verification suggestions for open-set wildlife monitoring."""

from __future__ import annotations

from typing import List, Optional

from core.contracts import ImageQualityReport


def build_image_uncertainty_explanation(
    detected_count: int,
    top_label: Optional[str],
    top_score: Optional[float],
    quality: Optional[ImageQualityReport],
    specialist_available: bool = False,
) -> str:
    parts: List[str] = []
    if detected_count == 0:
        domain_note = (
            "camouflaged, very small, macro/invertebrate/amphibian outside camera-trap training categories, or outside the frame."
            if specialist_available
            else "camouflaged, very small, out of COCO training categories (e.g., many reptiles, amphibians, or insects), or outside the frame."
        )
        parts.append(f"No animal region passed the detector confidence threshold. The subject may be {domain_note}")
    else:
        if not specialist_available:
            parts.append(
                f"Detected coarse class '{top_label}' (detector score {top_score:.2f}), "
                "but a YOLO COCO detector cannot assign exact species names (for example, "
                "'bird' cannot automatically become a specific bird species)."
            )
        elif top_score is not None and top_score < 0.65:
            parts.append(
                f"Detector score ({top_score:.2f}) indicates partial occlusion, low contrast, or small subject; "
                "treat identification with caution."
            )

    if quality:
        if quality.is_dark:
            parts.append("Low ambient brightness detected (night or shadowed frame).")
        if quality.is_blurry:
            parts.append("Motion blur or soft focus may reduce diagnostic visual detail.")
        if quality.is_grayscale_or_ir_like:
            parts.append(
                "Image appears grayscale or infrared-like; colour-based cues are unavailable."
            )

    parts.append(
        "A single observation cannot establish a new species discovery or population count."
    )
    return " ".join(parts)


def default_verification_suggestions(
    quality: Optional[ImageQualityReport] = None,
    detected_count: int = 0,
) -> List[str]:
    suggestions = [
        "Upload additional angles (profile, dorsal, or close-up of diagnostic markings/plumage/scales).",
        "Record metadata when available: date/time, habitat type, approximate distance, and region.",
        "Submit uncertain or rare sightings for review by a local biologist or taxonomic expert.",
    ]
    if detected_count == 0:
        suggestions.insert(
            0, "Try cropping closer to the animal or lowering the detection threshold cautiously."
        )
    if quality and quality.is_blurry:
        suggestions.insert(0, "Capture a sharper burst frame with faster shutter speed if possible.")
    if quality and quality.is_dark:
        suggestions.insert(
            0, "Use auxiliary IR/flash-safe lighting or compare with companion acoustic recordings."
        )
    return suggestions

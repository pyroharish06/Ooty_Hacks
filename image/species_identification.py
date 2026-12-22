"""Honest species candidate ranking from coarse detector outputs.

IMPORTANT:
YOLO object detection is NOT species identification. A detection labelled "bird"
must never automatically become a specific bird species. This module keeps coarse
detections clearly marked as UNKNOWN / UNIDENTIFIED WILDLIFE at the species rank
unless a verified specialist species classifier is installed.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple

from config.settings import COCO_CLASS_TAXONOMY_HINT
from core.contracts import AnimalDetection, IdentificationStatus, SpeciesCandidate

# Coarse-to-taxonomic candidate mapping (no fake species probabilities)
COARSE_SCIENTIFIC_GROUP: Dict[str, Tuple[str, str]] = {
    "bird": ("Aves", "class"),
    "cat": ("Felidae", "family"),
    "dog": ("Canidae", "family"),
    "horse": ("Equidae", "family"),
    "sheep": ("Caprinae / Bovidae", "subfamily"),
    "cow": ("Bovinae / Bovidae", "subfamily"),
    "elephant": ("Elephantidae", "family"),
    "bear": ("Ursidae", "family"),
    "zebra": ("Equus", "genus"),
    "giraffe": ("Giraffa", "genus"),
}


def identify_species_candidates(
    detections: List[AnimalDetection],
    model_name: str,
) -> Tuple[List[SpeciesCandidate], str]:
    """Return (candidates, identification_status) honestly reflecting model scope."""
    if not detections:
        return [], IdentificationStatus.NO_ANIMAL_DETECTED.value

    grouped_scores: Dict[str, List[float]] = {}
    for d in detections:
        grouped_scores.setdefault(d.label, []).append(d.score)

    counts = Counter(d.label for d in detections)
    quadruped_coco = {"cow", "horse", "sheep", "dog", "cat", "bear"}
    candidates: List[SpeciesCandidate] = []
    for label, count in counts.most_common():
        best_score = max(grouped_scores[label])
        sci_group, rank = COARSE_SCIENTIFIC_GROUP.get(label, (None, "coarse_group"))
        hint = COCO_CLASS_TAXONOMY_HINT.get(label, label)
        extra_note = (
            " NOTE: COCO does not include wild species such as lion, tiger, leopard, deer, "
            "wolf, or fox—large quadrupeds are frequently mapped to 'cow', 'horse', 'dog', or 'cat'."
            if label in quadruped_coco
            else ""
        )
        common_text = (
            f"Unidentified wildlife (nearest COCO class: '{label}')"
            if label in quadruped_coco and best_score < 0.75
            else f"{label.title()} (unspecified species)"
        )
        candidates.append(
            SpeciesCandidate(
                common_name=common_text,
                scientific_name=sci_group,
                taxonomic_rank=rank,
                raw_score=round(best_score, 4),
                score_type="yolo_detector_confidence",
                source_model=model_name,
                evidence=(
                    f"{count} region(s) detected as coarse COCO class '{label}' ({hint}). "
                    "Fine-grained species classifier (e.g., BioCLIP) is not installed; "
                    f"exact species cannot be assigned.{extra_note}"
                ),
                is_calibrated_probability=False,
            )
        )

    # Always return UNKNOWN at species level when only a coarse COCO detector is available
    return candidates, IdentificationStatus.UNKNOWN.value

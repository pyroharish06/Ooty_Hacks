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
    candidates: List[SpeciesCandidate] = []
    for label, count in counts.most_common():
        best_score = max(grouped_scores[label])
        sci_group, rank = COARSE_SCIENTIFIC_GROUP.get(label, (None, "coarse_group"))
        hint = COCO_CLASS_TAXONOMY_HINT.get(label, label)
        candidates.append(
            SpeciesCandidate(
                common_name=f"{label.title()} (unspecified species)",
                scientific_name=sci_group,
                taxonomic_rank=rank,
                raw_score=round(best_score, 4),
                score_type="yolo_detector_confidence",
                source_model=model_name,
                evidence=(
                    f"{count} region(s) detected as coarse COCO class '{label}' ({hint}). "
                    "Fine-grained species classifier (e.g., BioCLIP) is not installed; "
                    "exact species cannot be assigned."
                ),
                is_calibrated_probability=False,
            )
        )

    # Always return UNKNOWN at species level when only a coarse COCO detector is available
    return candidates, IdentificationStatus.UNKNOWN.value

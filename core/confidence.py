"""Honest confidence interpretation helpers.

Detector scores and similarity metrics are NOT calibrated species probabilities.
This module maps raw scores into cautious qualitative bands with explanations.
"""

from __future__ import annotations

from typing import Dict, Optional


def interpret_detector_score(score: Optional[float]) -> Dict[str, str]:
    if score is None:
        return {
            "band": "Unavailable",
            "explanation": "No detector score available.",
        }
    if score >= 0.70:
        return {
            "band": "High detector score",
            "explanation": (
                f"Object detector reported {score:.2f}. This reflects coarse visual region "
                "confidence only—not a calibrated species identification probability."
            ),
        }
    if score >= 0.40:
        return {
            "band": "Moderate detector score",
            "explanation": (
                f"Object detector reported {score:.2f}. Animal may be partially obstructed, "
                "distant, low-contrast, or unusual. Manual review is recommended."
            ),
        }
    return {
        "band": "Low detector score",
        "explanation": (
            f"Object detector reported {score:.2f}. Treat as a tentative detection only; "
            "false positives or missed regions are possible."
        ),
    }


def interpret_species_status(has_specialist_classifier: bool, raw_score: Optional[float]) -> str:
    if not has_specialist_classifier:
        return (
            "Coarse object-class label only. No verified fine-grained species classifier "
            "is installed, so exact species cannot be claimed."
        )
    if raw_score is None:
        return "Species score unavailable; treat as unverified."
    if raw_score >= 0.75:
        return f"Provisional specialist score {raw_score:.2f} (still requires verification for novel/rare taxa)."
    return f"Uncertain specialist score {raw_score:.2f}; returning UNKNOWN / candidate list."

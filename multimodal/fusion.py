"""Multimodal fusion entry point preserving independent photo and audio results."""

from __future__ import annotations

from typing import Any, Dict, Optional

from core.contracts import AudioAnalysisResult, EvidenceComparison, ImageAnalysisResult
from core.evidence_matching import compare_photo_and_audio_evidence
from multimodal.synchronization import check_temporal_alignment, summarize_shared_metadata


def fuse_modalities(
    photo: Optional[ImageAnalysisResult],
    audio: Optional[AudioAnalysisResult],
    metadata: Optional[Dict[str, Any]] = None,
) -> EvidenceComparison:
    """Compare independent photo and audio results with optional metadata alignment."""
    clean_meta = summarize_shared_metadata(metadata)
    comparison = compare_photo_and_audio_evidence(photo, audio, shared_metadata=clean_meta)

    photo_ts = clean_meta.get("photo_timestamp") or clean_meta.get("capture_timestamp")
    audio_ts = clean_meta.get("audio_timestamp") or clean_meta.get("capture_timestamp")
    aligned, align_msg = check_temporal_alignment(
        str(photo_ts) if photo_ts else None,
        str(audio_ts) if audio_ts else None,
    )
    if aligned is False:
        comparison.conflicting_signals.append(align_msg)
        if comparison.status == "MATCHING":
            comparison.status = "POSSIBLE MATCH"
            comparison.explanation += (
                " However, supplied photo and audio timestamps exceed the alignment window, "
                "so status is tempered to POSSIBLE MATCH."
            )
    elif aligned is True:
        comparison.matching_signals.append(align_msg)
    else:
        comparison.limitations.append(align_msg)

    return comparison

"""Independent photo + audio evidence comparison engine.

Never assumes that the photographed animal produced the uploaded sound.
Uses metadata (timestamps, GPS, distance, habitat) only when actually supplied.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.contracts import (
    AudioAnalysisResult,
    EvidenceComparison,
    EvidenceMatchStatus,
    IdentificationStatus,
    ImageAnalysisResult,
)


def compare_photo_and_audio_evidence(
    photo: Optional[ImageAnalysisResult],
    audio: Optional[AudioAnalysisResult],
    shared_metadata: Optional[Dict[str, Any]] = None,
) -> EvidenceComparison:
    meta = dict(shared_metadata or {})
    expected_fields = ["capture_timestamp", "gps_coordinates", "habitat", "distance_estimate_m"]
    present_meta = {k: v for k, v in meta.items() if v not in (None, "", "Unknown")}
    missing_meta = [k for k in expected_fields if k not in present_meta]

    limitations = [
        "Never assume the photographed animal produced the uploaded audio recording.",
        "A mismatch between photo and audio does NOT prove deception or manipulation.",
        "In CPU-only mode without specialist species classifiers (BioCLIP/BirdNET), "
        "comparisons are mostly coarse-group or signal-level.",
    ]

    if photo is None and audio is None:
        return EvidenceComparison(
            status=EvidenceMatchStatus.INSUFFICIENT_EVIDENCE.value,
            photo_summary="No photograph provided.",
            audio_summary="No audio recording provided.",
            explanation="Both photograph and audio evidence are required for multimodal comparison.",
            missing_metadata=missing_meta,
            metadata_used=present_meta,
            limitations=limitations,
        )

    if photo is None or audio is None:
        return EvidenceComparison(
            status=EvidenceMatchStatus.INSUFFICIENT_EVIDENCE.value,
            photo_summary=photo.identification_status if photo else "No photograph provided.",
            audio_summary=audio.identification_status if audio else "No audio recording provided.",
            explanation="Only one modality was supplied. Upload both a photograph and an audio clip to compare evidence.",
            missing_metadata=missing_meta,
            metadata_used=present_meta,
            limitations=limitations,
        )

    photo_labels = sorted({d.label.lower() for d in photo.detections})
    photo_summary = (
        f"{photo.detected_regions_count} animal region(s) detected "
        f"({', '.join(photo_labels) if photo_labels else 'none'}); "
        f"status={photo.identification_status}."
    )
    audio_summary = (
        f"Duration={audio.duration_sec}s; status={audio.identification_status}; "
        f"events={len(audio.sound_events)}; model_status={audio.model_status}."
    )

    matching_signals: List[str] = []
    conflicting_signals: List[str] = []

    # Case 1: Photo has no animal detected
    if photo.detected_regions_count == 0:
        if audio.identification_status == IdentificationStatus.UNKNOWN.value:
            return EvidenceComparison(
                status=EvidenceMatchStatus.POSSIBLE_NEARBY_ANIMAL.value,
                photo_summary=photo_summary,
                audio_summary=audio_summary,
                explanation=(
                    "No animal was detected in the photograph, while the audio contains a "
                    "potential biological sound. An animal may be vocalizing nearby, "
                    "occluded, or outside the camera's field of view."
                ),
                matching_signals=[],
                conflicting_signals=["Visual detector found 0 regions; audio contains possible biological signal."],
                metadata_used=present_meta,
                missing_metadata=missing_meta,
                limitations=limitations,
            )
        return EvidenceComparison(
            status=EvidenceMatchStatus.INSUFFICIENT_EVIDENCE.value,
            photo_summary=photo_summary,
            audio_summary=audio_summary,
            explanation=(
                "No animal was detected in the image and audio appears to be environmental "
                "noise or insufficient evidence."
            ),
            metadata_used=present_meta,
            missing_metadata=missing_meta,
            limitations=limitations,
        )

    # Case 2: Audio is clearly environmental noise only
    if audio.identification_status == IdentificationStatus.ENVIRONMENTAL_NOISE.value:
        return EvidenceComparison(
            status=EvidenceMatchStatus.POSSIBLE_NEARBY_ANIMAL.value,
            photo_summary=photo_summary,
            audio_summary=audio_summary,
            explanation=(
                "The photograph contains detected animal region(s), while the audio appears "
                "dominated by environmental/background noise. The subject may simply have "
                "been silent during the recording window."
            ),
            matching_signals=[],
            conflicting_signals=["Animal visible in photo, but no clear biological vocalization detected in audio."],
            metadata_used=present_meta,
            missing_metadata=missing_meta,
            limitations=limitations,
        )

    # Case 3: Both modalities have explicit species candidates (e.g., future specialist classifiers)
    photo_sci = {
        c.scientific_name.lower()
        for c in photo.species_candidates
        if c.scientific_name and c.taxonomic_rank == "species"
    }
    audio_sci = {
        c.scientific_name.lower()
        for c in audio.species_candidates
        if c.scientific_name and c.taxonomic_rank == "species"
    }
    if photo_sci and audio_sci:
        overlap = photo_sci & audio_sci
        if overlap:
            matching_signals.append(f"Shared species candidate(s): {', '.join(sorted(overlap))}")
            return EvidenceComparison(
                status=EvidenceMatchStatus.MATCHING.value,
                photo_summary=photo_summary,
                audio_summary=audio_summary,
                explanation="Independent photo and audio species candidates agree.",
                matching_signals=matching_signals,
                conflicting_signals=[],
                metadata_used=present_meta,
                missing_metadata=missing_meta,
                limitations=limitations,
            )
        conflicting_signals.append(
            f"Photo suggests {sorted(photo_sci)} while audio suggests {sorted(audio_sci)}."
        )
        return EvidenceComparison(
            status=EvidenceMatchStatus.MISMATCH.value,
            photo_summary=photo_summary,
            audio_summary=audio_summary,
            explanation=(
                "Photo and audio suggest different species. This may indicate a nearby "
                "off-camera animal, a recording offset, or classification uncertainty—it "
                "does NOT prove manipulation."
            ),
            matching_signals=[],
            conflicting_signals=conflicting_signals,
            metadata_used=present_meta,
            missing_metadata=missing_meta,
            limitations=limitations,
        )

    # Case 4: Coarse compatibility check (e.g., photo bird + high-freq tonal audio)
    if "bird" in photo_labels and any(
        "bird" in e.label.lower() for e in audio.sound_events if e.category == "unknown_biological"
    ):
        matching_signals.append(
            "Photo shows coarse class 'bird' and audio shows tonal energy in a bird/insect frequency band."
        )
        return EvidenceComparison(
            status=EvidenceMatchStatus.POSSIBLE_MATCH.value,
            photo_summary=photo_summary,
            audio_summary=audio_summary,
            explanation=(
                "Evidence is coarsely compatible, but neither modality provides a verified "
                "species-level ID in this CPU-only build. Another bird or insect nearby could "
                "produce the same acoustic band energy."
            ),
            matching_signals=matching_signals,
            conflicting_signals=[],
            metadata_used=present_meta,
            missing_metadata=missing_meta,
            limitations=limitations,
        )

    # Case 5: Honest default when species-level IDs are unavailable
    return EvidenceComparison(
        status=EvidenceMatchStatus.UNKNOWN.value,
        photo_summary=photo_summary,
        audio_summary=audio_summary,
        explanation=(
            "Both photo and audio contain potential biological evidence, but exact species "
            "cannot be confirmed from either modality alone with the currently installed models."
        ),
        matching_signals=matching_signals,
        conflicting_signals=conflicting_signals,
        metadata_used=present_meta,
        missing_metadata=missing_meta,
        limitations=limitations,
    )

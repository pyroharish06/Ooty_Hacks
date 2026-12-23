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

    # Case 4: Semantic group check (handles e.g. Elephant photo + Bird audio -> POSSIBLE NEARBY ANIMAL,
    # Tiger photo + uncertain mammal audio -> POSSIBLE MATCH, and matching photo/audio -> MATCH)
    def _photo_group(labels: List[str]) -> str:
        joined = " ".join(labels)
        if any(k in joined for k in ("elephant", "loxodonta", "elephas")):
            return "elephant"
        if any(k in joined for k in ("lion", "tiger", "leopard", "jaguar", "cheetah", "panthera", "cat", "puma", "ocelot")):
            return "big_cat"
        if any(k in joined for k in ("bird", "eagle", "owl", "peacock", "peafowl", "parrot", "crow", "heron", "monal", "aves")):
            return "bird"
        if any(k in joined for k in ("deer", "cervidae", "chital", "sambar", "elk", "mule deer")):
            return "deer"
        if any(k in joined for k in ("wolf", "dog", "fox", "jackal", "canis", "dhole")):
            return "canid"
        if any(k in joined for k in ("zebra", "horse", "equus")):
            return "equid"
        if any(k in joined for k in ("bear", "ursus", "ursidae")):
            return "bear"
        if any(k in joined for k in ("frog", "toad", "anura")):
            return "amphibian"
        if any(k in joined for k in ("monitor", "lizard", "reptile", "snake", "varanus")):
            return "reptile"
        if any(k in joined for k in ("butterfly", "insect", "beetle", "bee", "cricket", "cicada")):
            return "insect"
        return "other"

    def _audio_groups(events, cands) -> set:
        grps = set()
        for e in events:
            if e.category == "environmental_noise":
                continue
            low = e.label.lower()
            if "elephant" in low:
                grps.add("elephant")
            elif any(k in low for k in ("roaring", "roar", "tiger", "lion", "big_cat", "felid")):
                grps.add("big_cat")
            elif any(k in low for k in ("bird", "owl", "eagle", "crow", "parrot", "peacock", "chirp", "tweet")):
                grps.add("bird")
            elif any(k in low for k in ("wolf", "howl", "dog", "bark")):
                grps.add("canid")
            elif any(k in low for k in ("frog", "toad", "croak")):
                grps.add("amphibian")
            elif any(k in low for k in ("cricket", "cicada", "bee", "insect", "buzz")):
                grps.add("insect")
            elif any(k in low for k in ("mammal", "wildlife_other", "carnivore", "growl", "general_animal")):
                grps.add("uncertain_mammal")
        for c in cands:
            low = c.common_name.lower()
            if any(k in low for k in ("mammal", "carnivore", "wildlife_other", "growl")):
                grps.add("uncertain_mammal")
        return grps

    mammal_groups = {"elephant", "big_cat", "deer", "canid", "equid", "bear"}
    p_grp = _photo_group(photo_labels + [c.common_name.lower() for c in photo.species_candidates[:2]])
    a_grps = _audio_groups(audio.sound_events, audio.species_candidates)

    if p_grp != "other" and a_grps:
        if p_grp in a_grps:
            return EvidenceComparison(
                status=EvidenceMatchStatus.MATCHING.value if len(a_grps) == 1 else EvidenceMatchStatus.POSSIBLE_MATCH.value,
                photo_summary=photo_summary,
                audio_summary=audio_summary,
                explanation=(
                    f"Independent photo evidence ('{p_grp}') and audio sound-event evidence "
                    f"({sorted(a_grps)}) are compatible with the same animal group."
                ),
                matching_signals=[f"Both modalities indicate '{p_grp}'."],
                conflicting_signals=[],
                metadata_used=present_meta,
                missing_metadata=missing_meta,
                limitations=limitations,
            )
        if p_grp in mammal_groups and "uncertain_mammal" in a_grps:
            return EvidenceComparison(
                status=EvidenceMatchStatus.POSSIBLE_MATCH.value,
                photo_summary=photo_summary,
                audio_summary=audio_summary,
                explanation=(
                    f"Photograph indicates '{p_grp}' (a mammal) while audio contains an uncertain "
                    f"mammal sound candidate ({sorted(a_grps)}). Broad compatibility cannot confirm "
                    "that the photographed individual produced the sound — manual review needed."
                ),
                matching_signals=[f"Mammal photo group '{p_grp}' is broadly compatible with uncertain mammal audio."],
                conflicting_signals=["Audio lacks species-level mammal confirmation."],
                metadata_used=present_meta,
                missing_metadata=missing_meta,
                limitations=limitations,
            )
        return EvidenceComparison(
            status=EvidenceMatchStatus.POSSIBLE_NEARBY_ANIMAL.value,
            photo_summary=photo_summary,
            audio_summary=audio_summary,
            explanation=(
                f"Photograph indicates '{p_grp}' while audio indicates {sorted(a_grps)}. "
                "Different animals commonly share the same habitat—this suggests a nearby "
                "animal vocalizing off-camera, NOT fake or manipulated media."
            ),
            matching_signals=[],
            conflicting_signals=[f"Photo group '{p_grp}' differs from audio group(s) {sorted(a_grps)}."],
            metadata_used=present_meta,
            missing_metadata=missing_meta,
            limitations=limitations,
        )

    # Case 4b: Uncertain/unidentified photo animal region + known bio audio group -> POSSIBLE NEARBY ANIMAL
    if photo.detected_regions_count >= 1 and a_grps:
        return EvidenceComparison(
            status=EvidenceMatchStatus.POSSIBLE_NEARBY_ANIMAL.value,
            photo_summary=photo_summary,
            audio_summary=audio_summary,
            explanation=(
                f"Photograph contains {photo.detected_regions_count} unidentified/broad animal region(s), "
                f"while audio detects {sorted(a_grps)}. Sound may come from the photographed subject or a nearby animal."
            ),
            matching_signals=[],
            conflicting_signals=["Photo taxon unresolved; audio detects biological sound group."],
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

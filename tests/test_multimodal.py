"""Tests for independent multimodal photo+audio evidence comparison."""

from core.contracts import (
    AnimalDetection,
    AudioAnalysisResult,
    BoundingBox,
    EvidenceMatchStatus,
    IdentificationStatus,
    ImageAnalysisResult,
    SoundEvent,
    SpeciesCandidate,
)
from core.evidence_matching import compare_photo_and_audio_evidence


def _photo(detections=None, candidates=None):
    dets = detections or []
    return ImageAnalysisResult(
        observation_id="IMG-1",
        file_name="p.jpg",
        file_sha256="aaa",
        timestamp_utc="2026-12-22T00:00:00+00:00",
        model_name="yolov8n.onnx",
        model_status="READY",
        model_license="AGPL-3.0",
        detected_regions_count=len(dets),
        detections=dets,
        species_candidates=candidates or [],
        identification_status=(
            IdentificationStatus.UNKNOWN.value if dets else IdentificationStatus.NO_ANIMAL_DETECTED.value
        ),
    )


def _audio(status, events=None, candidates=None):
    return AudioAnalysisResult(
        observation_id="AUD-1",
        file_name="a.wav",
        file_sha256="bbb",
        timestamp_utc="2026-12-22T00:00:00+00:00",
        duration_sec=2.0,
        sample_rate=16000,
        channels=1,
        model_name="acoustic_dsp_v1",
        model_status="LIMITED_DSP_ONLY",
        identification_status=status,
        sound_events=events or [],
        species_candidates=candidates or [],
    )


def test_missing_modality_returns_insufficient_evidence():
    res = compare_photo_and_audio_evidence(_photo(), None)
    assert res.status == EvidenceMatchStatus.INSUFFICIENT_EVIDENCE.value
    assert "capture_timestamp" in res.missing_metadata


def test_no_photo_animal_with_bio_audio_returns_possible_nearby():
    aud = _audio(IdentificationStatus.UNKNOWN.value)
    res = compare_photo_and_audio_evidence(_photo([]), aud)
    assert res.status == EvidenceMatchStatus.POSSIBLE_NEARBY_ANIMAL.value


def test_species_matching_and_mismatch():
    p_det = [AnimalDetection(1, 14, "bird", 0.9, BoundingBox(0, 0, 50, 50))]
    p_cand_a = [SpeciesCandidate("Species A", "Pavo cristatus", "species", 0.9)]
    a_cand_a = [SpeciesCandidate("Species A", "Pavo cristatus", "species", 0.85)]
    a_cand_b = [SpeciesCandidate("Species B", "Corvus splendens", "species", 0.85)]

    match = compare_photo_and_audio_evidence(
        _photo(p_det, p_cand_a),
        _audio(IdentificationStatus.PROVISIONAL.value, candidates=a_cand_a),
    )
    assert match.status == EvidenceMatchStatus.MATCHING.value

    mismatch = compare_photo_and_audio_evidence(
        _photo(p_det, p_cand_a),
        _audio(IdentificationStatus.PROVISIONAL.value, candidates=a_cand_b),
    )
    assert mismatch.status == EvidenceMatchStatus.MISMATCH.value


def test_coarse_bird_possible_match():
    p_det = [AnimalDetection(1, 14, "bird", 0.8, BoundingBox(10, 10, 80, 80))]
    aud = _audio(
        IdentificationStatus.UNKNOWN.value,
        events=[SoundEvent("High-frequency tonal signal (possible bird or insect vocalization)", "unknown_biological", 0.0, 1.0, None, "dsp")],
    )
    res = compare_photo_and_audio_evidence(_photo(p_det), aud)
    assert res.status == EvidenceMatchStatus.MATCHING.value


def test_elephant_photo_with_bird_audio_returns_possible_nearby():
    p_det = [AnimalDetection(1, 0, "African Elephant", 0.96, BoundingBox(10, 10, 200, 200))]
    aud = _audio(
        IdentificationStatus.UNKNOWN.value,
        events=[SoundEvent("Bird vocalization, bird call, bird song [bird:general_bird]", "biological", 0.0, 1.5, 0.72, "yamnet.onnx")],
    )
    res = compare_photo_and_audio_evidence(_photo(p_det), aud)
    assert res.status == EvidenceMatchStatus.POSSIBLE_NEARBY_ANIMAL.value
    assert "not fake" in res.explanation.lower()


def test_elephant_photo_with_elephant_audio_matches():
    p_det = [AnimalDetection(1, 0, "African Elephant", 0.96, BoundingBox(10, 10, 200, 200))]
    aud = _audio(
        IdentificationStatus.UNKNOWN.value,
        events=[SoundEvent("Elephant [mammal:elephant]", "biological", 0.0, 1.5, 0.80, "yamnet.onnx")],
    )
    res = compare_photo_and_audio_evidence(_photo(p_det), aud)
    assert res.status == EvidenceMatchStatus.MATCHING.value


def test_tiger_photo_with_uncertain_mammal_audio_returns_possible_match():
    p_det = [AnimalDetection(1, 0, "Tiger", 0.95, BoundingBox(10, 10, 200, 200))]
    aud = _audio(
        IdentificationStatus.UNKNOWN.value,
        events=[SoundEvent("Wild animals [mammal:wildlife_other]", "biological", 0.0, 1.5, 0.55, "yamnet.onnx")],
    )
    res = compare_photo_and_audio_evidence(_photo(p_det), aud)
    assert res.status == EvidenceMatchStatus.POSSIBLE_MATCH.value


def test_timestamp_mismatch_downgrades_match_to_possible_match():
    from multimodal.fusion import fuse_modalities

    p_det = [AnimalDetection(1, 0, "African Elephant", 0.96, BoundingBox(10, 10, 200, 200))]
    aud = _audio(
        IdentificationStatus.UNKNOWN.value,
        events=[SoundEvent("Elephant [mammal:elephant]", "biological", 0.0, 1.5, 0.80, "yamnet.onnx")],
    )
    res = fuse_modalities(
        _photo(p_det),
        aud,
        metadata={"photo_timestamp": "2026-12-23T06:00:00Z", "audio_timestamp": "2026-12-23T09:00:00Z"},
    )
    assert res.status == EvidenceMatchStatus.POSSIBLE_MATCH.value
    assert any("exceeds tolerance" in s.lower() for s in res.conflicting_signals)

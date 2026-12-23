"""Audio event detection module.

Supports optional YAMNet ONNX (`models/yamnet.onnx` + `models/yamnet_class_map.csv`).
When the neural audio model is absent, runs transparent CPU acoustic DSP screening
(tonal biological-band activity vs. broadband/low-frequency environmental noise)
and explicitly reports `LIMITED_DSP_ONLY`. Never fabricates species predictions.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from audio.audio_processing import extract_acoustic_features, load_audio_mono
from config.settings import settings
from core.contracts import (
    AudioAnalysisResult,
    IdentificationStatus,
    SoundEvent,
    SpeciesCandidate,
    utc_now_iso,
)
from core.preprocessing import (
    compute_sha256,
    generate_observation_id,
    save_upload_bytes,
    validate_upload,
)


def _load_yamnet_labels(csv_path: Path) -> List[str]:
    if not csv_path.exists():
        return []
    labels: List[str] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels.append(row.get("display_name", ""))
    return labels


def _detect_active_segments(y: np.ndarray, sr: int, frame_sec: float = 0.5) -> List[Tuple[float, float, float]]:
    """Find active acoustic segments using RMS energy relative to median noise floor."""
    win = max(1, int(sr * frame_sec))
    if len(y) < win:
        rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
        return [(0.0, round(len(y) / max(sr, 1), 2), rms)] if rms > 0.005 else []

    n_frames = len(y) // win
    rms_vals = np.array(
        [np.sqrt(np.mean(y[i * win : (i + 1) * win] ** 2) + 1e-12) for i in range(n_frames)],
        dtype=np.float32,
    )
    floor = float(np.median(rms_vals))
    threshold = max(0.01, floor * 1.8)
    segments: List[Tuple[float, float, float]] = []
    for i, val in enumerate(rms_vals):
        if val >= threshold:
            start = round(i * frame_sec, 2)
            end = round(min((i + 1) * frame_sec, len(y) / sr), 2)
            segments.append((start, end, float(val)))
    return segments[:20]


def _classify_audio_dsp(
    y: np.ndarray, sr: int, features: Dict[str, float]
) -> Tuple[List[SoundEvent], List[str], str, str]:
    """Conservative physics-based screening (NOT species identification)."""
    events: List[SoundEvent] = []
    env_sounds: List[str] = []

    if not features:
        return events, env_sounds, IdentificationStatus.UNKNOWN.value, "Audio signal is empty."

    rms = features.get("rms_energy", 0.0)
    flatness = features.get("spectral_flatness", 1.0)
    dom_freq = features.get("dominant_freq_hz", 0.0)
    r_low = features.get("band_0_200hz_ratio", 0.0)
    r_mid = features.get("band_200_1000hz_ratio", 0.0)
    r_bio = features.get("band_1k_4k_ratio", 0.0)
    r_high = features.get("band_4k_8k_ratio", 0.0)
    r_vhigh = features.get("band_8k_plus_ratio", 0.0)
    duration = round(len(y) / max(sr, 1), 2)

    if rms < 0.002:
        env_sounds.append("Near-silence / very low signal")
        return (
            [
                SoundEvent(
                    label="Low-amplitude background / silence",
                    category="environmental_noise",
                    start_sec=0.0,
                    end_sec=duration,
                    raw_score=None,
                    source_model="acoustic_dsp_v1",
                    notes="RMS energy is below activity threshold.",
                )
            ],
            env_sounds,
            IdentificationStatus.ENVIRONMENTAL_NOISE.value,
            "Signal is too quiet to evaluate biological sounds reliably.",
        )

    # Low-frequency rumble (wind, traffic, machinery)
    if r_low > 0.55:
        env_sounds.append("Low-frequency rumble (possible wind, traffic, or machinery)")
        events.append(
            SoundEvent(
                label="Low-frequency broadband noise (wind / vehicle / rumble)",
                category="environmental_noise",
                start_sec=0.0,
                end_sec=duration,
                raw_score=round(r_low, 3),
                source_model="acoustic_dsp_v1",
                notes="Energy ratio in 0–200 Hz band.",
            )
        )

    # Broadband hiss (rain, wind gusts, flowing water, sensor noise)
    if flatness > 0.55 and r_low <= 0.55:
        env_sounds.append("Broadband ambient noise (possible rain, wind, water, or static)")
        events.append(
            SoundEvent(
                label="Broadband environmental / ambient noise",
                category="environmental_noise",
                start_sec=0.0,
                end_sec=duration,
                raw_score=round(flatness, 3),
                source_model="acoustic_dsp_v1",
                notes=f"High spectral flatness ({flatness:.2f}) indicates non-tonal broadband energy.",
            )
        )

    # Tonal biological-band energy (bird/frog/mammal/insect candidates — NOT species IDs)
    active_segs = _detect_active_segments(y, sr)
    bio_ratio = r_bio + r_high
    if flatness < 0.45 and (bio_ratio > 0.30 or r_mid > 0.35 or r_vhigh > 0.25):
        if r_high > 0.30 or r_vhigh > 0.25:
            label = "High-frequency tonal signal (possible bird or insect vocalization)"
        elif r_bio > 0.30:
            label = "Mid-high tonal signal (possible bird, amphibian, or mammal call)"
        else:
            label = "Low-mid tonal signal (possible mammal or amphibian vocalization)"

        if active_segs:
            for start, end, seg_rms in active_segs[:6]:
                events.append(
                    SoundEvent(
                        label=label,
                        category="unknown_biological",
                        start_sec=start,
                        end_sec=end,
                        raw_score=None,
                        source_model="acoustic_dsp_v1",
                        notes=f"Active segment RMS={seg_rms:.4f}; dominant freq={dom_freq:.0f} Hz.",
                    )
                )
        else:
            events.append(
                SoundEvent(
                    label=label,
                    category="unknown_biological",
                    start_sec=0.0,
                    end_sec=duration,
                    raw_score=None,
                    source_model="acoustic_dsp_v1",
                    notes=f"Tonal ratio (1–8 kHz={bio_ratio:.2f}), flatness={flatness:.2f}.",
                )
            )

        return (
            events,
            env_sounds,
            IdentificationStatus.UNKNOWN.value,
            (
                "Tonal acoustic energy was detected in a frequency band consistent with biological "
                "vocalizations, but no neural bioacoustic classifier (YAMNet ONNX / BirdNET) is "
                "installed. Cannot assign a species label."
            ),
        )

    if env_sounds:
        return (
            events,
            env_sounds,
            IdentificationStatus.ENVIRONMENTAL_NOISE.value,
            "Dominant energy matches broadband or low-frequency environmental noise patterns rather than clear tonal calls.",
        )

    events.append(
        SoundEvent(
            label="Unclassified sound event",
            category="unknown_biological",
            start_sec=0.0,
            end_sec=duration,
            raw_score=None,
            source_model="acoustic_dsp_v1",
            notes=f"Dominant freq={dom_freq:.0f} Hz, spectral flatness={flatness:.2f}.",
        )
    )
    return (
        events,
        env_sounds,
        IdentificationStatus.UNKNOWN.value,
        "Acoustic characteristics are ambiguous; specialist neural model is not installed.",
    )


def analyze_audio(
    file_name: str,
    audio_bytes: bytes,
    metadata: Optional[Dict[str, Any]] = None,
) -> AudioAnalysisResult:
    """Analyze an uploaded audio clip using YAMNet ONNX (if present) or honest CPU DSP."""
    obs_id = generate_observation_id("AUD")
    sha256 = compute_sha256(audio_bytes)
    ts = utc_now_iso()
    meta = dict(metadata or {})

    ok, msg = validate_upload(file_name, audio_bytes, settings.supported_audio_ext)
    if not ok:
        return AudioAnalysisResult(
            observation_id=obs_id,
            file_name=file_name,
            file_sha256=sha256,
            timestamp_utc=ts,
            duration_sec=0.0,
            sample_rate=0,
            channels=0,
            model_name="none",
            model_status="UNAVAILABLE",
            identification_status=IdentificationStatus.MODEL_UNAVAILABLE.value,
            errors=[msg],
            metadata=meta,
        )

    audio_path = save_upload_bytes(file_name, audio_bytes, subdir="audio")
    try:
        y, sr, channels, duration = load_audio_mono(audio_bytes)
    except Exception as exc:
        return AudioAnalysisResult(
            observation_id=obs_id,
            file_name=file_name,
            file_sha256=sha256,
            timestamp_utc=ts,
            duration_sec=0.0,
            sample_rate=0,
            channels=0,
            model_name="none",
            model_status="UNAVAILABLE",
            identification_status=IdentificationStatus.MODEL_UNAVAILABLE.value,
            audio_file_path=str(audio_path),
            errors=[f"Failed to decode audio file: {exc}. Try WAV/FLAC/OGG format."],
            metadata=meta,
        )

    if len(y) == 0 or sr <= 0:
        return AudioAnalysisResult(
            observation_id=obs_id,
            file_name=file_name,
            file_sha256=sha256,
            timestamp_utc=ts,
            duration_sec=0.0,
            sample_rate=int(sr),
            channels=int(channels),
            model_name="none",
            model_status="INVALID_AUDIO",
            identification_status=IdentificationStatus.MODEL_UNAVAILABLE.value,
            audio_file_path=str(audio_path),
            errors=["Decoded audio contains 0 samples or invalid sample rate."],
            metadata=meta,
        )
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    features, feat_vec = extract_acoustic_features(y, sr)
    yamnet_path = settings.yamnet_model_path
    labels = _load_yamnet_labels(settings.yamnet_labels_path)

    limitations = [
        "BirdNET species-level bird call model is not installed in this lightweight CPU build.",
        "General acoustic band ratios cannot reliably distinguish overlapping species or mimicry.",
    ]

    from audio.yamnet_onnx import get_yamnet

    yamnet = get_yamnet()
    yamnet_ready = yamnet.load()

    limitations = [
        "BirdNET species-level bird call model is not installed in this lightweight CPU build.",
        "General AudioSet sound-event labels (YAMNet) are NOT guaranteed exact species identifications.",
    ]

    if yamnet_ready:
        ym_out = yamnet.predict_events(y, sr, score_threshold=0.15)
        ym_events = ym_out["events"]
        ym_env = ym_out["environmental"]
        model_name = "yamnet.onnx (AudioSet-521) + acoustic_dsp_v1"
        model_status = "READY"
        if ym_events:
            events = ym_events
            env_sounds = ym_env
            bio_events = [e for e in events if e.category == "biological"]
            if bio_events:
                id_status = IdentificationStatus.UNKNOWN.value
                uncertainty = (
                    f"YAMNet ONNX detected {len(bio_events)} biological sound event(s) and "
                    f"{len(env_sounds)} environmental/background event(s). General sound-event "
                    "labels support overlapping sources but are not exact species-level proof."
                )
            else:
                id_status = IdentificationStatus.ENVIRONMENTAL_NOISE.value
                uncertainty = (
                    "YAMNet ONNX detected environmental or non-biological sounds only. "
                    "Not forced into an animal category."
                )
        else:
            events, env_sounds, id_status, uncertainty = _classify_audio_dsp(y, sr, features)
    else:
        limitations.insert(
            0,
            "YAMNet ONNX weights (models/yamnet.onnx) unavailable; running transparent "
            "CPU DSP spectral analysis only (`LIMITED_DSP_ONLY`). No predictions fabricated.",
        )
        model_name = "acoustic_dsp_v1 (SciPy STFT/Welch)"
        model_status = "LIMITED_DSP_ONLY"
        events, env_sounds, id_status, uncertainty = _classify_audio_dsp(y, sr, features)

    candidates: List[SpeciesCandidate] = []
    if yamnet_ready and events:
        bio_ev = [e for e in events if e.category == "biological"]
        seen_lbls = set()
        for ev in bio_ev[:5]:
            if ev.label in seen_lbls:
                continue
            seen_lbls.add(ev.label)
            candidates.append(
                SpeciesCandidate(
                    common_name=ev.label,
                    scientific_name=None,
                    taxonomic_rank="sound_event_group",
                    raw_score=ev.raw_score,
                    score_type="yamnet_audioset_score",
                    source_model="yamnet.onnx",
                    evidence=(
                        f"{ev.start_sec}s-{ev.end_sec}s: {ev.notes} "
                        "Sound-event group only — verify exact species with BirdNET or field context."
                    ),
                    is_calibrated_probability=False,
                )
            )
    if not candidates and id_status == IdentificationStatus.UNKNOWN.value:
        candidates.append(
            SpeciesCandidate(
                common_name="Unidentified biological sound candidate",
                scientific_name=None,
                taxonomic_rank="unknown",
                raw_score=None,
                score_type="dsp_band_screening",
                source_model=model_name,
                evidence=(
                    f"Dominant freq={features.get('dominant_freq_hz', 0):.0f} Hz, "
                    f"spectral flatness={features.get('spectral_flatness', 0):.2f}."
                ),
                is_calibrated_probability=False,
            )
        )
    if duration >= 59.9:
        limitations.append("Audio recording reached the 60s CPU analysis window limit; trailing audio was truncated.")

    return AudioAnalysisResult(
        observation_id=obs_id,
        file_name=file_name,
        file_sha256=sha256,
        timestamp_utc=ts,
        duration_sec=duration,
        sample_rate=sr,
        channels=channels,
        model_name=model_name,
        model_status=model_status,
        identification_status=id_status,
        sound_events=events,
        species_candidates=candidates,
        environmental_sounds=env_sounds,
        acoustic_features=features,
        feature_vector=feat_vec,
        uncertainty_explanation=uncertainty,
        limitations=limitations,
        audio_file_path=str(audio_path),
        metadata=meta,
        errors=[],
    )

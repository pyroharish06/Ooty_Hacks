"""Adversarial & stress-test regression suite for WILD EXPLORER AI.

Covers corrupted/unsupported/empty files, degenerate dimensions, pitch-black and
extreme-blur frames, cartoon/AI/edited authenticity gates, noisy/corrupted audio,
missing metadata, photo/audio mismatch, and Adaption API failure fallbacks.
"""

from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
import soundfile as sf
from PIL import Image, PngImagePlugin

from adaption.client import AdaptionClient
from adaption.research_intelligence import run_research_workflow
from audio.sound_detection import analyze_audio
from core.contracts import EvidenceMatchStatus, IdentificationStatus
from image.authenticity import CARTOON_REJECTION_MESSAGE
from image.pipeline import analyze_image
from multimodal.fusion import fuse_modalities


def _jpg(arr: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _wav(y: np.ndarray, sr: int = 16000) -> bytes:
    buf = BytesIO()
    sf.write(buf, y, sr, format="WAV")
    return buf.getvalue()


def test_corrupted_image_bytes_handled_gracefully():
    res = analyze_image("broken.jpg", b"not-actually-a-jpeg-file")
    assert res.model_status == "INVALID_IMAGE"
    assert res.identification_status == "INVALID_OR_CORRUPTED_IMAGE"
    assert len(res.errors) >= 1
    assert isinstance(res.to_dict(), dict)


def test_empty_and_unsupported_files_handled():
    img_empty = analyze_image("empty.jpg", b"")
    assert img_empty.errors
    assert img_empty.detected_regions_count == 0

    img_bad_ext = analyze_image("payload.exe", b"MZ\x90\x00")
    assert img_bad_ext.errors
    assert "Unsupported" in img_bad_ext.errors[0]

    aud_bad_ext = analyze_audio("notes.pdf", b"%PDF-1.4")
    assert aud_bad_ext.errors
    assert aud_bad_ext.model_status == "UNAVAILABLE"


def test_tiny_1x1_image_rejected_cleanly():
    tiny = np.zeros((1, 1, 3), dtype=np.uint8)
    res = analyze_image("tiny.jpg", _jpg(tiny))
    assert res.model_status == "INVALID_IMAGE"
    assert len(res.errors) >= 1


def test_pitch_black_frame_abstains_honestly():
    black = np.zeros((320, 480, 3), dtype=np.uint8)
    res = analyze_image("pitch_black.jpg", _jpg(black))
    assert "extremely_dark" in res.lighting_condition
    assert res.detected_regions_count == 0
    assert res.identification_status in (
        IdentificationStatus.NO_ANIMAL_DETECTED.value,
        IdentificationStatus.UNKNOWN.value,
    )
    assert any("dark" in w.lower() for w in res.quality.warnings)


def test_corrupted_audio_bytes_handled_gracefully():
    res = analyze_audio("corrupt.wav", b"RIFFxxxxWAVEbadbytes")
    assert res.model_status == "UNAVAILABLE"
    assert len(res.errors) >= 1
    assert isinstance(res.to_dict(), dict)


def test_empty_zero_sample_wav_handled():
    wav = _wav(np.array([], dtype=np.float32), sr=16000)
    res = analyze_audio("zero_samples.wav", wav)
    assert res.model_status == "INVALID_AUDIO"
    assert len(res.errors) >= 1


def test_mixed_tone_plus_heavy_noise_audio_no_crash():
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    rng = np.random.default_rng(123)
    mix = (0.25 * np.sin(2 * np.pi * 2200 * t) + 0.35 * rng.standard_normal(len(t))).astype(np.float32)
    res = analyze_audio("mixed_wildlife_noise.wav", _wav(mix, sr))
    assert res.errors == []
    assert res.duration_sec == 2.0
    assert res.identification_status in (
        IdentificationStatus.UNKNOWN.value,
        IdentificationStatus.ENVIRONMENTAL_NOISE.value,
    )


def test_edited_software_metadata_flagged():
    img = Image.fromarray(np.random.default_rng(9).integers(0, 255, (256, 256, 3), dtype=np.uint8))
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Software", "Adobe Photoshop CC 2026")
    buf = BytesIO()
    img.save(buf, format="PNG", pnginfo=meta)
    res = analyze_image("edited_wildlife.png", buf.getvalue())
    assert res.authenticity is not None
    assert res.authenticity.status == "HEAVILY_MANIPULATED_POSSIBLE"
    assert res.authenticity.requires_manual_review is True


def test_cartoon_rejected_before_detection():
    cartoon = np.zeros((320, 320, 3), dtype=np.uint8)
    cartoon[:, :160] = (0, 220, 255)
    cartoon[:, 160:] = (255, 60, 20)
    cartoon[80:240, 80:240] = (20, 20, 250)
    res = analyze_image("cartoon.jpg", _jpg(cartoon))
    assert res.model_status == "REJECTED_CARTOON"
    assert CARTOON_REJECTION_MESSAGE in res.errors
    assert res.detected_regions_count == 0


def test_extreme_aspect_ratio_image_does_not_crash():
    wide = np.random.default_rng(5).integers(40, 200, (120, 960, 3), dtype=np.uint8)
    res = analyze_image("wide_panorama.jpg", _jpg(wide))
    assert res.errors == []
    assert isinstance(res.to_dict(), dict)


def test_missing_metadata_preserved_in_fusion():
    comp = fuse_modalities(None, None, metadata={})
    assert comp.status == EvidenceMatchStatus.INSUFFICIENT_EVIDENCE.value
    assert "capture_timestamp" in comp.missing_metadata
    assert "gps_coordinates" in comp.missing_metadata


def test_adaption_api_failure_falls_back_cleanly():
    bad_client = AdaptionClient(
        api_key="invalid-test-key",
        base_url="http://127.0.0.1:9",  # unreachable port
        timeout_sec=1,
    )
    out = run_research_workflow(
        "EVIDENCE VERIFIER",
        {"photo_analysis": {"file_name": "x.jpg", "detected_regions_count": 0}},
        client=bad_client,
    )
    assert out["status"] == "API_ERROR_FALLBACK"
    assert out["credits_consumed"] == 0
    assert out["error"]

"""Tests for CPU audio decoding, DSP screening, and spectrogram rendering."""

from io import BytesIO

import numpy as np
import soundfile as sf

from audio.audio_processing import load_audio_mono, render_waveform_and_spectrogram
from audio.sound_detection import analyze_audio
from core.contracts import IdentificationStatus


def _make_wav_bytes(y: np.ndarray, sr: int = 16000) -> bytes:
    buf = BytesIO()
    sf.write(buf, y, sr, format="WAV")
    return buf.getvalue()


def test_audio_invalid_extension():
    res = analyze_audio("clip.txt", b"not audio")
    assert res.model_status == "UNAVAILABLE"
    assert len(res.errors) == 1


def test_tonal_bird_band_audio_flagged_unknown_biological():
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    y = 0.5 * np.sin(2 * np.pi * 2800 * t).astype(np.float32)
    wav = _make_wav_bytes(y, sr)
    res = analyze_audio("tone_2800hz.wav", wav)
    assert res.duration_sec == 2.0
    assert res.sample_rate == sr
    assert res.identification_status == IdentificationStatus.UNKNOWN.value
    assert len(res.feature_vector) == 10
    assert len(res.sound_events) >= 1


def test_broadband_noise_detected_as_environmental():
    sr = 16000
    rng = np.random.default_rng(42)
    noise = (0.3 * rng.standard_normal(sr * 2)).astype(np.float32)
    wav = _make_wav_bytes(noise, sr)
    res = analyze_audio("wind_like_noise.wav", wav)
    assert res.identification_status == IdentificationStatus.ENVIRONMENTAL_NOISE.value
    assert len(res.environmental_sounds) >= 1


def test_spectrogram_rendering_produces_png():
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    y = 0.4 * np.sin(2 * np.pi * 1500 * t).astype(np.float32)
    mono, rate, _, _ = load_audio_mono(_make_wav_bytes(y, sr))
    png = render_waveform_and_spectrogram(mono, rate)
    assert png.startswith(b"\x89PNG")
    assert len(png) > 5000

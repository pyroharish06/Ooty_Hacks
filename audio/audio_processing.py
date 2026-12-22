"""CPU-compatible audio decoding, feature extraction, and waveform/spectrogram rendering."""

from __future__ import annotations

from io import BytesIO
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import signal


def load_audio_mono(audio_bytes: bytes, max_duration_sec: float = 60.0) -> Tuple[np.ndarray, int, int, float]:
    """Decode audio bytes to float32 mono waveform.

    Returns (mono_signal, sample_rate, original_channels, duration_sec).
    """
    data, sr = sf.read(BytesIO(audio_bytes), dtype="float32", always_2d=True)
    orig_channels = int(data.shape[1])
    mono = np.mean(data, axis=1)
    if max_duration_sec and len(mono) > int(sr * max_duration_sec):
        mono = mono[: int(sr * max_duration_sec)]
    duration = float(len(mono) / max(sr, 1))
    return mono.astype(np.float32), int(sr), orig_channels, round(duration, 3)


def extract_acoustic_features(y: np.ndarray, sr: int) -> Tuple[Dict[str, float], List[float]]:
    """Compute interpretable bioacoustic DSP descriptors and a compact normalized vector."""
    if len(y) == 0:
        return {}, []

    rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
    peak = float(np.max(np.abs(y)))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(y))).astype(np.float32)))

    # Power spectrum via Welch's method
    nperseg = min(len(y), 1024)
    if nperseg < 16:
        return {"rms_energy": round(rms, 6), "peak_amplitude": round(peak, 4), "zcr": round(zcr, 4)}, [
            rms, peak, zcr
        ]
    freqs, psd = signal.welch(y, fs=sr, nperseg=nperseg)
    psd_safe = psd + 1e-12
    psd_sum = float(np.sum(psd_safe))

    centroid = float(np.sum(freqs * psd_safe) / psd_sum)
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * psd_safe) / psd_sum))
    geo_mean = float(np.exp(np.mean(np.log(psd_safe))))
    arith_mean = float(np.mean(psd_safe))
    flatness = float(geo_mean / (arith_mean + 1e-12))  # low = tonal/biological, high = broadband noise
    dominant_freq = float(freqs[int(np.argmax(psd))])

    def band_ratio(f_low: float, f_high: float) -> float:
        mask = (freqs >= f_low) & (freqs < f_high)
        if not np.any(mask):
            return 0.0
        return float(np.sum(psd_safe[mask]) / psd_sum)

    # Approximate bioacoustic / noise bands (indicative only, NOT species labels)
    r_sub_200 = band_ratio(0, 200)          # wind rumble / machinery / traffic
    r_200_1k = band_ratio(200, 1000)        # large mammal / amphibian low calls / ambient
    r_1k_4k = band_ratio(1000, 4000)        # many bird/frog/mammal vocalizations
    r_4k_8k = band_ratio(4000, 8000)        # high-pitched birds / insects
    r_8k_plus = band_ratio(8000, sr / 2.0)  # stridulating insects / broadband hiss

    features: Dict[str, float] = {
        "rms_energy": round(rms, 5),
        "peak_amplitude": round(peak, 4),
        "zero_crossing_rate": round(zcr, 4),
        "spectral_centroid_hz": round(centroid, 1),
        "spectral_bandwidth_hz": round(bandwidth, 1),
        "spectral_flatness": round(flatness, 4),
        "dominant_freq_hz": round(dominant_freq, 1),
        "band_0_200hz_ratio": round(r_sub_200, 4),
        "band_200_1000hz_ratio": round(r_200_1k, 4),
        "band_1k_4k_ratio": round(r_1k_4k, 4),
        "band_4k_8k_ratio": round(r_4k_8k, 4),
        "band_8k_plus_ratio": round(r_8k_plus, 4),
    }

    vec = np.array(
        [
            min(rms * 5.0, 1.0),
            zcr,
            min(centroid / 8000.0, 1.0),
            min(bandwidth / 6000.0, 1.0),
            flatness,
            r_sub_200,
            r_200_1k,
            r_1k_4k,
            r_4k_8k,
            r_8k_plus,
        ],
        dtype=np.float32,
    )
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm
    return features, [round(float(x), 6) for x in vec]


def render_waveform_and_spectrogram(y: np.ndarray, sr: int) -> bytes:
    """Render a clean dark-themed waveform + STFT spectrogram PNG as bytes."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 4.8), dpi=120)
    fig.patch.set_facecolor("#0f172a")

    times = np.arange(len(y)) / max(sr, 1)
    ax1.set_facecolor("#111827")
    ax1.plot(times, y, color="#34d399", linewidth=0.7, alpha=0.9)
    ax1.set_title("Waveform (Amplitude vs. Time)", color="#e2e8f0", fontsize=10)
    ax1.set_ylabel("Amplitude", color="#94a3b8", fontsize=8)
    ax1.tick_params(colors="#94a3b8", labelsize=8)
    ax1.grid(True, color="#1e293b", linewidth=0.5)
    for spine in ax1.spines.values():
        spine.set_color("#334155")

    ax2.set_facecolor("#111827")
    nperseg = min(512, max(64, len(y) // 16))
    if len(y) >= nperseg:
        f, t, sxx = signal.spectrogram(y, fs=sr, nperseg=nperseg)
        sxx_db = 10.0 * np.log10(sxx + 1e-10)
        pcm = ax2.pcolormesh(t, f, sxx_db, shading="gouraud", cmap="viridis")
        fig.colorbar(pcm, ax=ax2, label="dB").ax.tick_params(colors="#94a3b8", labelsize=7)
    ax2.set_title("Spectrogram (Frequency vs. Time)", color="#e2e8f0", fontsize=10)
    ax2.set_xlabel("Time (s)", color="#94a3b8", fontsize=8)
    ax2.set_ylabel("Frequency (Hz)", color="#94a3b8", fontsize=8)
    ax2.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax2.spines.values():
        spine.set_color("#334155")

    fig.tight_layout(pad=1.2)
    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()

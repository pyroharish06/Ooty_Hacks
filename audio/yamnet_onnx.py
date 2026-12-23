"""Real YAMNet ONNX Runtime CPU audio-event classifier (Google AudioSet, 521 classes).

Model: `models/yamnet.onnx` (16 MB, Apache-2.0, 16 kHz mono float32 waveform input).
Verified SHA-256: `1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19`.

Maps AudioSet classes into the WILD EXPLORER AI curated wildlife sound catalogue:
  - Mammals (Tiger/roaring cats, Elephant, Deer/ungulates, Monkey/primates, Wolf/canids, etc.)
  - Birds (Owl, Eagle/hawks, Crow, Peacock/peafowl, Parrot, etc.)
  - Amphibians (Frog, Toad)
  - Insects (Cricket, Cicada, Bee)
  - Environmental (Wind, Rain, Water, Human activity, Vehicle noise)
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
from scipy import signal

from config.settings import settings
from core.contracts import SoundEvent

YAMNET_MODEL_URL = "https://huggingface.co/zeropointnine/yamnet-onnx/resolve/main/yamnet.onnx"
YAMNET_KNOWN_SHA256 = "1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19"

# Curated catalogue mapping: AudioSet lowercase substring -> (catalogue_group, category)
CURATED_AUDIO_CATALOGUE: List[Tuple[str, str, str]] = [
    # Mammals
    ("roaring cats", "mammal:tiger/lion/big_cat", "biological"),
    ("roar", "mammal:big_cat", "biological"),
    ("elephant", "mammal:elephant", "biological"),
    ("howl", "mammal:wolf/canid", "biological"),
    ("wolf", "mammal:wolf", "biological"),
    ("growling", "mammal:carnivore", "biological"),
    ("dog", "mammal:canid/dog", "biological"),
    ("bark", "mammal:canid/dog", "biological"),
    ("cat", "mammal:felid/cat", "biological"),
    ("monkey", "mammal:monkey/primate", "biological"),
    ("primate", "mammal:monkey/primate", "biological"),
    ("chatter", "mammal:monkey/primate", "biological"),
    ("horse", "mammal:horse", "biological"),
    ("cattle", "mammal:bovine", "biological"),
    ("cowbell", "mammal:bovine", "biological"),
    ("deer", "mammal:deer", "biological"),
    ("elk", "mammal:deer", "biological"),
    ("wild animals", "mammal:wildlife_other", "biological"),
    ("animal", "wildlife:general_animal", "biological"),
    # Birds
    ("owl", "bird:owl", "biological"),
    ("eagle", "bird:eagle", "biological"),
    ("hawk", "bird:raptor", "biological"),
    ("crow", "bird:crow", "biological"),
    ("raven", "bird:crow", "biological"),
    ("parrot", "bird:parrot", "biological"),
    ("peacock", "bird:peacock", "biological"),
    ("fowl", "bird:peacock/fowl", "biological"),
    ("bird vocalization", "bird:general_bird", "biological"),
    ("chirp", "bird:general_bird", "biological"),
    ("tweet", "bird:general_bird", "biological"),
    ("squawk", "bird:general_bird", "biological"),
    ("bird", "bird:general_bird", "biological"),
    # Amphibians
    ("frog", "amphibian:frog", "biological"),
    ("croak", "amphibian:frog/toad", "biological"),
    ("toad", "amphibian:toad", "biological"),
    # Insects
    ("cricket", "insect:cricket", "biological"),
    ("cicada", "insect:cicada", "biological"),
    ("bee", "insect:bee", "biological"),
    ("buzz", "insect:bee/flying_insect", "biological"),
    ("insect", "insect:general_insect", "biological"),
    # Environmental
    ("wind", "environmental:wind", "environmental_noise"),
    ("rain", "environmental:rain", "environmental_noise"),
    ("water", "environmental:water", "environmental_noise"),
    ("stream", "environmental:water", "environmental_noise"),
    ("thunder", "environmental:weather", "environmental_noise"),
    ("speech", "environmental:human_activity", "environmental_noise"),
    ("human", "environmental:human_activity", "environmental_noise"),
    ("vehicle", "environmental:vehicle_noise", "environmental_noise"),
    ("car", "environmental:vehicle_noise", "environmental_noise"),
    ("engine", "environmental:vehicle_noise", "environmental_noise"),
    ("traffic", "environmental:vehicle_noise", "environmental_noise"),
    ("motorcycle", "environmental:vehicle_noise", "environmental_noise"),
    ("truck", "environmental:vehicle_noise", "environmental_noise"),
    ("aircraft", "environmental:vehicle_noise", "environmental_noise"),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_yamnet_model() -> Tuple[Optional[Path], str]:
    path = settings.yamnet_model_path
    if path.exists() and path.stat().st_size > 1_000_000:
        if _sha256(path) == YAMNET_KNOWN_SHA256:
            return path, "OK"
        return None, f"Checksum mismatch for {path.name}."
    if not settings.auto_download_models:
        return None, "YAMNet model not found and auto-download disabled."
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".onnx.part")
    try:
        with requests.get(YAMNET_MODEL_URL, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        if _sha256(tmp) != YAMNET_KNOWN_SHA256:
            tmp.unlink(missing_ok=True)
            return None, "Downloaded YAMNet ONNX failed SHA-256 verification."
        tmp.replace(path)
        return path, "DOWNLOADED"
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return None, f"Failed to download YAMNet ONNX: {exc}"


def _map_audioset_label(display_name: str) -> Tuple[str, str]:
    low = display_name.lower()
    for needle, grp, cat in CURATED_AUDIO_CATALOGUE:
        if needle in low:
            return grp, cat
    return "environmental:unknown", "environmental_noise"


def resample_to_16k(y: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000 or len(y) == 0:
        return y.astype(np.float32)
    from math import gcd

    g = gcd(int(sr), 16000)
    up = 16000 // g
    down = int(sr) // g
    return signal.resample_poly(y, up, down).astype(np.float32)


class YamnetOnnxClassifier:
    """Lazy-loading YAMNet ONNX Runtime CPU sound-event classifier."""

    def __init__(self) -> None:
        self._session = None
        self._input_name: Optional[str] = None
        self._labels: List[str] = []
        self.available = False
        self.status_message = "Not initialized"
        self.model_name = "YAMNet ONNX (AudioSet-521)"

    def load(self) -> bool:
        if self._session is not None and self._labels:
            return True
        if not settings.yamnet_labels_path.exists():
            self.status_message = f"Missing {settings.yamnet_labels_path}"
            return False
        mdl_path, msg = ensure_yamnet_model()
        if mdl_path is None:
            self.status_message = msg
            return False
        try:
            import onnxruntime as ort

            with settings.yamnet_labels_path.open("r", encoding="utf-8") as f:
                self._labels = [row.get("display_name", "") for row in csv.DictReader(f)]
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self._session = ort.InferenceSession(
                str(mdl_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            self.available = True
            self.status_message = f"Loaded {self.model_name} ({len(self._labels)} classes, CPU)"
            return True
        except Exception as exc:
            self.status_message = f"Failed to load YAMNet ONNX: {exc}"
            self.available = False
            return False

    def predict_events(
        self,
        y: np.ndarray,
        sr: int,
        score_threshold: float = 0.15,
    ) -> Dict[str, object]:
        """Run YAMNet on 16 kHz mono audio and return timestamped overlapping events."""
        if not self.load() or self._session is None or self._input_name is None:
            return {"events": [], "environmental": [], "top_scores": []}

        wav16 = resample_to_16k(y, sr)
        if len(wav16) < 15600:
            wav16 = np.pad(wav16, (0, 15600 - len(wav16)))

        scores = self._session.run(None, {self._input_name: wav16})[0]  # (T, 521)
        mean_scores = np.mean(scores, axis=0)
        max_scores = np.max(scores, axis=0)

        top_idx = np.argsort(max_scores)[::-1][:10]
        events: List[SoundEvent] = []
        env_sounds: List[str] = []
        top_summary: List[Dict[str, object]] = []

        for idx in top_idx:
            if idx >= len(self._labels):
                continue
            name = self._labels[idx]
            peak = float(max_scores[idx])
            avg = float(mean_scores[idx])
            grp, cat = _map_audioset_label(name)
            top_summary.append({"label": name, "group": grp, "category": cat, "peak_score": round(peak, 3), "mean_score": round(avg, 3)})
            if peak < score_threshold:
                continue
            active_frames = np.where(scores[:, idx] >= score_threshold)[0]
            start_sec = round(float(active_frames[0]) * 0.48, 2) if len(active_frames) else 0.0
            end_sec = round(min(len(wav16) / 16000.0, float(active_frames[-1]) * 0.48 + 0.96), 2) if len(active_frames) else round(len(wav16) / 16000.0, 2)
            if cat == "environmental_noise":
                env_sounds.append(f"{name} (peak={peak:.2f})")
            events.append(
                SoundEvent(
                    label=f"{name} [{grp}]",
                    category=cat,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    raw_score=round(peak, 3),
                    source_model="yamnet.onnx",
                    notes=f"AudioSet class mean={avg:.3f}, peak={peak:.3f}. General sound event (not guaranteed species ID).",
                )
            )

        return {"events": events, "environmental": env_sounds, "top_scores": top_summary}


_GLOBAL_YAMNET: Optional[YamnetOnnxClassifier] = None


def get_yamnet() -> YamnetOnnxClassifier:
    global _GLOBAL_YAMNET
    if _GLOBAL_YAMNET is None:
        _GLOBAL_YAMNET = YamnetOnnxClassifier()
    return _GLOBAL_YAMNET

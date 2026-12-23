"""CPU-compatible zero-shot wildlife candidate classifier using CLIP ViT-B/32 INT8 ONNX.

Uses:
- `models/clip_vision_int8.onnx` (85 MB, MIT license, OpenAI CLIP ViT-B/32 via Xenova)
- `data/wildlife_clip_catalog.npz` (166 KB, precomputed 88-taxon prompt-ensembled text embeddings)

Requires only ONNX Runtime, OpenCV, and NumPy — NO PyTorch, NO transformers, NO tokenizers.

Scientific honesty note:
CLIP cosine similarities are NOT calibrated species probabilities. Results are always
reported as provisional candidate rankings requiring human/expert verification for rare,
nocturnal, IR, or out-of-distribution wildlife.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from config.settings import settings
from core.contracts import SpeciesCandidate

CLIP_KNOWN_SHA256 = "0ab0c1b3ace708e539633af1744d5a95247fe4e14d3e08ff197ef82a6cb9bd93"
CLIP_LICENSE_NOTE = "OpenAI CLIP ViT-B/32 (MIT License), INT8 ONNX export via Xenova/clip-vit-base-patch32."
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_clip_vision_model(auto_download: Optional[bool] = None) -> Tuple[Optional[Path], str]:
    path = settings.clip_vision_model_path
    if path.exists() and path.stat().st_size > 10_000_000:
        if _sha256(path) != CLIP_KNOWN_SHA256:
            return None, f"Checksum mismatch for {path.name}; refusing unverified artifact."
        return path, "OK"

    allow = settings.auto_download_models if auto_download is None else auto_download
    if not allow:
        return None, "CLIP vision model not found and auto-download is disabled."

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".onnx.part")
    try:
        with requests.get(settings.clip_vision_model_url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        if _sha256(tmp) != CLIP_KNOWN_SHA256:
            tmp.unlink(missing_ok=True)
            return None, "Downloaded CLIP vision model failed SHA-256 verification."
        tmp.replace(path)
        return path, "DOWNLOADED"
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return None, f"Failed to download CLIP vision model: {exc}"


class ClipWildlifeClassifier:
    """Lazy-loading ONNX Runtime CPU zero-shot classifier over 88 common wildlife taxa."""

    def __init__(self) -> None:
        self._session = None
        self._input_name: Optional[str] = None
        self._embeddings: Optional[np.ndarray] = None
        self._labels: List[str] = []
        self._scientific_names: List[str] = []
        self._groups: List[str] = []
        self.available: bool = False
        self.status_message: str = "Not initialized"
        self.model_name: str = "clip_vision_int8.onnx (88 wildlife taxa)"

    def load(self) -> bool:
        if self._session is not None and self._embeddings is not None:
            return True

        catalog_path = settings.wildlife_catalog_path
        if not catalog_path.exists():
            self.status_message = f"Wildlife catalog missing: {catalog_path}"
            self.available = False
            return False

        model_path, msg = ensure_clip_vision_model()
        if model_path is None:
            self.status_message = msg
            self.available = False
            return False

        try:
            import onnxruntime as ort

            data = np.load(catalog_path, allow_pickle=False)
            self._embeddings = data["embeddings"].astype(np.float32)
            self._labels = [str(x) for x in data["labels"]]
            self._scientific_names = [str(x) for x in data["scientific_names"]]
            self._groups = [str(x) for x in data["groups"]]

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 2
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name
            self.available = True
            self.status_message = f"Loaded {model_path.name} with {len(self._labels)} wildlife taxa (ONNX CPU)"
            return True
        except Exception as exc:
            self.status_message = f"Failed to load CLIP wildlife classifier: {exc}"
            self.available = False
            return False

    @staticmethod
    def clip_preprocess_bgr(bgr_crop: np.ndarray, size: int = 224) -> np.ndarray:
        """Preprocess BGR image for CLIP while preserving natural animal proportions.

        - For normal aspect ratios (<= 1.6): resize shortest side to `size` (bicubic)
          and center-crop to `size x size` (standard OpenAI CLIP transform).
        - For extreme aspect ratios (> 1.6, e.g., snakes, stretched side profiles):
          letterbox-pad onto a neutral canvas so heads/tails are never clipped.
        """
        h, w = bgr_crop.shape[:2]
        aspect = max(w / max(h, 1), h / max(w, 1))
        if aspect <= 1.6:
            scale = size / min(w, h)
            nw, nh = max(size, int(round(w * scale))), max(size, int(round(h * scale)))
            resized = cv2.resize(bgr_crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
            x0 = (nw - size) // 2
            y0 = (nh - size) // 2
            square = resized[y0 : y0 + size, x0 : x0 + size]
        else:
            scale = size / max(w, h)
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            resized = cv2.resize(bgr_crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
            square = np.full((size, size, 3), 120, dtype=np.uint8)
            x0 = (size - nw) // 2
            y0 = (size - nh) // 2
            square[y0 : y0 + nh, x0 : x0 + nw] = resized

        rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.transpose((rgb - CLIP_MEAN) / CLIP_STD, (2, 0, 1))[np.newaxis, ...]

    def rank_candidates(
        self, bgr_crop: np.ndarray, top_k: int = 5
    ) -> List[SpeciesCandidate]:
        """Rank the top-K wildlife candidate labels by CLIP cosine similarity."""
        if not self.load() or self._session is None or self._embeddings is None or self._input_name is None:
            return []
        if bgr_crop.size == 0:
            return []

        blob = self.clip_preprocess_bgr(bgr_crop, size=224)

        img_emb = self._session.run(["image_embeds"], {self._input_name: blob})[0]
        img_emb = img_emb / (np.linalg.norm(img_emb, axis=-1, keepdims=True) + 1e-8)
        sims = (img_emb @ self._embeddings.T)[0]

        order = np.argsort(sims)[::-1][:top_k]
        candidates: List[SpeciesCandidate] = []
        for idx in order:
            sim_val = float(sims[idx])
            label = self._labels[idx]
            sci = self._scientific_names[idx]
            grp = self._groups[idx]
            candidates.append(
                SpeciesCandidate(
                    common_name=label.title(),
                    scientific_name=sci,
                    taxonomic_rank=f"wildlife_candidate ({grp})",
                    raw_score=round(sim_val, 4),
                    score_type="clip_cosine_similarity",
                    source_model="clip_vision_int8.onnx",
                    evidence=(
                        f"Zero-shot CLIP visual-text cosine similarity={sim_val:.3f} across "
                        f"{len(self._labels)} common wildlife taxa. NOT a calibrated probability — "
                        "verify with additional angles or expert review."
                    ),
                    is_calibrated_probability=False,
                )
            )
        return candidates

    def get_catalog_size(self) -> int:
        return len(self._labels) if self._labels else 88

    def get_info(self) -> Dict[str, object]:
        return {
            "available": self.available,
            "model_name": self.model_name,
            "status": self.status_message,
            "catalog_size": self.get_catalog_size(),
            "license": CLIP_LICENSE_NOTE,
        }


_GLOBAL_CLASSIFIER: Optional[ClipWildlifeClassifier] = None


def get_wildlife_classifier() -> ClipWildlifeClassifier:
    global _GLOBAL_CLASSIFIER
    if _GLOBAL_CLASSIFIER is None:
        _GLOBAL_CLASSIFIER = ClipWildlifeClassifier()
    return _GLOBAL_CLASSIFIER

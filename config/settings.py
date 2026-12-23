"""Centralized configuration for WILD EXPLORER AI.

Reads settings from environment variables, optional .env file, and
Streamlit secrets without ever hardcoding API credentials.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)


def _get_secret_or_env(key: str, default: str = "") -> str:
    """Return a value from env vars, falling back to Streamlit secrets if present."""
    val = os.getenv(key)
    if val is not None and val != "":
        return val
    try:
        import streamlit as st  # local import to keep non-UI modules lightweight

        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


def _get_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# Standard 80 COCO class names (used by YOLO11n / YOLOv8n / YOLOX ONNX detectors)
COCO_CLASS_NAMES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

# COCO animal class IDs (indices into COCO_CLASS_NAMES)
COCO_ANIMAL_CLASSES: Dict[int, str] = {
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
}

# Verified coarse-to-ecological mapping (NEVER specific species claims from YOLO alone)
COCO_CLASS_TAXONOMY_HINT: Dict[str, str] = {
    "bird": "Class Aves (birds)",
    "cat": "Family Felidae (felids; wild or domestic)",
    "dog": "Family Canidae (canids; wild or domestic)",
    "horse": "Family Equidae (equids)",
    "sheep": "Family Bovidae (caprines / ovines)",
    "cow": "Family Bovidae (bovines)",
    "elephant": "Family Elephantidae (elephants)",
    "bear": "Family Ursidae (bears)",
    "zebra": "Genus Equus (zebras)",
    "giraffe": "Genus Giraffa (giraffes)",
}


@dataclass
class Settings:
    base_dir: Path = BASE_DIR
    data_dir: Path = field(default_factory=lambda: BASE_DIR / os.getenv("WILDWATCH_DATA_DIR", "data"))
    models_dir: Path = field(default_factory=lambda: BASE_DIR / os.getenv("WILDWATCH_MODELS_DIR", "models"))
    db_path: Path = field(default_factory=lambda: BASE_DIR / os.getenv("WILDWATCH_DB_PATH", "data/wildwatch.db"))
    uploads_dir: Path = field(default_factory=lambda: BASE_DIR / os.getenv("WILDWATCH_DATA_DIR", "data") / "uploads")

    # Image detection
    yolo_model_filename: str = "yolo11n.onnx"
    # Official Ultralytics/ONNX community export fallback chain (documented in models/README.md)
    yolo_model_urls: Tuple[str, ...] = (
        "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx",
    )
    detection_conf_threshold: float = float(os.getenv("WILDWATCH_DETECTION_CONF_THRESHOLD", "0.25"))
    detection_iou_threshold: float = float(os.getenv("WILDWATCH_DETECTION_IOU_THRESHOLD", "0.45"))
    detection_input_size: int = int(os.getenv("WILDWATCH_INPUT_SIZE", "640"))

    # Stage A: Microsoft MegaDetector V6 (primary animal/person/vehicle detector)
    megadetector_model_filename: str = "megadetector_v6.onnx"
    megadetector_model_url: str = (
        "https://huggingface.co/mgranberry/megadetector-v6-yolov10e-320-nhwc-fp16-onnx/resolve/main/model.onnx"
    )

    # Stage B (Primary): Google SpeciesNet v4.0.3b ONNX (2,498 global wildlife species, Apache-2.0)
    speciesnet_model_filename: str = "speciesnet_v403b.onnx"
    speciesnet_model_url: str = (
        "https://huggingface.co/sasakiuri/speciesnet-v4.0.3b-onnx/resolve/main/speciesnet-v4.0.3b-full_image.onnx"
    )
    speciesnet_labels_filename: str = "speciesnet_labels.txt"
    speciesnet_labels_url: str = (
        "https://huggingface.co/sasakiuri/speciesnet-v4.0.3b-onnx/resolve/main/labels.txt"
    )

    # Stage B (Secondary): Zero-shot wildlife candidate classifier (CLIP ViT-B/32 INT8 ONNX, MIT license)
    clip_vision_model_filename: str = "clip_vision_int8.onnx"
    clip_vision_model_url: str = (
        "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_int8.onnx"
    )
    wildlife_catalog_filename: str = "wildlife_clip_catalog.npz"

    # Audio event model (optional YAMNet ONNX + class map)
    yamnet_model_filename: str = "yamnet.onnx"
    yamnet_labels_filename: str = "yamnet_class_map.csv"
    yamnet_labels_url: str = (
        "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
    )

    # Upload validation
    supported_image_ext: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
    supported_audio_ext: Tuple[str, ...] = (".wav", ".flac", ".ogg", ".mp3")
    max_upload_mb: int = int(os.getenv("WILDWATCH_MAX_UPLOAD_MB", "25"))

    # Network & Integrations
    auto_download_models: bool = _get_bool("WILDWATCH_AUTO_DOWNLOAD_MODELS", True)
    enable_online_ecology: bool = _get_bool("WILDWATCH_ENABLE_ONLINE_ECOLOGY", True)
    gbif_timeout_sec: int = int(os.getenv("WILDWATCH_GBIF_TIMEOUT_SEC", "6"))

    # Adaption Labs API (read lazily from env / Streamlit secrets)
    # Documented production base URL: https://api.prod.adaptionlabs.ai/api/v1
    adaption_api_base_url: str = os.getenv(
        "ADAPTION_API_BASE_URL", "https://api.prod.adaptionlabs.ai/api/v1"
    )
    adaption_model: str = os.getenv("ADAPTION_MODEL", "adaption-default")

    @property
    def adaption_api_key(self) -> str:
        return _get_secret_or_env("ADAPTION_API_KEY", "")

    @property
    def yolo_model_path(self) -> Path:
        return self.models_dir / self.yolo_model_filename

    @property
    def fallback_yolo_paths(self) -> Tuple[Path, ...]:
        return (
            self.models_dir / "yolo11n.onnx",
            self.models_dir / "yolov8n.onnx",
        )

    @property
    def yamnet_model_path(self) -> Path:
        return self.models_dir / self.yamnet_model_filename

    @property
    def yamnet_labels_path(self) -> Path:
        return self.models_dir / self.yamnet_labels_filename

    @property
    def clip_vision_model_path(self) -> Path:
        return self.models_dir / self.clip_vision_model_filename

    @property
    def megadetector_model_path(self) -> Path:
        return self.models_dir / self.megadetector_model_filename

    @property
    def speciesnet_model_path(self) -> Path:
        return self.models_dir / self.speciesnet_model_filename

    @property
    def speciesnet_labels_path(self) -> Path:
        return self.models_dir / self.speciesnet_labels_filename

    @property
    def wildlife_catalog_path(self) -> Path:
        return self.data_dir / self.wildlife_catalog_filename

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)


settings = Settings()

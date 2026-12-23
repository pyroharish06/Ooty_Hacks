"""CPU-compatible ONNX Runtime YOLO animal detector.

Prefers `models/yolo11n.onnx` if present and falls back to `models/yolov8n.onnx`.
Uses pure ONNX Runtime + OpenCV + NumPy (no PyTorch or Ultralytics required).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from config.settings import (
    COCO_ANIMAL_CLASSES,
    COCO_CLASS_NAMES,
    COCO_CLASS_TAXONOMY_HINT,
    settings,
)
from core.contracts import AnimalDetection, BoundingBox

MODEL_LICENSE_NOTE = (
    "Ultralytics YOLO pretrained COCO weights are typically AGPL-3.0 (or Enterprise license). "
    "COCO dataset annotations are CC BY 4.0."
)

KNOWN_SHA256: Dict[str, str] = {
    "yolov8n.onnx": "65158dad735be799c2466fa15e260c09558080bd530b42a8d0c3d1b419afd8b5",
}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_yolo_model(auto_download: Optional[bool] = None) -> Tuple[Optional[Path], str]:
    """Locate an existing YOLO ONNX model or download yolov8n.onnx if permitted."""
    for candidate in settings.fallback_yolo_paths:
        if candidate.exists() and candidate.stat().st_size > 1_000_000:
            expected = KNOWN_SHA256.get(candidate.name)
            if expected and _file_sha256(candidate) != expected:
                return None, f"Checksum mismatch for {candidate.name}; refusing unverified artifact."
            return candidate, "OK"

    allow = settings.auto_download_models if auto_download is None else auto_download
    if not allow:
        return None, "Model file not found and auto-download is disabled."

    target = settings.models_dir / "yolov8n.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    last_err = "No download URL configured."
    for url in settings.yolo_model_urls:
        try:
            with requests.get(url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                tmp = target.with_suffix(".onnx.part")
                with tmp.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                expected = KNOWN_SHA256.get(target.name)
                if expected and _file_sha256(tmp) != expected:
                    tmp.unlink(missing_ok=True)
                    last_err = f"Downloaded file checksum mismatch from {url}."
                    continue
                tmp.replace(target)
                return target, "DOWNLOADED"
        except Exception as exc:
            last_err = f"Failed to download from {url}: {exc}"
    return None, last_err


def letterbox(
    image: np.ndarray, new_size: int = 640, color: Tuple[int, int, int] = (114, 114, 114)
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize with aspect ratio preserved and symmetric padding (standard YOLO letterbox)."""
    h, w = image.shape[:2]
    scale = min(new_size / w, new_size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_w = (new_size - nw) / 2.0
    pad_h = (new_size - nh) / 2.0

    if (w, h) != (nw, nh):
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, scale, (pad_w, pad_h)


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
    if len(boxes) == 0:
        return []
    xywh = []
    for x1, y1, x2, y2 in boxes:
        xywh.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
    indices = cv2.dnn.NMSBoxes(xywh, scores.tolist(), score_threshold=0.0, nms_threshold=iou_threshold)
    if len(indices) == 0:
        return []
    return [int(i) for i in np.array(indices).flatten()]


class YoloOnnxDetector:
    """Lazy-loading ONNX Runtime CPU detector for YOLOv8/YOLO11 COCO models."""

    def __init__(self, model_path: Optional[Path] = None, input_size: int = 640) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.input_size = input_size
        self._session = None
        self._input_name: Optional[str] = None
        self.model_name: str = "unavailable"
        self.status_message: str = "Not initialized"
        self.available: bool = False

    def load(self) -> bool:
        if self._session is not None:
            return True
        if self.model_path is None:
            path, msg = ensure_yolo_model()
            if path is None:
                self.status_message = msg
                self.available = False
                return False
            self.model_path = path

        if not self.model_path.exists():
            self.status_message = f"Model file missing: {self.model_path}"
            self.available = False
            return False

        try:
            import onnxruntime as ort

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 2
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            inp = self._session.get_inputs()[0]
            self._input_name = inp.name
            if len(inp.shape) == 4 and isinstance(inp.shape[2], int):
                self.input_size = int(inp.shape[2])
            self.model_name = self.model_path.name
            self.status_message = f"Loaded {self.model_name} (ONNX Runtime CPU)"
            self.available = True
            return True
        except Exception as exc:
            self.status_message = f"Failed to initialize ONNX Runtime session: {exc}"
            self.available = False
            return False

    def detect(
        self,
        bgr: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        include_non_animals: bool = False,
    ) -> Tuple[List[AnimalDetection], int]:
        """Run CPU object detection and return (animal_detections, non_animal_count)."""
        if not self.load() or self._session is None or self._input_name is None:
            return [], 0

        orig_h, orig_w = bgr.shape[:2]
        padded, scale, (pad_w, pad_h) = letterbox(bgr, self.input_size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

        outputs = self._session.run(None, {self._input_name: blob})
        preds = np.array(outputs[0])
        if preds.ndim == 3:
            preds = preds[0]
        # Ultralytics YOLOv8/YOLO11 output shape is (84, 8400) -> transpose to (8400, 84)
        if preds.shape[0] < preds.shape[1] and preds.shape[0] in (84, 85):
            preds = preds.T

        if preds.shape[1] < 6:
            return [], 0

        boxes_cxcywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(class_scores)), class_ids]

        mask = scores >= conf_threshold
        boxes_cxcywh = boxes_cxcywh[mask]
        class_ids = class_ids[mask]
        scores = scores[mask]

        if len(boxes_cxcywh) == 0:
            return [], 0

        cx, cy, bw, bh = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1], boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]
        x1 = (cx - bw / 2.0 - pad_w) / scale
        y1 = (cy - bh / 2.0 - pad_h) / scale
        x2 = (cx + bw / 2.0 - pad_w) / scale
        y2 = (cy + bh / 2.0 - pad_h) / scale

        x1 = np.clip(x1, 0.0, float(orig_w))
        y1 = np.clip(y1, 0.0, float(orig_h))
        x2 = np.clip(x2, 0.0, float(orig_w))
        y2 = np.clip(y2, 0.0, float(orig_h))
        xyxy = np.stack([x1, y1, x2, y2], axis=1)

        keep_indices: List[int] = []
        for cls_id in np.unique(class_ids):
            cls_mask = np.where(class_ids == cls_id)[0]
            nms_local = _nms_xyxy(xyxy[cls_mask], scores[cls_mask], iou_threshold)
            keep_indices.extend(cls_mask[i] for i in nms_local)

        keep_indices.sort(key=lambda idx: float(scores[idx]), reverse=True)

        # Cross-class duplicate suppression for animal detections (prevents one animal
        # from being boxed twice as e.g. both 'cat' and 'dog' / 'cow')
        deduped_indices: List[int] = []
        for idx in keep_indices:
            cid = int(class_ids[idx])
            if cid not in COCO_ANIMAL_CLASSES:
                deduped_indices.append(idx)
                continue
            bx1, by1, bx2, by2 = xyxy[idx]
            area_a = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            suppressed = False
            for kept in deduped_indices:
                if int(class_ids[kept]) not in COCO_ANIMAL_CLASSES:
                    continue
                kx1, ky1, kx2, ky2 = xyxy[kept]
                ix1, iy1 = max(bx1, kx1), max(by1, ky1)
                ix2, iy2 = min(bx2, kx2), min(by2, ky2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_b = max(0.0, kx2 - kx1) * max(0.0, ky2 - ky1)
                union = area_a + area_b - inter
                if union > 0 and (inter / union) >= 0.65:
                    suppressed = True
                    break
            if not suppressed:
                deduped_indices.append(idx)
        keep_indices = deduped_indices

        detections: List[AnimalDetection] = []
        non_animal_count = 0
        region_id = 1
        edge_margin = 4.0

        for idx in keep_indices:
            cid = int(class_ids[idx])
            is_animal = cid in COCO_ANIMAL_CLASSES
            if not is_animal:
                non_animal_count += 1
                if not include_non_animals:
                    continue
            label = COCO_CLASS_NAMES[cid] if cid < len(COCO_CLASS_NAMES) else f"class_{cid}"
            bx1, by1, bx2, by2 = [float(v) for v in xyxy[idx]]
            if bx2 <= bx1 or by2 <= by1:
                continue
            is_edge = (
                bx1 <= edge_margin
                or by1 <= edge_margin
                or bx2 >= orig_w - edge_margin
                or by2 >= orig_h - edge_margin
            )
            detections.append(
                AnimalDetection(
                    region_id=region_id,
                    class_id=cid,
                    label=label,
                    score=round(float(scores[idx]), 4),
                    box=BoundingBox(
                        x1=round(bx1, 1),
                        y1=round(by1, 1),
                        x2=round(bx2, 1),
                        y2=round(by2, 1),
                    ),
                    is_animal=is_animal,
                    is_partial_or_edge=is_edge,
                    taxonomy_hint=COCO_CLASS_TAXONOMY_HINT.get(label, ""),
                    notes=(
                        "Detected region near frame edge (possibly partially visible); "
                        "not guaranteed to be a unique individual."
                        if is_edge
                        else "Detected region — does not guarantee a unique individual."
                    ),
                )
            )
            region_id += 1

        return detections, non_animal_count


_GLOBAL_DETECTOR: Optional[YoloOnnxDetector] = None


def get_detector() -> YoloOnnxDetector:
    global _GLOBAL_DETECTOR
    if _GLOBAL_DETECTOR is None:
        _GLOBAL_DETECTOR = YoloOnnxDetector(input_size=settings.detection_input_size)
    return _GLOBAL_DETECTOR

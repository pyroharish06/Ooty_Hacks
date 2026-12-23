"""Stage A: Microsoft MegaDetector V6 (MDV6-yolov10-e) ONNX Runtime CPU detector.

Purpose-built for wildlife camera traps (day, night, IR, blurry, distant,
overlapping, multi-animal herds). Outputs ONLY 3 classes:
  0: animal
  1: person
  2: vehicle (car)

Never assigns misleading COCO species labels like 'cow' or 'zebra'.
License: AGPL-3.0 (Ultralytics YOLOv10 base / MegaDetector v6 export).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from config.settings import settings
from core.contracts import AnimalDetection, BoundingBox

MDV6_LICENSE_NOTE = (
    "Microsoft MegaDetector V6 (MDV6-yolov10-e ONNX export): AGPL-3.0 license."
)
MDV6_KNOWN_SHA256 = "986dbefa4e942600596d9bb76f8b206c840f3a3a44564f380bc65fadc0ed9ad1"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_megadetector_model(auto_download: Optional[bool] = None) -> Tuple[Optional[Path], str]:
    path = settings.megadetector_model_path
    if path.exists() and path.stat().st_size > 20_000_000:
        if _file_sha256(path) != MDV6_KNOWN_SHA256:
            return None, f"Checksum mismatch for {path.name}; refusing unverified artifact."
        return path, "OK"

    allow = settings.auto_download_models if auto_download is None else auto_download
    if not allow:
        return None, "MegaDetector V6 model not found and auto-download is disabled."

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".onnx.part")
    try:
        with requests.get(settings.megadetector_model_url, stream=True, timeout=180) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        if _file_sha256(tmp) != MDV6_KNOWN_SHA256:
            tmp.unlink(missing_ok=True)
            return None, "Downloaded MegaDetector V6 failed SHA-256 verification."
        tmp.replace(path)
        return path, "DOWNLOADED"
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return None, f"Failed to download MegaDetector V6: {exc}"


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
    if len(boxes) == 0:
        return []
    xywh = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in boxes]
    indices = cv2.dnn.NMSBoxes(xywh, scores.tolist(), score_threshold=0.0, nms_threshold=iou_threshold)
    if len(indices) == 0:
        return []
    return [int(i) for i in np.array(indices).flatten()]


class MegaDetectorV6:
    """Lazy-loading ONNX Runtime CPU detector for MDV6-yolov10-e (320x320 NHWC uint8)."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = Path(model_path) if model_path else None
        self._session = None
        self._input_name: Optional[str] = None
        self.model_name = "MDV6-yolov10-e (megadetector_v6.onnx)"
        self.status_message = "Not initialized"
        self.available = False

    def load(self) -> bool:
        if self._session is not None:
            return True
        if self.model_path is None:
            path, msg = ensure_megadetector_model()
            if path is None:
                self.status_message = msg
                self.available = False
                return False
            self.model_path = path

        if not self.model_path.exists():
            self.status_message = f"Model missing: {self.model_path}"
            self.available = False
            return False

        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            self.available = True
            self.status_message = f"Loaded {self.model_name} (ONNX Runtime CPU)"
            return True
        except Exception as exc:
            self.status_message = f"Failed to load MegaDetector V6: {exc}"
            self.available = False
            return False

    def detect(
        self,
        bgr: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> Tuple[List[AnimalDetection], int]:
        """Return (animal_detections, non_animal_count) with NMS applied."""
        if not self.load() or self._session is None or self._input_name is None:
            return [], 0

        orig_h, orig_w = bgr.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(bgr, (320, 320), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.uint8)[np.newaxis, ...]

        out = self._session.run(None, {self._input_name: blob})[0][0]  # (7, 300)
        # Rows: cx, cy, w, h, animal_score, person_score, vehicle_score
        animal_boxes: List[List[float]] = []
        animal_scores: List[float] = []
        non_animal_count = 0

        for j in range(out.shape[1]):
            cx, cy, bw, bh, s_anim, s_pers, s_car = out[:, j]
            best_other = max(float(s_pers), float(s_car))
            if float(s_anim) >= conf_threshold and float(s_anim) >= best_other:
                x1 = max(0.0, min(float(orig_w), (float(cx) - float(bw) / 2.0) / 320.0 * orig_w))
                y1 = max(0.0, min(float(orig_h), (float(cy) - float(bh) / 2.0) / 320.0 * orig_h))
                x2 = max(0.0, min(float(orig_w), (float(cx) + float(bw) / 2.0) / 320.0 * orig_w))
                y2 = max(0.0, min(float(orig_h), (float(cy) + float(bh) / 2.0) / 320.0 * orig_h))
                if x2 > x1 + 2 and y2 > y1 + 2:
                    animal_boxes.append([x1, y1, x2, y2])
                    animal_scores.append(float(s_anim))
            elif best_other >= max(conf_threshold, 0.35):
                non_animal_count += 1

        if not animal_boxes:
            return [], non_animal_count

        boxes_arr = np.array(animal_boxes, dtype=np.float32)
        scores_arr = np.array(animal_scores, dtype=np.float32)
        keep = _nms_xyxy(boxes_arr, scores_arr, iou_threshold)
        keep.sort(key=lambda i: float(scores_arr[i]), reverse=True)

        detections: List[AnimalDetection] = []
        edge_margin = 4.0
        for region_id, idx in enumerate(keep, start=1):
            x1, y1, x2, y2 = [float(v) for v in boxes_arr[idx]]
            score = float(scores_arr[idx])
            is_edge = (
                x1 <= edge_margin
                or y1 <= edge_margin
                or x2 >= orig_w - edge_margin
                or y2 >= orig_h - edge_margin
            )
            detections.append(
                AnimalDetection(
                    region_id=region_id,
                    class_id=0,
                    label="animal",
                    score=round(score, 4),
                    box=BoundingBox(round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)),
                    is_animal=True,
                    is_partial_or_edge=is_edge,
                    taxonomy_hint="Animalia (MegaDetector V6 region)",
                    notes=(
                        "Detected animal region (edge/partially visible)."
                        if is_edge
                        else "Detected animal region."
                    ),
                )
            )
        return detections, non_animal_count

    def get_info(self) -> Dict[str, object]:
        return {
            "available": self.available,
            "model_name": self.model_name,
            "status": self.status_message,
            "license": MDV6_LICENSE_NOTE,
        }


_GLOBAL_MDV6: Optional[MegaDetectorV6] = None


def get_megadetector() -> MegaDetectorV6:
    global _GLOBAL_MDV6
    if _GLOBAL_MDV6 is None:
        _GLOBAL_MDV6 = MegaDetectorV6()
    return _GLOBAL_MDV6

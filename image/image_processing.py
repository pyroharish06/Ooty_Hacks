"""Conservative image quality assessment, enhancement, and feature extraction.

Supports daylight, night, infrared/thermal-style, dark, blurry, and low-quality
images using conservative operations (CLAHE on luminance, mild gamma lift).
Never invents missing visual details.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from core.contracts import AnimalDetection, ImageQualityReport


def load_image_bgr(image_bytes: bytes) -> Tuple[np.ndarray, int, int]:
    """Decode uploaded image bytes safely (respecting EXIF orientation) into BGR ndarray."""
    with Image.open(BytesIO(image_bytes)) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        rgb = np.array(pil_img.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    return bgr, w, h


def assess_image_quality(bgr: np.ndarray) -> ImageQualityReport:
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    brightness_mean = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Detect grayscale OR monochrome-tinted (e.g., green-tinted night-vision / IR) camera-trap images
    b, g, r = cv2.split(bgr)
    rg_diff = r.astype(np.float32) - g.astype(np.float32)
    rb_diff = r.astype(np.float32) - b.astype(np.float32)
    diff_rg = float(np.mean(np.abs(rg_diff)))
    diff_rb = float(np.mean(np.abs(rb_diff)))
    std_rg = float(np.std(rg_diff))
    std_rb = float(np.std(rb_diff))
    is_pure_gray = diff_rg < 6.0 and diff_rb < 6.0
    is_tinted_ir = std_rg < 12.0 and std_rb < 12.0 and brightness_mean < 120.0
    is_ir_like = is_pure_gray or is_tinted_ir

    is_dark = brightness_mean < 65.0
    is_blurry = blur_var < 60.0

    warnings: List[str] = []
    if is_dark:
        warnings.append("Low brightness (dark/night image). Conservative enhancement may assist detection.")
    if is_blurry:
        warnings.append(f"Low sharpness score (Laplacian var={blur_var:.1f}). Details may be obscured.")
    if is_ir_like:
        warnings.append(
            "Monochrome or tinted night-vision/IR-like image detected. Color cues are unreliable "
            "and COCO detectors frequently confuse wild quadrupeds (e.g., lions, tigers, deer) "
            "with domestic classes (cow, horse, dog)."
        )
    if w < 320 or h < 320:
        warnings.append(f"Low resolution ({w}x{h}px). Small animals may be missed.")

    return ImageQualityReport(
        width=w,
        height=h,
        brightness_mean=round(brightness_mean, 2),
        contrast_std=round(contrast_std, 2),
        blur_laplacian_var=round(blur_var, 2),
        is_dark=is_dark,
        is_blurry=is_blurry,
        is_grayscale_or_ir_like=is_ir_like,
        enhancements_applied=[],
        warnings=warnings,
    )


def detect_thermal_or_haze_conditions(bgr: np.ndarray, quality: ImageQualityReport) -> List[str]:
    """Detect non-standard camera-trap imaging conditions without fabricating detail."""
    tags: List[str] = []
    if quality.brightness_mean < 18.0:
        tags.append("extremely_dark")
    elif quality.is_dark:
        tags.append("low_light_night")
    else:
        tags.append("daylight")

    if quality.is_grayscale_or_ir_like:
        tags.append("infrared_or_monochrome")

    if quality.is_blurry:
        tags.append("blurry")

    # Detect false-color thermal-style images (strong red/blue/yellow, minimal mid-green foliage)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat = hsv[:, :, 0], hsv[:, :, 1]
    high_sat = float(np.mean(sat > 110))
    green_frac = float(np.mean((hue >= 35) & (hue <= 85) & (sat > 60)))
    purple_warm_frac = float(np.mean(((hue <= 30) | (hue >= 120)) & (sat > 100)))
    if not quality.is_grayscale_or_ir_like and high_sat > 0.35 and purple_warm_frac > 0.35 and green_frac < 0.08:
        tags.append("thermal_style")

    # Replace generic 'daylight' when image is actually IR/monochrome or thermal
    if "daylight" in tags and ("infrared_or_monochrome" in tags or "thermal_style" in tags):
        tags.remove("daylight")

    # Detect haze/fog/rain (low contrast with lifted dark floor)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    p10 = float(np.percentile(gray, 10))
    if not quality.is_dark and quality.contrast_std < 38.0 and p10 > 75.0:
        tags.append("haze_fog_rain")

    return tags


def enhance_image_conservatively(
    bgr: np.ndarray, quality: ImageQualityReport
) -> Tuple[np.ndarray, List[str]]:
    """Apply conservative luminance enhancement only when needed.

    Uses mild gamma lift for very dark frames and CLAHE on LAB L-channel for
    low-contrast/night frames. Does not hallucinate or sharpen aggressively.
    """
    out = bgr.copy()
    applied: List[str] = []

    if quality.is_dark:
        gamma = 1.45 if quality.brightness_mean < 40.0 else 1.25
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, table)
        applied.append(f"Gamma lift (gamma={gamma:.2f})")

    if quality.is_dark or quality.contrast_std < 38.0:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        out = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        applied.append("CLAHE on luminance channel (clipLimit=2.0)")

    quality.enhancements_applied = applied
    return out, applied


def draw_detections(
    bgr: np.ndarray,
    detections: List[AnimalDetection],
    is_ir_or_dark: bool = False,
    display_labels: dict[int, str] | None = None,
) -> np.ndarray:
    """Draw clean, color-coded bounding boxes and honest coarse-region labels on an image copy."""
    canvas = bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(w, h) / 300)))
    font_scale = max(0.45, min(w, h) / 1100.0)

    for det in detections:
        x1 = int(max(0, min(w - 1, round(det.box.x1))))
        y1 = int(max(0, min(h - 1, round(det.box.y1))))
        x2 = int(max(0, min(w - 1, round(det.box.x2))))
        y2 = int(max(0, min(h - 1, round(det.box.y2))))

        is_uncertain = det.score < 0.70 or is_ir_or_dark
        color = (0, 191, 255) if is_uncertain else (46, 204, 113)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        edge_tag = " [edge]" if det.is_partial_or_edge else ""
        override = display_labels.get(det.region_id) if display_labels else None
        if override:
            text = f"#{det.region_id} {override} ({det.score:.2f}){edge_tag}"
        elif is_uncertain:
            text = f"#{det.region_id} wildlife? ({det.score:.2f}){edge_tag}"
        else:
            text = f"#{det.region_id} animal [COCO:{det.label} {det.score:.2f}]{edge_tag}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty = y1 - 8 if y1 - th - 10 > 0 else y1 + th + 10
        cv2.rectangle(
            canvas,
            (x1, max(0, ty - th - 4)),
            (min(w - 1, x1 + tw + 6), min(h - 1, ty + baseline + 2)),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            text,
            (x1 + 3, min(h - 4, ty)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (15, 23, 42),
            1,
            cv2.LINE_AA,
        )

    return canvas


def save_image_bgr(bgr: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), bgr)
    return path


def extract_visual_feature_vector(bgr: np.ndarray, bins: int = 16) -> List[float]:
    """Extract a compact, normalized visual descriptor (HSV histogram + gradient stats).

    Used as a lightweight CPU-only feature vector for unfamiliar observation
    clustering in the open-set novelty foundation.
    """
    small = cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [bins], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [bins // 2], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [bins // 2], [0, 256]).flatten()

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    edge_stats = np.array([float(mag.mean()), float(mag.std()), float(gray.mean()), float(gray.std())])

    vec = np.concatenate([hist_h, hist_s, hist_v, edge_stats]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm
    return [round(float(x), 6) for x in vec]

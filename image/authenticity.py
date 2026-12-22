"""Experimental image authenticity screening (separate from species detection).

Because no dedicated forensic AI-image detection model is bundled in this
lightweight CPU build, this module explicitly reports `EXPERIMENTAL` screening
and never claims forensic certainty or invents authenticity probabilities.

Rules enforced:
- Night / infrared / monochrome wildlife images are NEVER auto-rejected.
- Obvious flat-color cartoons / illustrations may be flagged for manual review.
- Uncertain cases are marked for manual review rather than discarded.
"""

from __future__ import annotations

from io import BytesIO
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image

from core.contracts import AuthenticityAssessment, AuthenticityCategory, ImageQualityReport

AI_SOFTWARE_MARKERS = (
    "midjourney",
    "stable diffusion",
    "dall-e",
    "dalle",
    "comfyui",
    "automatic1111",
    "firefly",
    "imagen",
    "leonardo",
    "novelai",
    "ai generated",
)


def screen_image_authenticity(
    image_bytes: bytes,
    bgr: np.ndarray,
    quality: ImageQualityReport,
) -> AuthenticityAssessment:
    signals: Dict[str, Any] = {
        "has_exif": False,
        "software_tag": None,
        "ai_metadata_marker": False,
        "color_entropy": 0.0,
        "high_saturation_ratio": 0.0,
        "flat_region_ratio": 0.0,
        "is_ir_or_night": quality.is_grayscale_or_ir_like or quality.is_dark,
    }

    # 1. Inspect metadata markers if present (metadata can be stripped or spoofed!)
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            exif = img.getexif()
            if exif and len(exif) > 0:
                signals["has_exif"] = True
            info_text_parts = []
            for k, v in (img.info or {}).items():
                if isinstance(v, (str, bytes)):
                    txt = v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else v
                    if len(txt) < 2000:
                        info_text_parts.append(f"{k}:{txt}")
            if exif:
                for tag_val in exif.values():
                    if isinstance(tag_val, str) and len(tag_val) < 500:
                        info_text_parts.append(tag_val)
            combined = " ".join(info_text_parts).lower()
            for marker in AI_SOFTWARE_MARKERS:
                if marker in combined:
                    signals["ai_metadata_marker"] = True
                    signals["software_tag"] = marker
                    break
    except Exception:
        pass

    # 2. Lightweight visual cue checks (heuristic only, never forensic certainty)
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    high_sat_ratio = float(np.mean(sat > 200))
    signals["high_saturation_ratio"] = round(high_sat_ratio, 4)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-8)
    entropy = float(-np.sum(hist[hist > 0] * np.log2(hist[hist > 0])))
    signals["color_entropy"] = round(entropy, 3)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    flat_ratio = float(np.mean(grad_mag < 3.0))
    signals["flat_region_ratio"] = round(flat_ratio, 4)

    # 3. Decision logic — conservative and honest
    if signals["ai_metadata_marker"]:
        return AuthenticityAssessment(
            status=AuthenticityCategory.POSSIBLY_AI.value,
            screening_mode="EXPERIMENTAL",
            reason=(
                f"Embedded image metadata contains a generative-AI marker ('{signals['software_tag']}'). "
                "Do not count as a verified wild observation without provenance confirmation."
            ),
            signals=signals,
            should_count_as_verified_observation=False,
            requires_manual_review=True,
        )

    # Never flag night/IR/grayscale camera-trap images as illustrations
    if signals["is_ir_or_night"]:
        return AuthenticityAssessment(
            status=AuthenticityCategory.UNCERTAIN.value,
            screening_mode="EXPERIMENTAL",
            reason=(
                "Image appears dark, night-captured, or infrared/monochrome. "
                "Not auto-rejected; no dedicated forensic AI-detector is installed."
            ),
            signals=signals,
            should_count_as_verified_observation=True,
            requires_manual_review=False,
        )

    # Very strong flat-shading + high saturation suggests cartoon/illustration/3D render
    if flat_ratio > 0.72 and high_sat_ratio > 0.25:
        return AuthenticityAssessment(
            status=AuthenticityCategory.ILLUSTRATION.value,
            screening_mode="EXPERIMENTAL",
            reason=(
                "Large flat-shaded regions combined with very high color saturation "
                "resemble an illustration, cartoon, or render. Send for manual review "
                "before counting as a real wildlife observation."
            ),
            signals=signals,
            should_count_as_verified_observation=False,
            requires_manual_review=True,
        )

    return AuthenticityAssessment(
        status=AuthenticityCategory.EXPERIMENTAL.value,
        screening_mode="EXPERIMENTAL",
        reason=(
            "No embedded generative-AI markers or strong cartoon cues detected. "
            "Because no dedicated forensic deepfake model is installed in this CPU build, "
            "authenticity is NOT forensically verified."
        ),
        signals=signals,
        should_count_as_verified_observation=True,
        requires_manual_review=False,
    )

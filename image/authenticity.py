"""Media Authenticity Gate (runs BEFORE wildlife identification; separate from species ID).

Required classifications:
  - REAL_PHOTOGRAPH_LIKELY
  - AI_GENERATED_POSSIBLE
  - CARTOON_OR_ILLUSTRATION
  - HEAVILY_MANIPULATED_POSSIBLE
  - UNCERTAIN

Important scientific honesty rules:
  - Never claims forensic proof of authenticity from metadata or heuristics alone.
  - Night, infrared, and monochrome camera-trap images are NEVER auto-rejected as cartoons.
  - CARTOON_OR_ILLUSTRATION images are rejected from the wildlife observation pipeline.
  - AI_GENERATED_POSSIBLE images are flagged and never counted as verified wild observations.
"""

from __future__ import annotations

from io import BytesIO
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image

from core.contracts import AuthenticityAssessment, ImageQualityReport

CARTOON_REJECTION_MESSAGE = (
    "Cartoon or illustrated images are not accepted as wildlife observations."
)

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
    "ai-generated",
    "synthetic",
)

EDITOR_SOFTWARE_MARKERS = (
    "photoshop",
    "gimp",
    "lightroom",
    "snapseed",
    "picsart",
    "canva",
)


def screen_image_authenticity(
    image_bytes: bytes,
    bgr: np.ndarray,
    quality: ImageQualityReport,
) -> AuthenticityAssessment:
    signals: Dict[str, Any] = {
        "has_exif": False,
        "has_camera_make_model": False,
        "software_tag": None,
        "ai_metadata_marker": False,
        "heavy_edit_marker": False,
        "color_entropy": 0.0,
        "high_saturation_ratio": 0.0,
        "flat_region_ratio": 0.0,
        "edge_density": 0.0,
        "unique_quantized_colors": 0,
        "is_ir_or_night": quality.is_grayscale_or_ir_like or quality.is_dark,
    }

    # 1. Provenance / metadata inspection (never forensic certainty — metadata can be stripped/spoofed)
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            exif = img.getexif()
            if exif and len(exif) > 0:
                signals["has_exif"] = True
                # EXIF tags 271 (Make), 272 (Model)
                if 271 in exif or 272 in exif:
                    signals["has_camera_make_model"] = True
            info_parts = []
            for k, v in (img.info or {}).items():
                if isinstance(v, (str, bytes)):
                    txt = v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else v
                    if len(txt) < 2000:
                        info_parts.append(f"{k}:{txt}")
            if exif:
                for val in exif.values():
                    if isinstance(val, str) and len(val) < 500:
                        info_parts.append(val)
            combined = " ".join(info_parts).lower()
            for m in AI_SOFTWARE_MARKERS:
                if m in combined:
                    signals["ai_metadata_marker"] = True
                    signals["software_tag"] = m
                    break
            if not signals["ai_metadata_marker"]:
                for m in EDITOR_SOFTWARE_MARKERS:
                    if m in combined:
                        signals["heavy_edit_marker"] = True
                        signals["software_tag"] = m
                        break
    except Exception:
        pass

    # 2. Visual texture & palette cues (heuristic only, never forensic certainty)
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    high_sat_ratio = float(np.mean(sat > 195))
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

    edges = cv2.Canny(gray, 80, 160)
    edge_density = float(np.mean(edges > 0))
    signals["edge_density"] = round(edge_density, 4)

    # Palette compactness (cartoons/illustrations use far fewer distinct color bins)
    quant = (small // 32).reshape(-1, 3)
    uniq_colors = int(len(np.unique(quant, axis=0)))
    signals["unique_quantized_colors"] = uniq_colors

    # 3. Decision logic (strictly separated from species recognition)
    if signals["ai_metadata_marker"]:
        return AuthenticityAssessment(
            status="AI_GENERATED_POSSIBLE",
            screening_mode="METADATA_AND_HEURISTIC",
            reason=(
                f"Embedded metadata contains a generative-AI marker ('{signals['software_tag']}'). "
                "Do NOT count this image as a verified real-world wildlife observation."
            ),
            signals=signals,
            should_count_as_verified_observation=False,
            requires_manual_review=True,
        )

    # Protect night, infrared, and monochrome camera-trap images from cartoon false-positives
    if signals["is_ir_or_night"]:
        return AuthenticityAssessment(
            status="UNCERTAIN",
            screening_mode="METADATA_AND_HEURISTIC",
            reason=(
                "Image appears dark, night-captured, or infrared/monochrome. Not rejected; "
                "visual authenticity cannot be verified forensically without provenance."
            ),
            signals=signals,
            should_count_as_verified_observation=True,
            requires_manual_review=False,
        )

    # Strong cartoon / flat-illustration cues (flat shading + limited palette or bold saturation)
    is_cartoon = (
        (flat_ratio > 0.68 and high_sat_ratio > 0.22)
        or (flat_ratio > 0.75 and uniq_colors < 24 and high_sat_ratio > 0.12)
        or (uniq_colors < 18 and flat_ratio > 0.80)
    )
    if is_cartoon:
        return AuthenticityAssessment(
            status="CARTOON_OR_ILLUSTRATION",
            screening_mode="METADATA_AND_HEURISTIC",
            reason=(
                f"{CARTOON_REJECTION_MESSAGE} "
                f"(Visual cues: flat_region_ratio={flat_ratio:.2f}, high_saturation={high_sat_ratio:.2f}, "
                f"quantized_color_bins={uniq_colors}.)"
            ),
            signals=signals,
            should_count_as_verified_observation=False,
            requires_manual_review=True,
        )

    if signals["heavy_edit_marker"]:
        return AuthenticityAssessment(
            status="HEAVILY_MANIPULATED_POSSIBLE",
            screening_mode="METADATA_AND_HEURISTIC",
            reason=(
                f"Embedded metadata indicates post-processing/editing software ('{signals['software_tag']}'). "
                "Manual review recommended before treating as unedited field evidence."
            ),
            signals=signals,
            should_count_as_verified_observation=False,
            requires_manual_review=True,
        )

    if signals["has_camera_make_model"] and entropy >= 4.0 and flat_ratio < 0.60:
        return AuthenticityAssessment(
            status="REAL_PHOTOGRAPH_LIKELY",
            screening_mode="METADATA_AND_HEURISTIC",
            reason=(
                "Camera EXIF Make/Model metadata and natural texture/tonal entropy are consistent with "
                "a photograph. This is NOT forensic proof of authenticity."
            ),
            signals=signals,
            should_count_as_verified_observation=True,
            requires_manual_review=False,
        )

    if entropy >= 4.5 and flat_ratio < 0.55 and uniq_colors >= 40:
        return AuthenticityAssessment(
            status="REAL_PHOTOGRAPH_LIKELY",
            screening_mode="METADATA_AND_HEURISTIC",
            reason=(
                "Natural tonal entropy and rich photographic texture observed with no generative-AI "
                "or cartoon markers. Note: metadata is absent, so this is NOT forensic proof."
            ),
            signals=signals,
            should_count_as_verified_observation=True,
            requires_manual_review=False,
        )

    return AuthenticityAssessment(
        status="UNCERTAIN",
        screening_mode="METADATA_AND_HEURISTIC",
        reason=(
            "Available metadata and visual cues are insufficient to determine authenticity. "
            "No forensic deepfake detector is bundled in this CPU build."
        ),
        signals=signals,
        should_count_as_verified_observation=True,
        requires_manual_review=False,
    )

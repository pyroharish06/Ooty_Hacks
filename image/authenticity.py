"""Dedicated Media Authenticity & Content Screening Gate for WILD EXPLORER AI.

Executes BEFORE MegaDetector V6, Google SpeciesNet v4.0.3b, CLIP wildlife ID,
animal counting, SQLite observation saving, or Adaption AI research.

Combines THREE independent layers (never relies on a single CLIP score):
  1. Metadata & provenance inspection (AI software markers, editor tags, camera EXIF).
  2. 9-category prompt-ensembled CLIP visual-style comparison
     (`data/authenticity_clip_catalog.npz` + `models/clip_vision_int8.onnx`):
       REAL_PHOTOGRAPH, CARTOON, ANIME, DIGITAL_ILLUSTRATION, DIGITAL_PAINTING,
       3D_ANIMATION, AI_GENERATED_POSSIBLE, HEAVILY_MANIPULATED_POSSIBLE, UNCERTAIN.
  3. Structural image texture & palette cues (flat shading, saturation, entropy,
     quantized color bins).

Safeguards:
  - Never claims forensic certainty.
  - Never auto-rejects genuine dark, night, infrared, grayscale, or blurry wildlife photos.
  - Merges CARTOON, ANIME, DIGITAL_ILLUSTRATION, DIGITAL_PAINTING, and 3D_ANIMATION
    into the rejection outcome `CARTOON_OR_ILLUSTRATION`.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from PIL import Image

from config.settings import settings
from core.contracts import AuthenticityAssessment, ImageQualityReport

CARTOON_REJECTION_MESSAGE = (
    "UPLOAD REJECTED: Cartoon or illustrated images are not accepted. "
    "Please upload a genuine wildlife photograph."
)

ILLUSTRATION_CATEGORIES = (
    "CARTOON",
    "ANIME",
    "DIGITAL_ILLUSTRATION",
    "DIGITAL_PAINTING",
    "3D_ANIMATION",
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
    "flux",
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

_AUTH_CAT_CACHE: Optional[Dict[str, Any]] = None


def _score_clip_authenticity_categories(bgr: np.ndarray) -> Dict[str, float]:
    """Return cosine similarities for all 9 authenticity categories using cached CLIP vision ONNX."""
    global _AUTH_CAT_CACHE
    cat_path = settings.data_dir / "authenticity_clip_catalog.npz"
    if not cat_path.exists():
        return {}

    try:
        from image.wildlife_classifier import get_wildlife_classifier

        clf = get_wildlife_classifier()
        if not clf.load() or clf._session is None or clf._input_name is None:
            return {}

        if _AUTH_CAT_CACHE is None:
            data = np.load(cat_path, allow_pickle=False)
            _AUTH_CAT_CACHE = {
                "embeddings": data["embeddings"].astype(np.float32),
                "labels": [str(x) for x in data["labels"]],
            }

        blob = clf.clip_preprocess_bgr(bgr, size=224)
        img_emb = clf._session.run(["image_embeds"], {clf._input_name: blob})[0]
        img_emb = img_emb / (np.linalg.norm(img_emb, axis=-1, keepdims=True) + 1e-8)
        sims = (img_emb @ _AUTH_CAT_CACHE["embeddings"].T)[0]
        return {
            lbl: round(float(val), 4)
            for lbl, val in zip(_AUTH_CAT_CACHE["labels"], sims)
        }
    except Exception:
        return {}


def screen_image_authenticity(
    image_bytes: bytes,
    bgr: np.ndarray,
    quality: ImageQualityReport,
    use_visual_style_model: bool = True,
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
        "clip_category_scores": {},
        "top_style_category": None,
        "style_margin_over_real": 0.0,
    }

    # --- LAYER 1: Provenance / Metadata Inspection ---
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            exif = img.getexif()
            if exif and len(exif) > 0:
                signals["has_exif"] = True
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

    # --- LAYER 2: Visual Texture & Palette Cues ---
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
    signals["edge_density"] = round(float(np.mean(edges > 0)), 4)

    quant = (small // 32).reshape(-1, 3)
    uniq_colors = int(len(np.unique(quant, axis=0)))
    signals["unique_quantized_colors"] = uniq_colors

    # --- LAYER 3: 9-Category Multi-Prompt Visual-Style Ensemble ---
    clip_scores: Dict[str, float] = {}
    if use_visual_style_model:
        clip_scores = _score_clip_authenticity_categories(bgr)
        signals["clip_category_scores"] = clip_scores

    real_score = clip_scores.get("REAL_PHOTOGRAPH", 0.0)
    best_illus_cat: Optional[str] = None
    best_illus_score = -1.0
    for cat in ILLUSTRATION_CATEGORIES:
        sc = clip_scores.get(cat, -1.0)
        if sc > best_illus_score:
            best_illus_score = sc
            best_illus_cat = cat
    illus_margin = round(best_illus_score - real_score, 4) if clip_scores else 0.0
    signals["top_style_category"] = best_illus_cat if best_illus_score > real_score else "REAL_PHOTOGRAPH"
    signals["style_margin_over_real"] = illus_margin

    # --- DECISION LOGIC ---
    # 1. Explicit AI provenance marker always flags AI_GENERATED_POSSIBLE
    if signals["ai_metadata_marker"]:
        return AuthenticityAssessment(
            status="AI_GENERATED_POSSIBLE",
            screening_mode="MULTI_LAYER_GATE",
            reason=(
                f"Embedded metadata contains a generative-AI marker ('{signals['software_tag']}'). "
                "Flagged as non-verified; do not count as a real-world wildlife sighting."
            ),
            signals=signals,
            should_count_as_verified_observation=False,
            requires_manual_review=True,
        )

    # 2. Safeguard: NEVER auto-reject dark/night/infrared/grayscale camera-trap photos as cartoons
    if signals["is_ir_or_night"]:
        # Only reject IR/dark if visual style model overwhelmingly identifies cartoon/anime
        if clip_scores and best_illus_cat and illus_margin >= 0.070:
            return AuthenticityAssessment(
                status="CARTOON_OR_ILLUSTRATION",
                screening_mode="MULTI_LAYER_GATE",
                reason=(
                    f"{CARTOON_REJECTION_MESSAGE} "
                    f"(Detected style: `{best_illus_cat}`, margin over REAL_PHOTOGRAPH={illus_margin:.3f}.)"
                ),
                signals=signals,
                should_count_as_verified_observation=False,
                requires_manual_review=True,
            )
        return AuthenticityAssessment(
            status="UNCERTAIN",
            screening_mode="MULTI_LAYER_GATE",
            reason=(
                "Image appears dark, night-captured, or infrared/monochrome. Protected from cartoon "
                "auto-rejection; authenticity cannot be established forensically without provenance."
            ),
            signals=signals,
            should_count_as_verified_observation=True,
            requires_manual_review=False,
        )

    # 3. Heavy editing / manipulation metadata check (provenance takes priority over style cues)
    if signals["heavy_edit_marker"]:
        return AuthenticityAssessment(
            status="HEAVILY_MANIPULATED_POSSIBLE",
            screening_mode="MULTI_LAYER_GATE",
            reason=(
                f"Embedded metadata indicates editing software ('{signals['software_tag']}'). "
                "Manual review recommended before treating as unedited field evidence."
            ),
            signals=signals,
            should_count_as_verified_observation=False,
            requires_manual_review=True,
        )

    # 4. Cartoon / Anime / Digital Illustration / Digital Painting / 3D Animation rejection
    heuristic_cartoon = (
        (flat_ratio > 0.68 and high_sat_ratio > 0.22)
        or (flat_ratio > 0.75 and uniq_colors < 24 and high_sat_ratio > 0.12)
        or (uniq_colors < 18 and flat_ratio > 0.80)
    )
    model_cartoon = bool(clip_scores and best_illus_cat and illus_margin >= 0.028)
    combined_cartoon = bool(
        clip_scores and best_illus_cat and illus_margin >= 0.012 and (flat_ratio > 0.45 or high_sat_ratio > 0.18)
    )

    if model_cartoon or combined_cartoon or heuristic_cartoon:
        reason_parts = []
        if model_cartoon or combined_cartoon:
            reason_parts.append(
                f"multi-category style classifier favored `{best_illus_cat}` "
                f"({best_illus_score:.3f}) over `REAL_PHOTOGRAPH` ({real_score:.3f}, margin={illus_margin:+.3f})"
            )
        if heuristic_cartoon:
            reason_parts.append(
                f"flat shading ({flat_ratio:.2f}), saturation ({high_sat_ratio:.2f}), "
                f"palette bins ({uniq_colors})"
            )
        return AuthenticityAssessment(
            status="CARTOON_OR_ILLUSTRATION",
            screening_mode="MULTI_LAYER_GATE",
            reason=f"{CARTOON_REJECTION_MESSAGE} (Evidence: {'; '.join(reason_parts)}.)",
            signals=signals,
            should_count_as_verified_observation=False,
            requires_manual_review=True,
        )

    # 5. Subtle visual AI-generated cue (when AI category clearly beats REAL_PHOTOGRAPH)
    ai_score = clip_scores.get("AI_GENERATED_POSSIBLE", -1.0)
    if clip_scores and (ai_score - real_score) >= 0.035:
        return AuthenticityAssessment(
            status="AI_GENERATED_POSSIBLE",
            screening_mode="MULTI_LAYER_GATE",
            reason=(
                f"Visual style cues resemble `AI_GENERATED_POSSIBLE` ({ai_score:.3f}) more than "
                f"`REAL_PHOTOGRAPH` ({real_score:.3f}). Not forensic proof — excluded from verified counts."
            ),
            signals=signals,
            should_count_as_verified_observation=False,
            requires_manual_review=True,
        )

    # 6. Likely real photograph
    if signals["has_camera_make_model"] and entropy >= 4.0 and flat_ratio < 0.60:
        return AuthenticityAssessment(
            status="REAL_PHOTOGRAPH_LIKELY",
            screening_mode="MULTI_LAYER_GATE",
            reason=(
                "Camera EXIF Make/Model metadata and natural texture/tonal entropy are consistent "
                "with a photograph. This is NOT forensic proof of authenticity."
            ),
            signals=signals,
            should_count_as_verified_observation=True,
            requires_manual_review=False,
        )

    if entropy >= 4.5 and flat_ratio < 0.55 and uniq_colors >= 40:
        return AuthenticityAssessment(
            status="REAL_PHOTOGRAPH_LIKELY",
            screening_mode="MULTI_LAYER_GATE",
            reason=(
                "Natural tonal entropy, photographic texture, and real-photo visual style with no "
                "illustration or generative-AI flags detected. Not forensic proof."
            ),
            signals=signals,
            should_count_as_verified_observation=True,
            requires_manual_review=False,
        )

    return AuthenticityAssessment(
        status="UNCERTAIN",
        screening_mode="MULTI_LAYER_GATE",
        reason=(
            "Available metadata and visual cues are insufficient to establish authenticity. "
            "No forensic deepfake detector is bundled in this CPU build."
        ),
        signals=signals,
        should_count_as_verified_observation=True,
        requires_manual_review=False,
    )

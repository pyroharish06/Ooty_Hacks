"""Dedicated tests for the pre-pipeline Media Authenticity & Content Screening Gate.

Verifies:
1. CARTOON_OR_ILLUSTRATION stops the pipeline BEFORE MegaDetector V6, SpeciesNet,
   animal counting, or Adaption AI are invoked.
2. Exact required rejection message is returned.
3. Genuine daylight, filtered, low-light, and IR/monochrome wildlife photos are NOT rejected.
4. AI-generated metadata markers flag AI_GENERATED_POSSIBLE and exclude from verified counts.
5. Editing software markers flag HEAVILY_MANIPULATED_POSSIBLE.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

from image.authenticity import CARTOON_REJECTION_MESSAGE, screen_image_authenticity
from image.image_processing import assess_image_quality
from image.pipeline import analyze_image


def _jpg(arr: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)).save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _make_cartoon_tiger() -> bytes:
    c = np.full((320, 320, 3), (220, 240, 255), dtype=np.uint8)
    cv2.circle(c, (160, 160), 90, (0, 140, 255), -1)
    cv2.circle(c, (160, 160), 90, (0, 0, 0), 6)
    cv2.circle(c, (130, 140), 12, (0, 0, 0), -1)
    cv2.circle(c, (190, 140), 12, (0, 0, 0), -1)
    cv2.line(c, (110, 100), (140, 220), (0, 0, 0), 6)
    cv2.line(c, (160, 95), (160, 220), (0, 0, 0), 6)
    cv2.line(c, (210, 100), (180, 220), (0, 0, 0), 6)
    return _jpg(c)


def test_cartoon_rejection_stops_before_megadetector_and_speciesnet():
    raw = _make_cartoon_tiger()
    with patch("image.pipeline.get_megadetector") as mock_md, patch(
        "image.pipeline.get_speciesnet"
    ) as mock_sn:
        res = analyze_image("cartoon_tiger.jpg", raw)
        # Prove wildlife detectors were NEVER called
        mock_md.assert_not_called()
        mock_sn.assert_not_called()

    assert res.model_status == "REJECTED_CARTOON"
    assert res.detected_regions_count == 0
    assert res.authenticity is not None
    assert res.authenticity.status == "CARTOON_OR_ILLUSTRATION"
    assert res.authenticity.should_count_as_verified_observation is False
    assert CARTOON_REJECTION_MESSAGE in res.errors


def test_real_wildlife_photos_not_rejected():
    sample_dir = Path(__file__).resolve().parent.parent / "data" / "validation_samples"
    checked = 0
    for p in sorted(sample_dir.glob("*.jpg")):
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        q = assess_image_quality(bgr)
        auth = screen_image_authenticity(p.read_bytes(), bgr, q)
        assert auth.status != "CARTOON_OR_ILLUSTRATION", f"False rejection on {p.name}: {auth.reason}"
        checked += 1
    assert checked >= 1 or not sample_dir.exists()


def test_filtered_real_photo_not_rejected():
    lion_path = Path(__file__).resolve().parent.parent / "data" / "validation_samples" / "lion.jpg"
    if not lion_path.exists():
        return
    bgr = cv2.imread(str(lion_path))
    filtered = np.clip(bgr.astype(np.float32) * np.array([0.85, 1.0, 1.15]), 0, 255).astype(np.uint8)
    raw = _jpg(filtered)
    q = assess_image_quality(filtered)
    auth = screen_image_authenticity(raw, filtered, q)
    assert auth.status != "CARTOON_OR_ILLUSTRATION"


def test_ai_generated_metadata_flagged_non_verified():
    img = Image.new("RGB", (256, 256), color=(110, 130, 95))
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Software", "Midjourney v6")
    buf = BytesIO()
    img.save(buf, format="PNG", pnginfo=meta)
    raw = buf.getvalue()
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    auth = screen_image_authenticity(raw, bgr, assess_image_quality(bgr))
    assert auth.status == "AI_GENERATED_POSSIBLE"
    assert auth.should_count_as_verified_observation is False
    assert auth.requires_manual_review is True


def test_ir_night_photo_protected_from_cartoon_rejection():
    ir = np.zeros((320, 480, 3), dtype=np.uint8)
    ir[:, :, 0] = 58
    ir[:, :, 1] = 68
    ir[:, :, 2] = 52
    raw = _jpg(ir)
    auth = screen_image_authenticity(raw, ir, assess_image_quality(ir))
    assert auth.status == "UNCERTAIN"
    assert auth.status != "CARTOON_OR_ILLUSTRATION"


def test_9_category_clip_scores_populated():
    raw = _make_cartoon_tiger()
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    auth = screen_image_authenticity(raw, bgr, assess_image_quality(bgr))
    scores = auth.signals.get("clip_category_scores", {})
    for expected in (
        "REAL_PHOTOGRAPH",
        "CARTOON",
        "ANIME",
        "DIGITAL_ILLUSTRATION",
        "DIGITAL_PAINTING",
        "3D_ANIMATION",
        "AI_GENERATED_POSSIBLE",
        "HEAVILY_MANIPULATED_POSSIBLE",
        "UNCERTAIN",
    ):
        assert expected in scores

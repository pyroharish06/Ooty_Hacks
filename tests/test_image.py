"""Tests for image preprocessing, enhancement, authenticity screening, and real ONNX detection."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

from core.contracts import AuthenticityCategory, IdentificationStatus
from core.preprocessing import validate_upload
from image.animal_detection import get_detector
from image.authenticity import screen_image_authenticity
from image.image_processing import (
    assess_image_quality,
    enhance_image_conservatively,
    extract_visual_feature_vector,
    load_image_bgr,
)
from image.pipeline import analyze_image


def _make_jpeg_bytes(arr: np.ndarray) -> bytes:
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG")
    return buf.getvalue()


def test_image_upload_validation():
    ok, _ = validate_upload("photo.jpg", b"abc", (".jpg", ".jpeg", ".png", ".webp"))
    assert ok
    ok, msg = validate_upload("script.exe", b"abc", (".jpg", ".jpeg", ".png", ".webp"))
    assert not ok
    assert "Unsupported" in msg
    ok, msg = validate_upload("empty.png", b"", (".jpg", ".jpeg", ".png", ".webp"))
    assert not ok


def test_quality_and_conservative_enhancement_dark_image():
    dark = np.full((240, 320, 3), 25, dtype=np.uint8)
    quality = assess_image_quality(dark)
    assert quality.is_dark is True
    assert quality.is_grayscale_or_ir_like is True
    enhanced, applied = enhance_image_conservatively(dark, quality)
    assert len(applied) >= 1
    assert float(np.mean(enhanced)) > float(np.mean(dark))


def test_authenticity_never_rejects_ir_night_images():
    night = np.full((240, 320, 3), 30, dtype=np.uint8)
    img_bytes = _make_jpeg_bytes(night)
    bgr, _, _ = load_image_bgr(img_bytes)
    quality = assess_image_quality(bgr)
    auth = screen_image_authenticity(img_bytes, bgr, quality)
    assert auth.status == "UNCERTAIN"
    assert auth.should_count_as_verified_observation is True


def test_authenticity_flags_ai_metadata_marker():
    img = Image.new("RGB", (256, 256), color=(120, 150, 90))
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Software", "Stable Diffusion v1.5")
    buf = BytesIO()
    img.save(buf, format="PNG", pnginfo=meta)
    png_bytes = buf.getvalue()
    bgr, _, _ = load_image_bgr(png_bytes)
    quality = assess_image_quality(bgr)
    auth = screen_image_authenticity(png_bytes, bgr, quality)
    assert auth.status == "AI_GENERATED_POSSIBLE"
    assert auth.requires_manual_review is True
    assert auth.should_count_as_verified_observation is False


def test_authenticity_rejects_cartoon_before_wildlife_pipeline():
    from image.authenticity import CARTOON_REJECTION_MESSAGE

    # Flat saturated blocks mimicking a cartoon / vector illustration
    cartoon = np.zeros((320, 320, 3), dtype=np.uint8)
    cartoon[:, :160] = (0, 220, 255)   # bright yellow flat fill
    cartoon[:, 160:] = (255, 60, 20)   # bright blue flat fill
    cartoon[80:240, 80:240] = (20, 20, 250)  # bright red flat fill
    img_bytes = _make_jpeg_bytes(cartoon)
    res = analyze_image("cartoon_lion.jpg", img_bytes)
    assert res.authenticity is not None
    assert res.authenticity.status == "CARTOON_OR_ILLUSTRATION"
    assert res.model_status == "REJECTED_CARTOON"
    assert CARTOON_REJECTION_MESSAGE in res.errors


def test_feature_vector_normalized():
    img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    vec = extract_visual_feature_vector(img)
    assert len(vec) == 36
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-3


def test_real_onnx_detector_inference_runs():
    detector = get_detector()
    assert detector.load() is True, f"ONNX model should be loaded: {detector.status_message}"
    blank = np.full((480, 640, 3), 120, dtype=np.uint8)
    img_bytes = _make_jpeg_bytes(blank)
    res = analyze_image("blank_frame.jpg", img_bytes, conf_threshold=0.25)
    assert res.model_status == "READY"
    assert res.detected_regions_count == 0
    assert res.identification_status == IdentificationStatus.NO_ANIMAL_DETECTED.value
    assert res.authenticity is not None
    assert res.quality is not None


def test_green_tinted_ir_camera_trap_detected():
    # Simulate green-tinted night-vision camera trap frame (B=64, G=73, R=57)
    ir_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    ir_frame[:, :, 0] = 64
    ir_frame[:, :, 1] = 73
    ir_frame[:, :, 2] = 57
    quality = assess_image_quality(ir_frame)
    assert quality.is_grayscale_or_ir_like is True
    assert any("COCO" in w for w in quality.warnings)


def test_coco_quadruped_candidate_warns_about_missing_wild_classes():
    from core.contracts import AnimalDetection, BoundingBox
    from image.species_identification import identify_species_candidates

    det = AnimalDetection(1, 19, "cow", 0.51, BoundingBox(10, 10, 200, 180))
    cands, status = identify_species_candidates([det], "yolov8n.onnx")
    assert status == IdentificationStatus.UNKNOWN.value
    assert "Unidentified wildlife" in cands[0].common_name
    assert "lion" in cands[0].evidence.lower()


def test_clip_wildlife_classifier_runs():
    from image.wildlife_classifier import get_wildlife_classifier

    clf = get_wildlife_classifier()
    assert clf.load() is True, f"CLIP model should load: {clf.status_message}"
    sample = np.full((224, 224, 3), 100, dtype=np.uint8)
    cands = clf.rank_candidates(sample, top_k=5)
    assert len(cands) == 5
    assert all(c.score_type == "clip_cosine_similarity" for c in cands)
    assert all(c.is_calibrated_probability is False for c in cands)


def test_megadetector_v6_loads_and_runs():
    from image.megadetector import get_megadetector

    md = get_megadetector()
    assert md.load() is True, f"MDv6 should load: {md.status_message}"
    blank = np.full((480, 640, 3), 120, dtype=np.uint8)
    dets, non_anim = md.detect(blank, conf_threshold=0.25)
    assert dets == []
    assert non_anim == 0


def test_speciesnet_v403b_loads_and_rolls_up():
    from image.speciesnet_classifier import get_speciesnet

    sn = get_speciesnet()
    assert sn.load() is True, f"SpeciesNet should load: {sn.status_message}"
    assert len(sn._labels) == 2498
    blank = np.full((480, 480, 3), 120, dtype=np.uint8)
    out = sn.classify_with_rollup(blank, top_k=5)
    assert "candidates" in out
    assert "best_label" in out
    assert "non_wildlife_prob" in out

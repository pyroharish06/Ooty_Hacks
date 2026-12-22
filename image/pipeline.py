"""End-to-end photo analysis pipeline."""

from __future__ import annotations

from typing import Any, Dict, Optional

from config.settings import settings
from core.contracts import (
    IdentificationStatus,
    ImageAnalysisResult,
    utc_now_iso,
)
from core.preprocessing import (
    compute_sha256,
    generate_observation_id,
    save_upload_bytes,
    validate_upload,
)
from core.uncertainty import (
    build_image_uncertainty_explanation,
    default_verification_suggestions,
)
from image.animal_detection import MODEL_LICENSE_NOTE, get_detector
from image.authenticity import screen_image_authenticity
from image.image_processing import (
    assess_image_quality,
    draw_detections,
    enhance_image_conservatively,
    extract_visual_feature_vector,
    load_image_bgr,
    save_image_bgr,
)
from image.species_identification import identify_species_candidates


def analyze_image(
    file_name: str,
    image_bytes: bytes,
    conf_threshold: Optional[float] = None,
    iou_threshold: Optional[float] = None,
    apply_enhancement: bool = True,
    metadata: Optional[Dict[str, Any]] = None,
) -> ImageAnalysisResult:
    """Analyze an uploaded wildlife photograph using ONNX Runtime CPU inference."""
    obs_id = generate_observation_id("IMG")
    sha256 = compute_sha256(image_bytes)
    ts = utc_now_iso()
    meta = dict(metadata or {})

    ok, msg = validate_upload(file_name, image_bytes, settings.supported_image_ext)
    if not ok:
        return ImageAnalysisResult(
            observation_id=obs_id,
            file_name=file_name,
            file_sha256=sha256,
            timestamp_utc=ts,
            model_name="none",
            model_status="UNAVAILABLE",
            model_license=MODEL_LICENSE_NOTE,
            detected_regions_count=0,
            identification_status=IdentificationStatus.MODEL_UNAVAILABLE.value,
            errors=[msg],
            metadata=meta,
        )

    orig_path = save_upload_bytes(file_name, image_bytes, subdir="images")
    bgr, _, _ = load_image_bgr(image_bytes)
    quality = assess_image_quality(bgr)

    infer_bgr = bgr
    if apply_enhancement:
        infer_bgr, _ = enhance_image_conservatively(bgr, quality)

    detector = get_detector()
    loaded = detector.load()
    conf = settings.detection_conf_threshold if conf_threshold is None else float(conf_threshold)
    iou = settings.detection_iou_threshold if iou_threshold is None else float(iou_threshold)

    if not loaded:
        authenticity = screen_image_authenticity(image_bytes, bgr, quality)
        return ImageAnalysisResult(
            observation_id=obs_id,
            file_name=file_name,
            file_sha256=sha256,
            timestamp_utc=ts,
            model_name=detector.model_name,
            model_status="UNAVAILABLE",
            model_license=MODEL_LICENSE_NOTE,
            detected_regions_count=0,
            identification_status=IdentificationStatus.MODEL_UNAVAILABLE.value,
            uncertainty_explanation=f"Detector unavailable: {detector.status_message}",
            verification_suggestions=default_verification_suggestions(quality, 0),
            quality=quality,
            authenticity=authenticity,
            original_image_path=str(orig_path),
            metadata=meta,
            feature_vector=extract_visual_feature_vector(bgr),
            errors=[detector.status_message],
        )

    detections, non_animal_count = detector.detect(
        infer_bgr, conf_threshold=conf, iou_threshold=iou
    )

    annotated_bgr = draw_detections(
        bgr,
        detections,
        is_ir_or_dark=bool(quality.is_dark or quality.is_grayscale_or_ir_like),
    )
    ann_path = settings.uploads_dir / "annotated" / f"{obs_id}_annotated.jpg"
    save_image_bgr(annotated_bgr, ann_path)

    candidates, id_status = identify_species_candidates(detections, detector.model_name)

    # Zero-shot 88-taxon wildlife candidate ranking (covers lion, tiger, leopard, deer,
    # reptiles, amphibians, insects, etc. that COCO YOLO cannot name)
    try:
        from image.wildlife_classifier import get_wildlife_classifier

        clf = get_wildlife_classifier()
        has_visual_content = quality.contrast_std >= 10.0
        if (detections or has_visual_content) and clf.load():
            if detections:
                d0 = detections[0]
                h, w = bgr.shape[:2]
                pad_x = max(8, int(0.06 * d0.box.width))
                pad_y = max(8, int(0.06 * d0.box.height))
                cx1 = max(0, int(d0.box.x1) - pad_x)
                cy1 = max(0, int(d0.box.y1) - pad_y)
                cx2 = min(w, int(d0.box.x2) + pad_x)
                cy2 = min(h, int(d0.box.y2) + pad_y)
                crop = infer_bgr[cy1:cy2, cx1:cx2] if (cx2 > cx1 and cy2 > cy1) else infer_bgr
            else:
                crop = infer_bgr
            clip_candidates = clf.rank_candidates(crop, top_k=5)
            if clip_candidates:
                if detections or (clip_candidates[0].raw_score or 0.0) >= 0.25:
                    candidates = clip_candidates + candidates
                    if id_status == IdentificationStatus.NO_ANIMAL_DETECTED.value:
                        id_status = IdentificationStatus.UNKNOWN.value
    except Exception:
        pass

    authenticity = screen_image_authenticity(image_bytes, bgr, quality)

    top_label = detections[0].label if detections else None
    top_score = detections[0].score if detections else None
    uncertainty_text = build_image_uncertainty_explanation(
        detected_count=len(detections),
        top_label=top_label,
        top_score=top_score,
        quality=quality,
        specialist_available=False,
    )
    suggestions = default_verification_suggestions(quality, len(detections))

    return ImageAnalysisResult(
        observation_id=obs_id,
        file_name=file_name,
        file_sha256=sha256,
        timestamp_utc=ts,
        model_name=detector.model_name,
        model_status="READY",
        model_license=MODEL_LICENSE_NOTE,
        detected_regions_count=len(detections),
        detections=detections,
        non_animal_detections_count=non_animal_count,
        species_candidates=candidates,
        identification_status=id_status,
        uncertainty_explanation=uncertainty_text,
        verification_suggestions=suggestions,
        quality=quality,
        authenticity=authenticity,
        annotated_image_path=str(ann_path),
        original_image_path=str(orig_path),
        metadata=meta,
        feature_vector=extract_visual_feature_vector(bgr),
        errors=[],
    )

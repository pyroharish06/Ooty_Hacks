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

    # Run detector on original first; on dark/low-contrast/IR frames, also test
    # conservative enhancement (gamma + CLAHE) and keep whichever gives stronger evidence.
    det_orig, non_orig = detector.detect(bgr, conf_threshold=conf, iou_threshold=iou)
    infer_bgr = bgr
    detections, non_animal_count = det_orig, non_orig
    meta["inference_source"] = "original"

    needs_lowlight_compare = apply_enhancement and (
        quality.is_dark or quality.contrast_std < 38.0 or quality.is_grayscale_or_ir_like
    )
    if needs_lowlight_compare:
        enh_bgr, applied = enhance_image_conservatively(bgr, quality)
        if applied:
            det_enh, non_enh = detector.detect(enh_bgr, conf_threshold=conf, iou_threshold=iou)
            score_orig = sum(d.score for d in det_orig)
            score_enh = sum(d.score for d in det_enh)
            if score_enh > score_orig + 0.05:
                infer_bgr = enh_bgr
                detections, non_animal_count = det_enh, non_enh
                meta["inference_source"] = "enhanced (gamma/CLAHE outperformed original)"
            else:
                meta["inference_source"] = "original (retained over enhanced)"
                quality.warnings.append(
                    f"Compared original vs. enhanced inference (orig={score_orig:.2f}, enh={score_enh:.2f}); "
                    "retained original to avoid unnecessary amplification."
                )

    if quality.brightness_mean < 18.0:
        quality.warnings.append(
            f"Extremely dark frame (mean brightness={quality.brightness_mean:.1f}/255). "
            "Visual detail may be too limited for reliable species identification."
        )

    candidates, id_status = identify_species_candidates(detections, detector.model_name)
    display_labels: dict[int, str] = {}

    def _is_consensus(coco_label: str, clip_name: str, clip_group: str) -> bool:
        cl = coco_label.lower()
        cn = clip_name.lower()
        cg = clip_group.lower()
        if cl == cn or cl in cn:
            return True
        if cl == "bird" and "bird" in cg:
            return True
        if cl == "cat" and any(k in cn for k in ("cat", "lion", "tiger", "leopard", "jaguar", "cheetah", "cougar", "lynx")):
            return True
        if cl == "dog" and any(k in cn for k in ("dog", "wolf", "fox", "jackal", "dhole", "hyena")):
            return True
        return False

    distinctive_coco = {"elephant", "zebra", "giraffe", "bear", "bird"}

    # Zero-shot 88-taxon wildlife candidate ranking (covers lion, tiger, leopard, deer,
    # reptiles, amphibians, insects, etc. that COCO YOLO cannot name)
    try:
        from image.wildlife_classifier import get_wildlife_classifier

        clf = get_wildlife_classifier()
        has_visual_content = quality.contrast_std >= 10.0
        if (detections or has_visual_content) and clf.load():
            if detections:
                h, w = bgr.shape[:2]
                all_top_clip = []
                for idx, det in enumerate(detections[:6]):
                    pad_x = max(8, int(0.06 * det.box.width))
                    pad_y = max(8, int(0.06 * det.box.height))
                    cx1 = max(0, int(det.box.x1) - pad_x)
                    cy1 = max(0, int(det.box.y1) - pad_y)
                    cx2 = min(w, int(det.box.x2) + pad_x)
                    cy2 = min(h, int(det.box.y2) + pad_y)
                    crop = infer_bgr[cy1:cy2, cx1:cx2] if (cx2 > cx1 and cy2 > cy1) else infer_bgr
                    region_cands = clf.rank_candidates(crop, top_k=5)
                    if region_cands:
                        top_c = region_cands[0]
                        second_sim = region_cands[1].raw_score if len(region_cands) > 1 and region_cands[1].raw_score is not None else 0.0
                        top_sim = top_c.raw_score if top_c.raw_score is not None else 0.0
                        margin = top_sim - second_sim
                        agreed = _is_consensus(det.label, top_c.common_name, top_c.taxonomic_rank)

                        if agreed and top_sim >= 0.23 and (margin >= 0.015 or det.score >= 0.70):
                            display_labels[det.region_id] = top_c.common_name
                            det.notes = (
                                f"Confirmed consensus: {top_c.common_name} "
                                f"(YOLO='{det.label}' {det.score:.2f} + CLIP sim={top_sim:.3f}, margin={margin:.3f}). "
                                "Not a guaranteed unique individual."
                            )
                            if idx == 0:
                                id_status = f"{top_c.common_name.upper()} (PROVISIONAL)"
                        elif top_sim >= 0.26 and margin >= 0.020:
                            display_labels[det.region_id] = f"{top_c.common_name}?"
                            det.notes = (
                                f"Provisional CLIP candidate: {top_c.common_name} "
                                f"(cosine_sim={top_sim:.3f}, margin={margin:.3f}, raw COCO='{det.label}'). "
                                "Not a calibrated probability or guaranteed unique individual."
                            )
                            if idx == 0:
                                id_status = f"{top_c.common_name.upper()} (PROVISIONAL)"
                        elif det.label in distinctive_coco and det.score >= 0.75:
                            pretty = det.label.title()
                            display_labels[det.region_id] = pretty
                            det.notes = (
                                f"High-confidence detector label: {pretty} "
                                f"(YOLO='{det.label}' {det.score:.2f}; CLIP top='{top_c.common_name}' {top_sim:.3f})."
                            )
                            if idx == 0:
                                id_status = f"{pretty.upper()} (PROVISIONAL)"
                        else:
                            display_labels[det.region_id] = "UNKNOWN WILDLIFE"
                            det.notes = (
                                f"Abstained: CLIP top candidates are ambiguous "
                                f"(top='{top_c.common_name}' {top_sim:.3f}, margin={margin:.3f}; "
                                f"raw COCO='{det.label}'). Not forcing an unreliable label."
                            )
                        if idx == 0:
                            all_top_clip = region_cands
                if all_top_clip:
                    candidates = all_top_clip + candidates
            else:
                clip_candidates = clf.rank_candidates(infer_bgr, top_k=5)
                if clip_candidates:
                    top_sim = clip_candidates[0].raw_score or 0.0
                    second_sim = clip_candidates[1].raw_score if len(clip_candidates) > 1 and clip_candidates[1].raw_score is not None else 0.0
                    margin = top_sim - second_sim
                    if top_sim >= 0.25:
                        candidates = clip_candidates + candidates
                        if top_sim >= 0.27 and margin >= 0.025:
                            id_status = f"{clip_candidates[0].common_name.upper()} (PROVISIONAL)"
                        elif id_status == IdentificationStatus.NO_ANIMAL_DETECTED.value:
                            id_status = IdentificationStatus.UNKNOWN.value
    except Exception:
        pass

    annotated_bgr = draw_detections(
        bgr,
        detections,
        is_ir_or_dark=bool(quality.is_dark or quality.is_grayscale_or_ir_like),
        display_labels=display_labels,
    )
    ann_path = settings.uploads_dir / "annotated" / f"{obs_id}_annotated.jpg"
    save_image_bgr(annotated_bgr, ann_path)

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

"""Stage A -> Stage B -> Stage C wildlife photo analysis pipeline for WILD EXPLORER AI.

- Stage A (Detection): Microsoft MegaDetector V6 (`MDV6-yolov10-e` ONNX) detects
  every visible animal region independently (`animal`, `person`, `vehicle`).
  Falls back to `yolov8n.onnx` only if MDv6 is unavailable.
  On dark/low-contrast/IR frames, compares original vs. conservatively enhanced
  (`gamma + CLAHE`) detections and keeps whichever yields stronger evidence.

- Stage B (Species Classification): Google SpeciesNet v4.0.3b ONNX (2,498 global
  wildlife taxa, calibrated softmax probabilities, full scientific taxonomy) runs
  independently on EACH detected animal crop (with safe padding).
  88-taxon CLIP ViT-B/32 INT8 serves as a complementary second opinion for
  macro/non-camera-trap taxa (e.g., frogs, snakes, butterflies) when SpeciesNet
  returns blank or low confidence.

- Stage C (Evidence-Based Result): Taxonomic hierarchy roll-up, species-wise
  counts, separate detection vs. species confidence, saved unknown crops for
  expert verification, and honest abstention when evidence is insufficient.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config.settings import settings
from core.contracts import (
    AnimalDetection,
    IdentificationStatus,
    ImageAnalysisResult,
    SpeciesCandidate,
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
from image.animal_detection import MODEL_LICENSE_NOTE as YOLO_LICENSE_NOTE, get_detector as get_yolo_detector
from image.authenticity import screen_image_authenticity
from image.image_processing import (
    assess_image_quality,
    detect_thermal_or_haze_conditions,
    draw_detections,
    enhance_image_conservatively,
    extract_visual_feature_vector,
    load_image_bgr,
    save_image_bgr,
)
from image.megadetector import MDV6_LICENSE_NOTE, get_megadetector
from image.speciesnet_classifier import SPECIESNET_LICENSE_NOTE, get_speciesnet


def _determine_lighting_condition(bgr: np.ndarray, quality) -> str:
    tags = detect_thermal_or_haze_conditions(bgr, quality)
    return ", ".join(tags)


def _crop_with_padding(bgr: np.ndarray, det: AnimalDetection, pad_frac: float = 0.12) -> np.ndarray:
    h, w = bgr.shape[:2]
    px = max(10, int(det.box.width * pad_frac))
    py = max(10, int(det.box.height * pad_frac))
    x1 = max(0, int(det.box.x1) - px)
    y1 = max(0, int(det.box.y1) - py)
    x2 = min(w, int(det.box.x2) + px)
    y2 = min(h, int(det.box.y2) + py)
    if x2 <= x1 or y2 <= y1:
        return bgr
    return bgr[y1:y2, x1:x2]


def _maybe_enhance_crop(crop_bgr: np.ndarray) -> np.ndarray:
    """Apply conservative CLAHE/gamma to very dark/flat animal crops only."""
    if crop_bgr.size == 0:
        return crop_bgr
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    if float(np.mean(gray)) < 60.0 or float(np.std(gray)) < 32.0:
        q = assess_image_quality(crop_bgr)
        enh, _ = enhance_image_conservatively(crop_bgr, q)
        return enh
    return crop_bgr


def _neutralize_ir_tint(bgr: np.ndarray) -> np.ndarray:
    """Remove spurious monochrome color tint (e.g. green-tinted IR night-vision frames)."""
    if bgr.size == 0:
        return bgr
    b, g, r = cv2.split(bgr)
    rg_diff = float(np.std(r.astype(np.float32) - g.astype(np.float32)))
    rb_diff = float(np.std(r.astype(np.float32) - b.astype(np.float32)))
    mean_lum = float(np.mean(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
    if (rg_diff < 12.0 and rb_diff < 12.0 and mean_lum < 120.0) or (
        float(np.mean(np.abs(r.astype(np.float32) - g.astype(np.float32)))) < 6.0
        and float(np.mean(np.abs(r.astype(np.float32) - b.astype(np.float32)))) < 6.0
    ):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return bgr


def _classify_crop_stage_b(
    crop_bgr: np.ndarray,
    sn_clf,
    clip_clf,
    is_ir_or_monochrome: bool = False,
) -> Dict[str, Any]:
    """Run SpeciesNet v4.0.3b first; cross-check borderline crops and macro taxa with CLIP."""
    result: Dict[str, Any] = {
        "best_label": "UNKNOWN",
        "scientific_name": None,
        "taxonomic_rank": "unknown",
        "species_confidence": None,
        "score_type": "none",
        "model_used": "none",
        "candidates": [],
        "is_calibrated": False,
        "reason": "",
    }

    eval_crop = _neutralize_ir_tint(crop_bgr) if is_ir_or_monochrome else crop_bgr

    if sn_clf is not None and sn_clf.available:
        sn_out = sn_clf.classify_with_rollup(eval_crop, top_k=5)
        sn_cands: List[SpeciesCandidate] = sn_out["candidates"]
        best_label = str(sn_out["best_label"])
        best_prob = float(sn_out["best_prob"])
        # If crop is dark/weak, compare conservative CLAHE/gamma crop too
        if best_label == "UNKNOWN" or best_prob < 0.50:
            enh_crop = _maybe_enhance_crop(eval_crop)
            if enh_crop is not eval_crop:
                sn_enh = sn_clf.classify_with_rollup(enh_crop, top_k=5)
                if float(sn_enh["best_prob"]) > best_prob + 0.08 and not sn_enh["is_blank_or_non_wildlife"]:
                    sn_out = sn_enh
                    sn_cands = sn_enh["candidates"]
                    best_label = str(sn_enh["best_label"])
                    best_prob = float(sn_enh["best_prob"])

        # Consult CLIP for independent candidate retention on borderline predictions (<0.72)
        clip_alt: List[SpeciesCandidate] = []
        disagreement_note = ""
        if best_label != "UNKNOWN" and not sn_out["is_blank_or_non_wildlife"]:
            if best_prob < 0.72 and clip_clf is not None and clip_clf.available:
                clip_alt = clip_clf.rank_candidates(eval_crop, top_k=2)
                if clip_alt:
                    sn_tok = best_label.lower().split()[-1]
                    cl_tok = clip_alt[0].common_name.lower()
                    if sn_tok not in cl_tok and cl_tok not in best_label.lower():
                        disagreement_note = (
                            f" Secondary CLIP top='{clip_alt[0].common_name}' "
                            f"(sim={float(clip_alt[0].raw_score or 0.0):.3f}) disagrees; alternatives retained."
                        )
            merged_cands = list(sn_cands) + [
                c for c in clip_alt if c.common_name.lower() not in {x.common_name.lower() for x in sn_cands}
            ]
            return {
                "best_label": best_label,
                "scientific_name": sn_out["best_scientific"],
                "taxonomic_rank": str(sn_out["best_rank"]),
                "species_confidence": best_prob,
                "score_type": "speciesnet_softmax_prob",
                "model_used": "SpeciesNet-v4.0.3b",
                "candidates": merged_cands[:6],
                "is_calibrated": True,
                "reason": (
                    f"Google SpeciesNet v4.0.3b ({sn_out['best_rank']} rank, p={best_prob:.3f})."
                    + disagreement_note
                ),
            }
        # Retain SpeciesNet candidates even when uncertain
        result["candidates"] = sn_cands
        result["reason"] = (
            f"SpeciesNet uncertain (non-wildlife prob={sn_out['non_wildlife_prob']:.2f}, "
            f"top wildlife prob={best_prob:.2f})."
        )

    # Complementary fallback: 88-taxon CLIP ViT-B/32 INT8 for macro/non-camera-trap taxa
    # (e.g., tree frogs, butterflies, snakes, lizards)
    if clip_clf is not None and clip_clf.available:
        clip_cands = clip_clf.rank_candidates(eval_crop, top_k=5)
        if clip_cands:
            top_c = clip_cands[0]
            top_sim = float(top_c.raw_score or 0.0)
            second_sim = float(clip_cands[1].raw_score or 0.0) if len(clip_cands) > 1 else 0.0
            margin = top_sim - second_sim
            if top_sim >= 0.26 and margin >= 0.020:
                return {
                    "best_label": top_c.common_name,
                    "scientific_name": top_c.scientific_name,
                    "taxonomic_rank": top_c.taxonomic_rank,
                    "species_confidence": top_sim,
                    "score_type": "clip_cosine_similarity",
                    "model_used": "CLIP-ViT-B/32-INT8",
                    "candidates": clip_cands + result["candidates"][:3],
                    "is_calibrated": False,
                    "reason": (
                        f"SpeciesNet was uncertain; CLIP zero-shot candidate '{top_c.common_name}' "
                        f"(cosine_sim={top_sim:.3f}, margin={margin:.3f}; not calibrated prob)."
                    ),
                }
            if not result["candidates"]:
                result["candidates"] = clip_cands
            result["reason"] = (
                f"{result['reason']} CLIP also ambiguous "
                f"(top='{top_c.common_name}' {top_sim:.3f}, margin={margin:.3f})."
            ).strip()

    return result


def analyze_image(
    file_name: str,
    image_bytes: bytes,
    conf_threshold: Optional[float] = None,
    iou_threshold: Optional[float] = None,
    apply_enhancement: bool = True,
    metadata: Optional[Dict[str, Any]] = None,
) -> ImageAnalysisResult:
    """Run complete Stage A -> Stage B -> Stage C wildlife photo intelligence pipeline."""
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
            model_license=MDV6_LICENSE_NOTE,
            detected_regions_count=0,
            identification_status=IdentificationStatus.MODEL_UNAVAILABLE.value,
            errors=[msg],
            metadata=meta,
        )

    orig_path = save_upload_bytes(file_name, image_bytes, subdir="images")
    try:
        bgr, img_w, img_h = load_image_bgr(image_bytes)
    except Exception as exc:
        return ImageAnalysisResult(
            observation_id=obs_id,
            file_name=file_name,
            file_sha256=sha256,
            timestamp_utc=ts,
            model_name="none",
            model_status="INVALID_IMAGE",
            model_license=MDV6_LICENSE_NOTE,
            detected_regions_count=0,
            identification_status="INVALID_OR_CORRUPTED_IMAGE",
            uncertainty_explanation=f"Uploaded file could not be decoded as a valid image: {exc}",
            original_image_path=str(orig_path),
            errors=[f"Invalid or corrupted image file: {exc}"],
            metadata=meta,
        )
    if img_w < 8 or img_h < 8:
        return ImageAnalysisResult(
            observation_id=obs_id,
            file_name=file_name,
            file_sha256=sha256,
            timestamp_utc=ts,
            model_name="none",
            model_status="INVALID_IMAGE",
            model_license=MDV6_LICENSE_NOTE,
            detected_regions_count=0,
            identification_status="INVALID_OR_CORRUPTED_IMAGE",
            uncertainty_explanation=f"Image dimensions ({img_w}x{img_h}) are too small for wildlife analysis.",
            original_image_path=str(orig_path),
            errors=[f"Image too small ({img_w}x{img_h}px); minimum supported size is 8x8px."],
            metadata=meta,
        )
    quality = assess_image_quality(bgr)
    lighting = _determine_lighting_condition(bgr, quality)

    # --- MEDIA AUTHENTICITY GATE (runs BEFORE wildlife identification) ---
    authenticity = screen_image_authenticity(image_bytes, bgr, quality)
    if authenticity.status == "CARTOON_OR_ILLUSTRATION" and not meta.get("allow_demo_cartoon"):
        from image.authenticity import CARTOON_REJECTION_MESSAGE

        return ImageAnalysisResult(
            observation_id=obs_id,
            file_name=file_name,
            file_sha256=sha256,
            timestamp_utc=ts,
            model_name="authenticity_gate_v2",
            model_status="REJECTED_CARTOON",
            model_license="Built-in metadata & heuristic screening",
            detected_regions_count=0,
            identification_status="REJECTED — CARTOON_OR_ILLUSTRATION",
            uncertainty_explanation=CARTOON_REJECTION_MESSAGE + " " + authenticity.reason,
            verification_suggestions=[
                "Upload a genuine wildlife photograph (JPEG/PNG/WEBP).",
                "Illustrations, cartoons, and 3D renders are excluded from biodiversity records.",
            ],
            quality=quality,
            authenticity=authenticity,
            original_image_path=str(orig_path),
            lighting_condition=lighting,
            metadata=meta,
            feature_vector=extract_visual_feature_vector(bgr),
            errors=[CARTOON_REJECTION_MESSAGE],
        )

    conf = settings.detection_conf_threshold if conf_threshold is None else float(conf_threshold)
    iou = settings.detection_iou_threshold if iou_threshold is None else float(iou_threshold)

    # --- STAGE A: Animal Detection (prefer MegaDetector V6, fallback to YOLOv8n) ---
    md = get_megadetector()
    use_mdv6 = md.load()
    if use_mdv6:
        detector = md
        det_name = md.model_name
        det_license = MDV6_LICENSE_NOTE
    else:
        detector = get_yolo_detector()
        if not detector.load():
            return ImageAnalysisResult(
                observation_id=obs_id,
                file_name=file_name,
                file_sha256=sha256,
                timestamp_utc=ts,
                model_name="unavailable",
                model_status="UNAVAILABLE",
                model_license=MDV6_LICENSE_NOTE,
                detected_regions_count=0,
                identification_status=IdentificationStatus.MODEL_UNAVAILABLE.value,
                uncertainty_explanation=f"Detector unavailable: {md.status_message}; {detector.status_message}",
                verification_suggestions=default_verification_suggestions(quality, 0),
                quality=quality,
                authenticity=authenticity,
                original_image_path=str(orig_path),
                lighting_condition=lighting,
                metadata=meta,
                feature_vector=extract_visual_feature_vector(bgr),
                errors=[md.status_message, detector.status_message],
            )
        det_name = detector.model_name
        det_license = YOLO_LICENSE_NOTE

    det_orig, non_orig = detector.detect(bgr, conf_threshold=conf, iou_threshold=iou)
    infer_bgr = bgr
    detections, non_animal_count = det_orig, non_orig
    meta["inference_source"] = "original"

    if apply_enhancement and (quality.is_dark or quality.contrast_std < 38.0 or quality.is_grayscale_or_ir_like):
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
                    f"Compared original vs. enhanced detections (orig={score_orig:.2f}, enh={score_enh:.2f}); "
                    "retained original to avoid noise amplification."
                )

    if quality.brightness_mean < 18.0 or "extremely_dark" in lighting:
        quality.warnings.append(
            f"Extremely dark image (mean brightness={quality.brightness_mean:.1f}/255). "
            "Reliable species identification may not be possible from captured detail."
        )

    # --- STAGE B: Load SpeciesNet v4.0.3b (primary) & 88-taxon CLIP (secondary) ---
    sn_clf = get_speciesnet()
    sn_ready = sn_clf.load()
    clip_clf = None
    try:
        from image.wildlife_classifier import get_wildlife_classifier

        clip_clf = get_wildlife_classifier()
        clip_clf.load()
    except Exception:
        clip_clf = None

    active_models = [det_name]
    if sn_ready:
        active_models.append("SpeciesNet-v4.0.3b")
    if clip_clf and clip_clf.available:
        active_models.append("CLIP-ViT-B/32-INT8")
    combined_model_name = " + ".join(active_models)
    combined_license = f"{det_license} | {SPECIESNET_LICENSE_NOTE}"

    # --- STAGE C: Per-Animal Classification, Taxonomic Roll-Up, Counting ---
    display_labels: Dict[int, str] = {}
    species_counter: Counter[str] = Counter()
    all_candidates: List[SpeciesCandidate] = []
    unknown_crop_paths: List[str] = []

    if detections:
        max_classify = 24
        for idx, det in enumerate(detections[:max_classify]):
            crop = _crop_with_padding(infer_bgr, det, pad_frac=0.14)
            stage_b = _classify_crop_stage_b(
                crop,
                sn_clf,
                clip_clf,
                is_ir_or_monochrome=bool(quality.is_grayscale_or_ir_like),
            )
            best_label = str(stage_b["best_label"])
            sci_name = stage_b["scientific_name"]
            sp_conf = stage_b["species_confidence"]
            sp_model = stage_b["model_used"]
            sp_rank = stage_b["taxonomic_rank"]
            sp_cands = stage_b["candidates"]

            if idx == 0:
                all_candidates = list(sp_cands)

            if best_label != "UNKNOWN":
                det.label = best_label
                det.taxonomy_hint = f"{sci_name or best_label} ({sp_rank})"
                conf_txt = (
                    f"p={sp_conf:.2f}" if stage_b["is_calibrated"] else f"sim={sp_conf:.3f}"
                )
                display_labels[det.region_id] = f"{best_label} [{conf_txt}]"
                det.notes = (
                    f"Species={best_label} | Scientific={sci_name or 'N/A'} | Rank={sp_rank} | "
                    f"SpeciesScore={conf_txt} ({sp_model}) | DetectionScore={det.score:.2f}. "
                    f"{stage_b['reason']}"
                )
                species_counter[best_label] += 1
            else:
                det.label = "UNKNOWN WILDLIFE"
                display_labels[det.region_id] = "UNKNOWN WILDLIFE"
                det.notes = (
                    f"UNKNOWN WILDLIFE | DetectionScore={det.score:.2f} | "
                    f"Reason: {stage_b['reason'] or 'Insufficient species evidence.'}"
                )
                species_counter["UNKNOWN WILDLIFE"] += 1
                # Save unknown animal crop for future expert verification
                crop_path = settings.uploads_dir / "unknown_crops" / f"{obs_id}_region{det.region_id}.jpg"
                save_image_bgr(crop, crop_path)
                unknown_crop_paths.append(str(crop_path))

        for det in detections[max_classify:]:
            det.label = "UNCLASSIFIED REGION"
            display_labels[det.region_id] = "UNCLASSIFIED REGION"
            det.notes = f"Detected region beyond CPU classification cap ({max_classify}); count preserved."
            species_counter["UNCLASSIFIED REGION"] += 1

        # Primary status reflects most frequent identified species or UNKNOWN
        identified_only = {
            k: v
            for k, v in species_counter.items()
            if k not in ("UNKNOWN WILDLIFE", "UNCLASSIFIED REGION")
        }
        if identified_only:
            top_sp = max(identified_only.items(), key=lambda kv: kv[1])[0]
            id_status = f"{top_sp.upper()} (IDENTIFIED)" if len(identified_only) == 1 else "MULTIPLE SPECIES IDENTIFIED"
        else:
            id_status = IdentificationStatus.UNKNOWN.value
    else:
        # 0 boxes from Stage A — check full image with Stage B (helps macro frogs/insects/snakes)
        if quality.contrast_std >= 10.0:
            stage_b = _classify_crop_stage_b(
                infer_bgr,
                sn_clf,
                clip_clf,
                is_ir_or_monochrome=bool(quality.is_grayscale_or_ir_like),
            )
            all_candidates = list(stage_b["candidates"])
            if stage_b["best_label"] != "UNKNOWN":
                id_status = f"{str(stage_b['best_label']).upper()} (WHOLE-IMAGE)"
                species_counter[str(stage_b["best_label"])] += 1
            else:
                id_status = IdentificationStatus.NO_ANIMAL_DETECTED.value
        else:
            id_status = IdentificationStatus.NO_ANIMAL_DETECTED.value

    annotated_bgr = draw_detections(
        bgr,
        detections,
        is_ir_or_dark=bool(quality.is_dark or quality.is_grayscale_or_ir_like),
        display_labels=display_labels,
    )
    ann_path = settings.uploads_dir / "annotated" / f"{obs_id}_annotated.jpg"
    save_image_bgr(annotated_bgr, ann_path)

    top_label = detections[0].label if detections else None
    top_score = detections[0].score if detections else None
    if detections and id_status != IdentificationStatus.UNKNOWN.value:
        uncertainty_text = (
            f"Stage A ({det_name}) localized {len(detections)} animal region(s); "
            f"Stage B classified each crop independently ({combined_model_name}). "
            "Detection score measures localization only; species score measures taxon likelihood. "
            "Overlapping or occluded animals may affect total counts."
        )
    else:
        uncertainty_text = build_image_uncertainty_explanation(
            detected_count=len(detections),
            top_label=top_label,
            top_score=top_score,
            quality=quality,
            specialist_available=sn_ready,
        )

    return ImageAnalysisResult(
        observation_id=obs_id,
        file_name=file_name,
        file_sha256=sha256,
        timestamp_utc=ts,
        model_name=combined_model_name,
        model_status="READY",
        model_license=combined_license,
        detected_regions_count=len(detections),
        detections=detections,
        non_animal_detections_count=non_animal_count,
        species_candidates=all_candidates,
        identification_status=id_status,
        uncertainty_explanation=uncertainty_text,
        verification_suggestions=default_verification_suggestions(quality, len(detections)),
        quality=quality,
        authenticity=authenticity,
        annotated_image_path=str(ann_path),
        original_image_path=str(orig_path),
        species_counts=dict(species_counter),
        lighting_condition=lighting,
        unknown_crop_paths=unknown_crop_paths,
        metadata=meta,
        feature_vector=extract_visual_feature_vector(bgr),
        errors=[],
    )

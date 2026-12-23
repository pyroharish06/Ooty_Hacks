"""Photo Analysis page with real ONNX CPU detection, honest species ranking, and authenticity screening."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from adaption.report_generator import generate_adaption_report
from core.confidence import interpret_detector_score
from core.contracts import AlertSeverity, IdentificationStatus, InputType, ObservationRecord
from core.ecological_intelligence import get_ecological_context
from database.storage import DatabaseStorage, mask_coordinates
from image.pipeline import analyze_image


def _save_photo_record(
    storage: DatabaseStorage,
    result,
    lat: Optional[float],
    lon: Optional[float],
    habitat: str,
    sensitive: bool,
) -> None:
    is_unknown = result.identification_status in (
        IdentificationStatus.UNKNOWN.value,
        IdentificationStatus.NO_ANIMAL_DETECTED.value,
        IdentificationStatus.MODEL_UNAVAILABLE.value,
    )
    primary = result.detections[0].label if result.detections else result.identification_status
    auth_status = result.authenticity.status if result.authenticity else "NOT SCREENED"
    should_verify = (
        result.authenticity.should_count_as_verified_observation if result.authenticity else False
    )

    rec = ObservationRecord(
        observation_id=result.observation_id,
        created_at_utc=result.timestamp_utc,
        input_type=InputType.PHOTO.value,
        file_name=result.file_name,
        file_sha256=result.file_sha256,
        identification_status=result.identification_status,
        detected_regions_count=result.detected_regions_count,
        primary_label=primary,
        authenticity_status=auth_status,
        is_unknown=is_unknown,
        is_verified_observation=bool(should_verify and not is_unknown),
        location_masked=mask_coordinates(lat, lon, sensitive=sensitive),
        payload={**result.to_dict(), "habitat": habitat or None},
    )
    storage.save_observation(rec)

    if is_unknown and result.feature_vector:
        storage.save_unknown_feature(
            observation_id=result.observation_id,
            modality="image",
            feature_vector=result.feature_vector,
            label_hint=primary,
            category="unknown_biological" if result.detected_regions_count > 0 else "no_detection",
        )

    if result.authenticity and result.authenticity.requires_manual_review:
        storage.create_alert(
            category="Image Authenticity Review",
            message=f"{result.observation_id} ({result.file_name}): {result.authenticity.status}",
            severity=AlertSeverity.WARNING.value,
            observation_id=result.observation_id,
        )
    if sensitive and result.detected_regions_count > 0:
        storage.create_alert(
            category="Sensitive Taxon Location Protected",
            message=f"{result.observation_id} ({primary}): coordinates coarsened for species protection.",
            severity=AlertSeverity.INFO.value,
            observation_id=result.observation_id,
        )


def render_photo(storage: DatabaseStorage) -> None:
    st.title("WILD EXPLORER AI")
    st.caption(
        "Global Biodiversity Discovery & Wildlife Intelligence Platform · "
        "Primary Photo Analysis Workspace (CPU-only ONNX Runtime)"
    )

    st.subheader("Upload a Wildlife Photograph")
    uploaded = st.file_uploader(
        "Drag and drop or browse a wildlife image (JPG, JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        key="photo_uploader",
    )

    with st.expander("Detection & Optional Metadata Settings", expanded=False):
        c1, c2, c3 = st.columns(3)
        conf_thresh = c1.slider("Confidence threshold", 0.10, 0.85, 0.25, 0.05)
        iou_thresh = c2.slider("NMS IoU threshold", 0.20, 0.80, 0.45, 0.05)
        apply_enh = c3.checkbox("Conservative enhancement (CLAHE / gamma)", value=True)
        m1, m2, m3 = st.columns(3)
        habitat = m1.text_input("Habitat (optional)", placeholder="e.g., Shola forest")
        lat_raw = m2.text_input("Latitude (optional)", placeholder="e.g., 11.41")
        lon_raw = m3.text_input("Longitude (optional)", placeholder="e.g., 76.70")

    if not uploaded:
        st.info(
            "Ready for analysis — upload any wildlife photograph above to run multi-animal "
            "detection, 88-taxon zero-shot candidate ranking, honest uncertainty screening, "
            "image authenticity checks, and ecological context lookup."
        )
        return

    file_bytes = uploaded.getvalue()
    if st.button("Analyze Photo", type="primary", use_container_width=True):
        lat = float(lat_raw) if lat_raw.strip() else None
        lon = float(lon_raw) if lon_raw.strip() else None
        meta = {"habitat": habitat.strip() or None, "has_gps": lat is not None and lon is not None}

        dup = storage.find_duplicate_by_hash(
            __import__("core.preprocessing", fromlist=["compute_sha256"]).compute_sha256(file_bytes),
            InputType.PHOTO.value,
        )
        if dup:
            st.info(f"Note: Identical file hash was previously analyzed as `{dup['observation_id']}` ({dup['created_at_utc']}). Running fresh analysis.")

        with st.spinner("Running ONNX Runtime CPU inference..."):
            result = analyze_image(
                file_name=uploaded.name,
                image_bytes=file_bytes,
                conf_threshold=conf_thresh,
                iou_threshold=iou_thresh,
                apply_enhancement=apply_enh,
                metadata=meta,
            )

        top_label = result.detections[0].label if result.detections else ""
        ecology = get_ecological_context(top_label) if top_label else None
        report = generate_adaption_report(photo=result, ecology=ecology)
        _save_photo_record(
            storage,
            result,
            lat=lat,
            lon=lon,
            habitat=habitat.strip(),
            sensitive=bool(ecology and ecology.sensitive_location_warning),
        )
        st.session_state["last_photo_result"] = result
        st.session_state["last_photo_ecology"] = ecology
        st.session_state["last_photo_report"] = report

    result = st.session_state.get("last_photo_result")
    if result is None or result.file_name != uploaded.name:
        st.image(file_bytes, caption="Original image preview — click 'Analyze Photo' to run inference", use_container_width=True)
        return

    if result.errors:
        for err in result.errors:
            st.error(err)

    col_orig, col_ann = st.columns(2)
    with col_orig:
        st.subheader("Original Image")
        st.image(file_bytes, use_container_width=True)
    with col_ann:
        st.subheader("Annotated Detections")
        if result.annotated_image_path and Path(result.annotated_image_path).exists():
            st.image(result.annotated_image_path, use_container_width=True)
        else:
            st.info("Annotated output unavailable.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Detected Regions", result.detected_regions_count)
    k2.metric("Species ID Status", "UNKNOWN" if "UNKNOWN" in result.identification_status else result.identification_status)
    k3.metric("Model Status", result.model_status)
    k4.metric(
        "Top Score",
        f"{result.detections[0].score:.2f}" if result.detections else "N/A",
    )

    clip_cands = [c for c in result.species_candidates if c.score_type == "clip_cosine_similarity"]

    if clip_cands:
        top_sim = clip_cands[0].raw_score or 0.0
        second_sim = clip_cands[1].raw_score if len(clip_cands) > 1 and clip_cands[1].raw_score is not None else 0.0
        margin = top_sim - second_sim
        has_consensus = bool(result.detections and "Confirmed consensus:" in result.detections[0].notes)
        is_ambiguous = (not has_consensus) and (top_sim < 0.26 or margin < 0.020)

        if is_ambiguous:
            st.subheader("Provisional Wildlife Candidates (Ambiguous — Low Margin)")
            st.info(
                f"Top candidate scores are nearly tied (`top1={top_sim:.3f}`, `margin={margin:.3f}`), "
                "so the system **abstained** from putting a guessed animal name on the bounding box "
                "and labeled the region **`UNKNOWN WILDLIFE`**."
            )
        else:
            st.subheader("Identified / Provisional Wildlife Candidates (88-Taxon CLIP)")

        cand_df = pd.DataFrame(
            [
                {
                    "Rank": i + 1,
                    "Candidate Animal": c.common_name,
                    "Scientific Group": c.scientific_name or "N/A",
                    "Group": c.taxonomic_rank.replace("wildlife_candidate (", "").rstrip(")"),
                    "CLIP Cosine Sim": f"{c.raw_score:.3f}" if c.raw_score is not None else "n/a",
                }
                for i, c in enumerate(clip_cands)
            ]
        )
        st.dataframe(cand_df, use_container_width=True, hide_index=True)
        st.caption(
            "CLIP cosine similarity ranks visual-text similarity across 88 common global & Indian wildlife taxa "
            "(it is **NOT** a calibrated probability). The bounding box shows a label only when YOLO+CLIP agree "
            "or when CLIP has clear separation; ambiguous cases abstain as `UNKNOWN WILDLIFE`."
        )
    elif result.detections and any(
        d.label in {"cow", "horse", "sheep", "dog", "cat", "bear"} for d in result.detections
    ):
        is_night = bool(result.quality and (result.quality.is_dark or result.quality.is_grayscale_or_ir_like))
        low_conf = result.detections[0].score < 0.75
        if is_night or low_conf:
            st.warning(
                "**Out-of-Class Wildlife Warning:** The coarse COCO detector only knows 10 animal "
                "labels (`bird`, `cat`, `dog`, `horse`, `sheep`, `cow`, `elephant`, `bear`, `zebra`, `giraffe`) "
                "and the 88-taxon CLIP classifier is not loaded. Wild quadrupeds (e.g., lion, tiger, leopard, deer) "
                "may be boxed as `cow`/`horse`/`dog`. Treat this box as an **unidentified wildlife region**."
            )

    if result.authenticity:
        if result.authenticity.requires_manual_review:
            st.warning(f"**Authenticity Screening ({result.authenticity.screening_mode}):** {result.authenticity.status} — {result.authenticity.reason}")
        else:
            st.info(f"**Authenticity Screening ({result.authenticity.screening_mode}):** {result.authenticity.status} — {result.authenticity.reason}")

    st.subheader("Detected Regions")
    if result.detections:
        rows = []
        for d in result.detections:
            interp = interpret_detector_score(d.score)
            if "Confirmed consensus: " in d.notes:
                shown_label = d.notes.split("Confirmed consensus: ")[1].split(" (YOLO=")[0]
            elif "High-confidence detector label: " in d.notes:
                shown_label = d.notes.split("High-confidence detector label: ")[1].split(" (YOLO=")[0]
            elif "Abstained:" in d.notes:
                shown_label = "UNKNOWN WILDLIFE (ambiguous)"
            elif "Provisional CLIP candidate: " in d.notes:
                shown_label = d.notes.split("Provisional CLIP candidate: ")[1].split(" (cosine_sim=")[0] + " (provisional)"
            else:
                shown_label = "UNKNOWN WILDLIFE"
            rows.append(
                {
                    "Region": f"#{d.region_id}",
                    "Wildlife Label": shown_label,
                    "Detector Score": f"{d.score:.3f}",
                    "Interpretation": interp["band"],
                    "Box (x1,y1,x2,y2)": f"({d.box.x1:.0f}, {d.box.y1:.0f}, {d.box.x2:.0f}, {d.box.y2:.0f})",
                    "Edge/Partial": "Yes" if d.is_partial_or_edge else "No",
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("Detected regions are NOT guaranteed to be unique individuals or population estimates.")
    else:
        st.warning("No animal regions detected above the current threshold.")

    # Expandable VIEW MORE DETAILS sections
    ecology = st.session_state.get("last_photo_ecology")
    report = st.session_state.get("last_photo_report")

    with st.expander("VIEW MORE DETAILS — Species Candidates & Taxonomy"):
        if result.species_candidates:
            for c in result.species_candidates:
                st.markdown(f"- **{c.common_name}** (`{c.taxonomic_rank}`: {c.scientific_name or 'N/A'}) — {c.evidence}")
        else:
            st.write("No candidates generated.")
        if ecology and ecology.taxonomy:
            st.json(ecology.taxonomy)

    with st.expander("VIEW MORE DETAILS — Uncertainty & Verification Suggestions"):
        st.write(result.uncertainty_explanation)
        st.markdown("**Suggested Next Steps:**")
        for s in result.verification_suggestions:
            st.markdown(f"- {s}")

    with st.expander("VIEW MORE DETAILS — Image Quality & Enhancements"):
        if result.quality:
            st.json(result.quality.to_dict())

    with st.expander("VIEW MORE DETAILS — Authenticity Screening Signals"):
        if result.authenticity:
            st.json(result.authenticity.to_dict())

    with st.expander("VIEW MORE DETAILS — Habitat, Distribution & Data Sources"):
        if ecology:
            st.markdown(f"**Source:** {ecology.data_source}")
            st.markdown(f"**Habitat:** {ecology.habitat or 'Not retrieved'}")
            st.markdown(f"**Distribution:** {ecology.distribution or 'Not retrieved'}")
            st.markdown(f"**Conservation Status:** {ecology.conservation_status or 'Not retrieved'}")
            st.caption(ecology.attribution)
        else:
            st.write("No ecological lookup performed (no animal region detected).")

    with st.expander("VIEW MORE DETAILS — Model Information & License"):
        st.markdown(f"- **Observation ID:** `{result.observation_id}`")
        st.markdown(f"- **Model:** `{result.model_name}` (`{result.model_status}`)")
        st.markdown(f"- **License:** {result.model_license}")
        st.markdown(f"- **Non-animal regions filtered out:** {result.non_animal_detections_count}")

    with st.expander("VIEW MORE DETAILS — Adaption AI Structured Scientific Report", expanded=False):
        if report:
            st.markdown(report.structured_report_markdown)
            st.caption(report.disclaimer)

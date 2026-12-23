"""Combined Photo + Audio Analysis page preserving independent predictions."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from adaption.report_generator import generate_adaption_report
from audio.sound_detection import analyze_audio
from core.contracts import AlertSeverity, InputType, ObservationRecord, utc_now_iso
from core.ecological_intelligence import get_ecological_context
from core.preprocessing import generate_observation_id
from database.storage import DatabaseStorage
from image.pipeline import analyze_image
from multimodal.fusion import fuse_modalities


def render_combined(storage: DatabaseStorage) -> None:
    st.header("Combined Photo + Audio Analysis")
    st.caption(
        "Analyzes photograph and audio independently first, then compares their evidence. "
        "Never assumes that the photographed animal produced the uploaded sound."
    )

    c1, c2 = st.columns(2)
    photo_file = c1.file_uploader(
        "Photograph (JPG, JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        key="comb_photo",
    )
    audio_file = c2.file_uploader(
        "Audio Recording (WAV, FLAC, OGG, MP3)",
        type=["wav", "flac", "ogg", "mp3"],
        key="comb_audio",
    )

    with st.expander("Optional Synchronized Metadata (never fabricated if blank)", expanded=False):
        m1, m2, m3 = st.columns(3)
        photo_ts = m1.text_input("Photo timestamp (ISO)", placeholder="2026-12-22T06:30:00Z")
        audio_ts = m2.text_input("Audio timestamp (ISO)", placeholder="2026-12-22T06:30:15Z")
        habitat = m3.text_input("Habitat", placeholder="e.g., Montane grassland")

    if st.button("Compare Photo & Audio Evidence", type="primary", disabled=(photo_file is None and audio_file is None)):
        with st.spinner("Running independent pipelines and comparing evidence..."):
            photo_res = (
                analyze_image(photo_file.name, photo_file.getvalue()) if photo_file else None
            )
            if photo_res is not None and photo_res.model_status == "REJECTED_CARTOON":
                st.session_state["last_combined"] = (photo_res, None, None, None)
            else:
                audio_res = (
                    analyze_audio(audio_file.name, audio_file.getvalue()) if audio_file else None
                )
                meta = {
                    "photo_timestamp": photo_ts.strip() or None,
                    "audio_timestamp": audio_ts.strip() or None,
                    "habitat": habitat.strip() or None,
                }
                comparison = fuse_modalities(photo_res, audio_res, metadata=meta)
                top_label = photo_res.detections[0].label if (photo_res and photo_res.detections) else ""
                top_sci = (
                    photo_res.species_candidates[0].scientific_name
                    if (photo_res and photo_res.species_candidates)
                    else None
                )
                ecology = (
                    get_ecological_context(top_label, scientific_name=top_sci)
                    if (top_label and top_label != "UNKNOWN WILDLIFE")
                    else None
                )
                report = generate_adaption_report(
                    photo=photo_res, audio=audio_res, comparison=comparison, ecology=ecology
                )

                comb_id = generate_observation_id("CMB")
                rec = ObservationRecord(
                    observation_id=comb_id,
                    created_at_utc=utc_now_iso(),
                    input_type=InputType.COMBINED.value,
                    file_name=f"{photo_file.name if photo_file else 'none'} + {audio_file.name if audio_file else 'none'}",
                    file_sha256=(photo_res.file_sha256[:16] if photo_res else "") + (audio_res.file_sha256[:16] if audio_res else ""),
                    identification_status=comparison.status,
                    detected_regions_count=photo_res.detected_regions_count if photo_res else 0,
                    primary_label=top_label or comparison.status,
                    authenticity_status=photo_res.authenticity.status if (photo_res and photo_res.authenticity) else "NOT SCREENED",
                    evidence_match_status=comparison.status,
                    is_unknown=comparison.status in ("UNKNOWN", "INSUFFICIENT EVIDENCE", "POSSIBLE NEARBY ANIMAL"),
                    is_verified_observation=False,
                    payload={
                        "photo": photo_res.to_dict() if photo_res else None,
                        "audio": audio_res.to_dict() if audio_res else None,
                        "comparison": comparison.to_dict(),
                    },
                )
                storage.save_observation(rec)
                if comparison.status == "MISMATCH":
                    storage.create_alert(
                        category="Multimodal Mismatch",
                        message=f"{comb_id}: Photo and audio candidates disagree — review for nearby off-camera animal.",
                        severity=AlertSeverity.WARNING.value,
                        observation_id=comb_id,
                    )

                st.session_state["last_combined"] = (photo_res, audio_res, comparison, report)

    saved = st.session_state.get("last_combined")
    if not saved:
        return

    photo_res, audio_res, comparison, report = saved
    if photo_res is not None and photo_res.model_status == "REJECTED_CARTOON":
        from image.authenticity import CARTOON_REJECTION_MESSAGE

        st.error(CARTOON_REJECTION_MESSAGE)
        if photo_res.authenticity:
            st.warning(f"**Reason:** {photo_res.authenticity.reason}")
        return

    st.divider()
    st.subheader(f"Evidence Comparison Verdict: `{comparison.status}`")
    st.write(comparison.explanation)

    left, right = st.columns(2)
    with left:
        st.markdown("#### Independent Photo Evidence")
        if photo_res and photo_res.annotated_image_path and Path(photo_res.annotated_image_path).exists():
            st.image(photo_res.annotated_image_path, use_container_width=True)
        st.write(comparison.photo_summary)
    with right:
        st.markdown("#### Independent Audio Evidence")
        st.write(comparison.audio_summary)
        if audio_res and audio_res.sound_events:
            for e in audio_res.sound_events[:5]:
                st.markdown(f"- `{e.start_sec}s–{e.end_sec}s`: {e.label}")

    if comparison.matching_signals:
        st.success("Matching signals: " + "; ".join(comparison.matching_signals))
    if comparison.conflicting_signals:
        st.warning("Conflicting signals: " + "; ".join(comparison.conflicting_signals))
    if comparison.missing_metadata:
        st.caption("Missing metadata (not invented): " + ", ".join(comparison.missing_metadata))

    with st.expander("VIEW MORE DETAILS — Limitations & Assumptions"):
        for lim in comparison.limitations:
            st.markdown(f"- {lim}")

    with st.expander("VIEW MORE DETAILS — Adaption AI Structured Scientific Report"):
        st.markdown(report.structured_report_markdown)

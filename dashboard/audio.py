"""Audio Analysis page with playback, waveform/spectrogram, DSP metrics, and honest status."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from adaption.report_generator import generate_adaption_report
from audio.audio_processing import load_audio_mono, render_waveform_and_spectrogram
from audio.bird_identification import get_birdnet_status
from audio.sound_detection import analyze_audio
from core.contracts import IdentificationStatus, InputType, ObservationRecord
from database.storage import DatabaseStorage


def render_audio(storage: DatabaseStorage) -> None:
    st.header("Audio Analysis")
    st.caption(
        "CPU-compatible acoustic analysis with playback, waveform/spectrogram visualization, "
        "environmental noise screening, and transparent capability reporting."
    )

    birdnet = get_birdnet_status()
    if not birdnet["available"]:
        st.info(birdnet["message"])

    uploaded = st.file_uploader(
        "Upload a wildlife audio recording (WAV, FLAC, OGG, MP3)",
        type=["wav", "flac", "ogg", "mp3"],
        key="audio_uploader",
    )
    if not uploaded:
        st.info("Upload an audio clip to inspect its waveform, spectrogram, acoustic features, and sound-event candidates.")
        return

    audio_bytes = uploaded.getvalue()
    st.audio(audio_bytes)

    if st.button("Analyze Audio", type="primary"):
        with st.spinner("Decoding audio and computing spectral descriptors..."):
            result = analyze_audio(file_name=uploaded.name, audio_bytes=audio_bytes)
        report = generate_adaption_report(audio=result)

        try:
            y, sr, _, _ = load_audio_mono(audio_bytes)
            spec_png = render_waveform_and_spectrogram(y, sr)
        except Exception:
            spec_png = None

        is_unknown = result.identification_status in (
            IdentificationStatus.UNKNOWN.value,
            IdentificationStatus.MODEL_UNAVAILABLE.value,
        )
        rec = ObservationRecord(
            observation_id=result.observation_id,
            created_at_utc=result.timestamp_utc,
            input_type=InputType.AUDIO.value,
            file_name=result.file_name,
            file_sha256=result.file_sha256,
            identification_status=result.identification_status,
            detected_regions_count=0,
            primary_label=(
                result.sound_events[0].label if result.sound_events else result.identification_status
            ),
            is_unknown=is_unknown,
            is_verified_observation=False,
            payload=result.to_dict(),
        )
        storage.save_observation(rec)
        if is_unknown and result.feature_vector:
            storage.save_unknown_feature(
                observation_id=result.observation_id,
                modality="audio",
                feature_vector=result.feature_vector,
                label_hint=rec.primary_label,
                category="unknown_biological",
            )

        st.session_state["last_audio_result"] = result
        st.session_state["last_audio_spec"] = spec_png
        st.session_state["last_audio_report"] = report

    result = st.session_state.get("last_audio_result")
    if result is None or result.file_name != uploaded.name:
        return

    if result.errors:
        for e in result.errors:
            st.error(e)
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Duration (s)", result.duration_sec)
    k2.metric("Sample Rate", f"{result.sample_rate} Hz")
    k3.metric("Model Status", result.model_status)
    k4.metric("Events", len(result.sound_events))

    spec_png = st.session_state.get("last_audio_spec")
    if spec_png:
        st.image(spec_png, caption="Waveform and STFT Spectrogram", use_container_width=True)

    st.subheader("Sound Events & Candidates")
    if result.sound_events:
        df = pd.DataFrame(
            [
                {
                    "Label": e.label,
                    "Category": e.category,
                    "Start (s)": e.start_sec,
                    "End (s)": e.end_sec,
                    "Raw Score": e.raw_score if e.raw_score is not None else "n/a",
                    "Source": e.source_model,
                }
                for e in result.sound_events
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)

    if result.environmental_sounds:
        st.warning("Environmental / Background Sounds Detected: " + "; ".join(result.environmental_sounds))

    st.info(result.uncertainty_explanation)

    with st.expander("VIEW MORE DETAILS — Acoustic DSP Features"):
        st.json(result.acoustic_features)

    with st.expander("VIEW MORE DETAILS — Capability Limitations"):
        for lim in result.limitations:
            st.markdown(f"- {lim}")

    report = st.session_state.get("last_audio_report")
    with st.expander("VIEW MORE DETAILS — Adaption AI Structured Scientific Report"):
        if report:
            st.markdown(report.structured_report_markdown)

"""About & Technical Information page with live readiness diagnostics."""

from __future__ import annotations

import platform
import streamlit as st

from adaption.client import AdaptionClient
from audio.bird_identification import get_birdnet_status
from config.settings import settings
from image.animal_detection import MODEL_LICENSE_NOTE, get_detector
from image.megadetector import get_megadetector
from image.speciesnet_classifier import get_speciesnet
from image.wildlife_classifier import get_wildlife_classifier


def render_about() -> None:
    st.header("About & Technical Information")
    st.markdown(
        """
        **WILD EXPLORER AI** is a scientifically responsible, CPU-friendly multimodal biodiversity
        discovery prototype built for **Ooty Hacks 2026 — Mission 02: Beyond the Canopy**.

        ### Core Design Principles
        - **Honest AI:** Uses **MegaDetector V6** (animal localization) + **Google SpeciesNet v4.0.3b** (2,498 species with full taxonomy) + **88-taxon CLIP** (macro fallback). Never treats generic COCO classes as species IDs.
        - **No Fabricated Data:** Dashboards display only real SQLite records; audio DSP reports `LIMITED_DSP_ONLY` when neural models are absent.
        - **Open-Set Safety:** Unfamiliar observations stay `UNKNOWN / UNIDENTIFIED WILDLIFE` and are saved as crops for expert verification & DBSCAN clustering.
        - **Privacy-First:** Coordinates for sensitive/threatened taxa are coarsened; API keys live only in environment variables or Streamlit secrets.
        """
    )

    st.subheader("Live Runtime Diagnostics")
    md = get_megadetector()
    md.load()
    sn = get_speciesnet()
    sn.load()
    det = get_detector()
    det_ready = det.load()
    clf = get_wildlife_classifier()
    clf.load()
    adapt = AdaptionClient().get_status()
    birdnet = get_birdnet_status()

    st.json(
        {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "stage_a_megadetector_v6": md.get_info(),
            "stage_b_speciesnet_v403b": sn.get_info(),
            "stage_b_clip_fallback": clf.get_info(),
            "fallback_yolo_coco": {
                "ready": det_ready,
                "model_name": det.model_name,
                "status": det.status_message,
                "license": MODEL_LICENSE_NOTE,
            },
            "audio_engine": {
                "dsp_backend": "SciPy STFT/Welch + SoundFile (READY)",
                "yamnet_onnx_installed": settings.yamnet_model_path.exists(),
                "birdnet": birdnet,
            },
            "adaption_ai": adapt,
            "database_path": str(settings.db_path),
            "online_gbif_enabled": settings.enable_online_ecology,
        }
    )

    st.subheader("Capability Status Summary")
    st.markdown(
        """
        - **Implemented & Verified:** ONNX Runtime CPU animal detection (`yolov8n.onnx` / `yolo11n.onnx`), conservative CLAHE/gamma enhancement, honest species candidate ranking, audio waveform/spectrogram/DSP analysis, multimodal evidence comparison, SQLite persistence, DBSCAN unknown pattern clustering, live GBIF Backbone lookup, Adaption AI integration with grounded fallback.
        - **Experimental:** Image authenticity screening (metadata + flat-region/saturation cues; NOT forensic proof).
        - **Optional / Not Bundled:** BioCLIP fine-grained visual species classifier, BirdNET neural bird-call classifier, YAMNet ONNX weights (hooked cleanly in `models/`).
        """
    )

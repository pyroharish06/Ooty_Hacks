"""Dedicated Media Authenticity Check workflow page (separate from species ID)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from adaption.research_intelligence import run_research_workflow
from config.settings import settings
from core.preprocessing import validate_upload
from image.authenticity import CARTOON_REJECTION_MESSAGE, screen_image_authenticity
from image.image_processing import assess_image_quality, load_image_bgr


def render_authenticity_check() -> None:
    st.header("Media Authenticity Check")
    st.caption(
        "Dedicated provenance, metadata, texture, and 9-category visual-style screening — strictly "
        "separated from wildlife species identification. Never claims forensic certainty."
    )

    uploaded = st.file_uploader(
        "Upload an image to screen (JPG, JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        key="auth_uploader",
    )
    if not uploaded:
        st.info(
            "Upload any image to classify it as `REAL_PHOTOGRAPH_LIKELY`, `AI_GENERATED_POSSIBLE`, "
            "`CARTOON_OR_ILLUSTRATION`, `HEAVILY_MANIPULATED_POSSIBLE`, or `UNCERTAIN`."
        )
        return

    raw = uploaded.getvalue()
    ok, msg = validate_upload(uploaded.name, raw, settings.supported_image_ext)
    if not ok:
        st.error(msg)
        return

    try:
        st.image(raw, caption=f"Preview: {uploaded.name}", use_container_width=True)
    except Exception:
        pass

    if st.button("Run Authenticity Screening", type="primary"):
        try:
            bgr, w, h = load_image_bgr(raw)
        except Exception as exc:
            st.error(f"Invalid or corrupted image file: {exc}")
            return
        if w < 8 or h < 8:
            st.error(f"Image too small ({w}x{h}px); minimum supported size is 8x8px.")
            return
        quality = assess_image_quality(bgr)
        auth = screen_image_authenticity(raw, bgr, quality)
        st.session_state["last_auth_check"] = (uploaded.name, auth, quality)

    saved = st.session_state.get("last_auth_check")
    if not saved or saved[0] != uploaded.name:
        return

    _, auth, quality = saved
    st.divider()
    st.subheader(f"Result: `{auth.status}`")
    if auth.status == "CARTOON_OR_ILLUSTRATION":
        st.error(CARTOON_REJECTION_MESSAGE)
        st.warning(auth.reason)
    elif auth.status in ("AI_GENERATED_POSSIBLE", "HEAVILY_MANIPULATED_POSSIBLE"):
        st.warning(auth.reason)
    elif auth.status == "REAL_PHOTOGRAPH_LIKELY":
        st.success(auth.reason)
    else:
        st.info(auth.reason)

    st.caption(auth.disclaimer)
    clip_scores = (auth.signals or {}).get("clip_category_scores") or {}
    if clip_scores:
        st.subheader("9-Category Visual-Style Cosine Comparison")
        df_sc = pd.DataFrame(
            [{"Style Category": k, "CLIP Cosine Similarity": v} for k, v in sorted(clip_scores.items(), key=lambda kv: -kv[1])]
        )
        st.dataframe(df_sc, use_container_width=True, hide_index=True)

    if st.button("Generate Adaption Authenticity Analyst Review"):
        with st.spinner("Running Adaption AI MEDIA AUTHENTICITY ANALYST workflow..."):
            review = run_research_workflow(
                "MEDIA AUTHENTICITY ANALYST",
                {"file_name": uploaded.name, "authenticity": auth.to_dict(), "quality": quality.to_dict()},
            )
        st.markdown(review["markdown"])

    with st.expander("Inspect Screening Signals & Image Quality"):
        st.json({"authenticity": auth.to_dict(), "quality": quality.to_dict()})

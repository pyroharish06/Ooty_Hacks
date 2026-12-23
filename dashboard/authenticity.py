"""Dedicated Media Authenticity Check workflow page (separate from species ID)."""

from __future__ import annotations

import streamlit as st

from image.authenticity import CARTOON_REJECTION_MESSAGE, screen_image_authenticity
from image.image_processing import assess_image_quality, load_image_bgr


def render_authenticity_check() -> None:
    st.header("Media Authenticity Check")
    st.caption(
        "Dedicated provenance, metadata, and visual-style screening — strictly separated "
        "from wildlife species identification. Never claims forensic certainty."
    )

    uploaded = st.file_uploader(
        "Upload an image to screen (JPG, JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        key="auth_uploader",
    )
    if not uploaded:
        st.info("Upload any image to classify it as `REAL_PHOTOGRAPH_LIKELY`, `AI_GENERATED_POSSIBLE`, `CARTOON_OR_ILLUSTRATION`, `HEAVILY_MANIPULATED_POSSIBLE`, or `UNCERTAIN`.")
        return

    raw = uploaded.getvalue()
    st.image(raw, caption=f"Preview: {uploaded.name}", use_container_width=True)

    if st.button("Run Authenticity Screening", type="primary"):
        bgr, _, _ = load_image_bgr(raw)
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
    elif auth.status in ("AI_GENERATED_POSSIBLE", "HEAVILY_MANIPULATED_POSSIBLE"):
        st.warning(auth.reason)
    elif auth.status == "REAL_PHOTOGRAPH_LIKELY":
        st.success(auth.reason)
    else:
        st.info(auth.reason)

    st.caption(auth.disclaimer)
    with st.expander("Inspect Screening Signals & Image Quality"):
        st.json({"authenticity": auth.to_dict(), "quality": quality.to_dict()})

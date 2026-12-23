"""WILD EXPLORER AI — Main Streamlit Application Entry Point.

Global Biodiversity Discovery & Wildlife Intelligence Platform
Ooty Hacks 2026 | Mission 02: Beyond the Canopy
"""

from __future__ import annotations

import streamlit as st

from config.settings import settings
from dashboard.about import render_about
from dashboard.audio import render_audio
from dashboard.authenticity import render_authenticity_check
from dashboard.biodiversity import render_biodiversity
from dashboard.combined import render_combined
from dashboard.ghost_population import render_ghost_population
from dashboard.history import render_history
from dashboard.photo import render_photo
from dashboard.species import render_species
from dashboard.unknown import render_unknown
from dashboard.validation import render_validation
from database.storage import DatabaseStorage

PAGES = (
    "PHOTO ANALYSIS",
    "SOUND ANALYSIS",
    "PHOTO + AUDIO VERIFICATION",
    "MEDIA AUTHENTICITY CHECK",
    "THE GHOST POPULATION",
    "BIODIVERSITY MONITORING",
    "UNKNOWN OBSERVATIONS",
    "OBSERVATION HISTORY",
    "SPECIES DATABASE",
    "SCIENTIFIC VALIDATION",
    "ABOUT",
)


@st.cache_resource
def get_storage() -> DatabaseStorage:
    settings.ensure_directories()
    return DatabaseStorage(settings.db_path)


def main() -> None:
    st.set_page_config(
        page_title="WILD EXPLORER AI — Global Biodiversity Discovery & Wildlife Intelligence Platform",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    storage = get_storage()

    with st.sidebar:
        st.markdown("## 🌿 WILD EXPLORER AI")
        st.caption("Global Biodiversity Discovery & Wildlife Intelligence Platform")
        st.divider()
        page = st.radio("Navigation", PAGES, index=0, label_visibility="collapsed")
        st.divider()
        st.caption("MDv6 + SpeciesNet v4.0.3b + YAMNet ONNX · CPU-First")

    if page == "PHOTO ANALYSIS":
        render_photo(storage)
    elif page == "SOUND ANALYSIS":
        render_audio(storage)
    elif page == "PHOTO + AUDIO VERIFICATION":
        render_combined(storage)
    elif page == "MEDIA AUTHENTICITY CHECK":
        render_authenticity_check()
    elif page == "THE GHOST POPULATION":
        render_ghost_population()
    elif page == "BIODIVERSITY MONITORING":
        render_biodiversity(storage)
    elif page == "UNKNOWN OBSERVATIONS":
        render_unknown(storage)
    elif page == "OBSERVATION HISTORY":
        render_history(storage)
    elif page == "SPECIES DATABASE":
        render_species()
    elif page == "SCIENTIFIC VALIDATION":
        render_validation()
    elif page == "ABOUT":
        render_about()


if __name__ == "__main__":
    main()
"""WILDWATCH AI — Main Streamlit Application Entry Point.

Ooty Hacks 2026 | Mission 02: Beyond the Canopy
"""

from __future__ import annotations

import streamlit as st

from config.settings import settings
from dashboard.about import render_about
from dashboard.alerts import render_alerts
from dashboard.audio import render_audio
from dashboard.biodiversity import render_biodiversity
from dashboard.combined import render_combined
from dashboard.ghost_population import render_ghost_population
from dashboard.history import render_history
from dashboard.home import render_home
from dashboard.photo import render_photo
from dashboard.species import render_species
from dashboard.unknown import render_unknown
from database.storage import DatabaseStorage

PAGES = (
    "Home Dashboard",
    "Photo Analysis",
    "Audio Analysis",
    "Combined Photo + Audio",
    "Ghost Population (Bonus Mission)",
    "Biodiversity Monitoring",
    "Observation History",
    "Unknown Species & Pattern Discovery",
    "Alerts",
    "Species Database",
    "About and Technical Information",
)


@st.cache_resource
def get_storage() -> DatabaseStorage:
    settings.ensure_directories()
    return DatabaseStorage(settings.db_path)


def main() -> None:
    st.set_page_config(
        page_title="WILDWATCH AI — Biodiversity Monitoring",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    storage = get_storage()

    with st.sidebar:
        st.markdown("## 🌿 WILDWATCH AI")
        st.caption("Global Biodiversity Discovery & Wildlife Monitoring")
        st.divider()
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider()
        st.caption("CPU-First · ONNX Runtime · Honest Uncertainty")

    if page == "Home Dashboard":
        render_home(storage)
    elif page == "Photo Analysis":
        render_photo(storage)
    elif page == "Audio Analysis":
        render_audio(storage)
    elif page == "Combined Photo + Audio":
        render_combined(storage)
    elif page == "Ghost Population (Bonus Mission)":
        render_ghost_population()
    elif page == "Biodiversity Monitoring":
        render_biodiversity(storage)
    elif page == "Observation History":
        render_history(storage)
    elif page == "Unknown Species & Pattern Discovery":
        render_unknown(storage)
    elif page == "Alerts":
        render_alerts(storage)
    elif page == "Species Database":
        render_species()
    elif page == "About and Technical Information":
        render_about()


if __name__ == "__main__":
    main()
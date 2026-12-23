"""Species Database page with coarse reference taxa and live GBIF Backbone lookup."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.ecological_intelligence import get_ecological_context, list_reference_taxa


def render_species() -> None:
    st.header("Species Database & Taxonomic Reference")
    st.caption("Powered by local coarse-taxon reference records and optional live GBIF Backbone Taxonomy lookup.")

    query = st.text_input("Look up a taxon name (e.g., Panthera tigris, Nilgiri tahr, Grus, bird)")
    if st.button("Query GBIF / Reference") and query.strip():
        with st.spinner("Searching taxonomic records..."):
            ctx = get_ecological_context(query.strip(), try_live_gbif=True)
        st.subheader(ctx.scientific_name or ctx.query_name)
        st.markdown(f"**Source:** {ctx.data_source} (live API: `{ctx.is_live_lookup}`)")
        if ctx.taxonomy:
            st.json(ctx.taxonomy)
        st.markdown(f"**Habitat:** {ctx.habitat or 'Not retrieved (avoiding hallucination)'}")
        st.markdown(f"**Distribution:** {ctx.distribution or 'Not retrieved'}")
        st.markdown(f"**Conservation Status:** {ctx.conservation_status or 'Not retrieved'}")
        st.caption(ctx.attribution)
        if ctx.notes:
            st.info(ctx.notes)

    st.divider()
    st.subheader("Bundled Curated Taxonomic Reference Records (Offline Fallback)")
    taxa = list_reference_taxa()
    df = pd.DataFrame(
        [
            {
                "Reference Key": t["coarse_label"],
                "Scientific Group / Species": t["scientific_name"],
                "Sensitive Location": "Yes" if t["sensitive_location_warning"] else "No",
                "Conservation Note": t["conservation_status"],
            }
            for t in taxa
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

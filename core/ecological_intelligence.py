"""Ecological intelligence and sourced taxonomic reference module.

Uses the public GBIF Species Match API (no API key required) when online lookup
is enabled, plus a conservative local reference for coarse taxonomic groups.
Never invents habitat, range, conservation status, or migration events.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import requests

from config.settings import settings
from core.contracts import EcologicalContext

# Conservative, factual, coarse-rank reference records (NO fabricated species claims)
LOCAL_TAXON_REFERENCE: Dict[str, Dict[str, Any]] = {
    "bird": {
        "scientific_name": "Aves",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Aves"},
        "habitat": "Global terrestrial, freshwater, and marine habitats (varies widely by species).",
        "distribution": "Worldwide (cosmoplitan class; species-level range requires species ID).",
        "conservation_status": "Varies by species (Least Concern to Critically Endangered on IUCN Red List).",
        "sensitive_location_warning": False,
        "attribution": "Catalogue of Life / GBIF Backbone Taxonomy (class-level summary).",
    },
    "cat": {
        "scientific_name": "Felidae",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Carnivora", "family": "Felidae"},
        "habitat": "Forests, grasslands, mountains, deserts, and human-associated habitats (varies by species).",
        "distribution": "Native across Americas, Africa, Europe, and Asia (excluding domestic cats worldwide).",
        "conservation_status": "Varies by species; many wild felids are threatened and location-sensitive.",
        "sensitive_location_warning": True,
        "attribution": "Catalogue of Life / GBIF Backbone Taxonomy (family-level summary).",
    },
    "dog": {
        "scientific_name": "Canidae",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Carnivora", "family": "Canidae"},
        "habitat": "Grasslands, forests, tundra, deserts, and human-associated landscapes.",
        "distribution": "Global (wild and domestic species).",
        "conservation_status": "Varies by species (verify whether wild canid or domestic dog).",
        "sensitive_location_warning": False,
        "attribution": "Catalogue of Life / GBIF Backbone Taxonomy (family-level summary).",
    },
    "elephant": {
        "scientific_name": "Elephantidae",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Proboscidea", "family": "Elephantidae"},
        "habitat": "Savannas, forests, floodplains, and montane habitats depending on species.",
        "distribution": "Sub-Saharan Africa (Loxodonta) and South/Southeast Asia (Elephas).",
        "conservation_status": "Extant species are classified as Endangered or Critically Endangered (IUCN Red List). Protect exact locations.",
        "sensitive_location_warning": True,
        "attribution": "IUCN Red List / GBIF Backbone Taxonomy (family-level summary).",
    },
    "bear": {
        "scientific_name": "Ursidae",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Carnivora", "family": "Ursidae"},
        "habitat": "Forests, mountains, tundra, and coastal regions depending on species.",
        "distribution": "Americas, Europe, and Asia.",
        "conservation_status": "Varies by species (Least Concern to Vulnerable/Endangered).",
        "sensitive_location_warning": True,
        "attribution": "IUCN Red List / GBIF Backbone Taxonomy (family-level summary).",
    },
    "horse": {
        "scientific_name": "Equidae",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Perissodactyla", "family": "Equidae"},
        "habitat": "Grasslands, steppes, savannas, and domestic pastures.",
        "distribution": "Wild equids in Africa and Asia; domestic horses worldwide.",
        "conservation_status": "Varies by species; wild species are generally threatened.",
        "sensitive_location_warning": False,
        "attribution": "GBIF Backbone Taxonomy (family-level summary).",
    },
    "zebra": {
        "scientific_name": "Equus (subgenus Hippotigris)",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Perissodactyla", "family": "Equidae"},
        "habitat": "African savannas, grasslands, and woodlands.",
        "distribution": "Eastern and Southern Africa.",
        "conservation_status": "Varies by species (Near Threatened to Endangered on IUCN Red List).",
        "sensitive_location_warning": True,
        "attribution": "IUCN Red List / GBIF Backbone Taxonomy.",
    },
    "giraffe": {
        "scientific_name": "Giraffa",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Artiodactyla", "family": "Giraffidae"},
        "habitat": "Savannas, open woodlands, and shrublands.",
        "distribution": "Sub-Saharan Africa.",
        "conservation_status": "Vulnerable at genus assessment level (IUCN; varies by subspecies/species).",
        "sensitive_location_warning": True,
        "attribution": "IUCN Red List / GBIF Backbone Taxonomy.",
    },
    "sheep": {
        "scientific_name": "Caprinae / Bovidae",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Artiodactyla", "family": "Bovidae"},
        "habitat": "Montane grasslands, plateaus, and pastures.",
        "distribution": "Global (domestic); wild caprines mainly Eurasia, North Africa, and North America.",
        "conservation_status": "Verify wild vs. domestic before ecological assessment.",
        "sensitive_location_warning": False,
        "attribution": "GBIF Backbone Taxonomy (subfamily-level summary).",
    },
    "cow": {
        "scientific_name": "Bovinae / Bovidae",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Artiodactyla", "family": "Bovidae"},
        "habitat": "Forests, grasslands, floodplains, and agricultural landscapes.",
        "distribution": "Global (domestic cattle); wild bovines (e.g., gaur, banteng) localized in Asia/Africa.",
        "conservation_status": "Verify wild vs. domestic; wild bovines such as Gaur are Vulnerable (IUCN).",
        "sensitive_location_warning": False,
        "attribution": "GBIF Backbone Taxonomy (subfamily-level summary).",
    },
    "tiger": {
        "scientific_name": "Panthera tigris",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Carnivora", "family": "Felidae", "genus": "Panthera", "species": "tigris"},
        "habitat": "Tropical rainforests, evergreen forests, mangroves, grasslands, and temperate forests.",
        "distribution": "South and Southeast Asia, Russian Far East (fragmented range).",
        "conservation_status": "Endangered (IUCN Red List). Sensitive taxon — mask exact GPS coordinates.",
        "sensitive_location_warning": True,
        "attribution": "IUCN Red List / GBIF Backbone Taxonomy.",
    },
    "lion": {
        "scientific_name": "Panthera leo",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Carnivora", "family": "Felidae", "genus": "Panthera", "species": "leo"},
        "habitat": "Savannas, open woodlands, grasslands, and dry deciduous forest (Gir, India).",
        "distribution": "Sub-Saharan Africa and Gujarat, India.",
        "conservation_status": "Vulnerable (IUCN Red List). Sensitive taxon — protect exact locations.",
        "sensitive_location_warning": True,
        "attribution": "IUCN Red List / GBIF Backbone Taxonomy.",
    },
    "leopard": {
        "scientific_name": "Panthera pardus",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Carnivora", "family": "Felidae", "genus": "Panthera", "species": "pardus"},
        "habitat": "Forests, savannas, mountains, scrublands, and human-edge landscapes.",
        "distribution": "Sub-Saharan Africa and parts of South, Southeast, and East Asia.",
        "conservation_status": "Vulnerable (IUCN Red List). Sensitive taxon — coarsen GPS metadata.",
        "sensitive_location_warning": True,
        "attribution": "IUCN Red List / GBIF Backbone Taxonomy.",
    },
    "african elephant": {
        "scientific_name": "Loxodonta africana",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Proboscidea", "family": "Elephantidae", "genus": "Loxodonta"},
        "habitat": "Savannas, floodplains, woodlands, and forests.",
        "distribution": "Sub-Saharan Africa.",
        "conservation_status": "Endangered (IUCN Red List). Protect exact GPS coordinates.",
        "sensitive_location_warning": True,
        "attribution": "IUCN Red List / GBIF Backbone Taxonomy.",
    },
    "asian elephant": {
        "scientific_name": "Elephas maximus",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Proboscidea", "family": "Elephantidae", "genus": "Elephas"},
        "habitat": "Moist and dry tropical forests, grasslands, and riparian corridors.",
        "distribution": "South and Southeast Asia.",
        "conservation_status": "Endangered (IUCN Red List). Protect exact GPS coordinates.",
        "sensitive_location_warning": True,
        "attribution": "IUCN Red List / GBIF Backbone Taxonomy.",
    },
    "plains zebra": {
        "scientific_name": "Equus quagga",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Perissodactyla", "family": "Equidae", "genus": "Equus"},
        "habitat": "Open grasslands and savanna woodlands.",
        "distribution": "Eastern and Southern Africa.",
        "conservation_status": "Near Threatened (IUCN Red List).",
        "sensitive_location_warning": True,
        "attribution": "IUCN Red List / GBIF Backbone Taxonomy.",
    },
    "deer": {
        "scientific_name": "Cervidae",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia", "order": "Artiodactyla", "family": "Cervidae"},
        "habitat": "Forests, meadows, savannas, swamps, and alpine zones.",
        "distribution": "Americas, Eurasia, and introduced populations globally.",
        "conservation_status": "Varies by species (Least Concern to Endangered on IUCN Red List).",
        "sensitive_location_warning": False,
        "attribution": "Catalogue of Life / GBIF Backbone Taxonomy.",
    },
    "reptile": {
        "scientific_name": "Reptilia",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Reptilia"},
        "habitat": "Diverse terrestrial, freshwater, arboreal, and arid habitats.",
        "distribution": "Global (except Antarctica); exact species verification required.",
        "conservation_status": "Varies widely by species on IUCN Red List.",
        "sensitive_location_warning": False,
        "attribution": "Catalogue of Life / GBIF Backbone Taxonomy (class-level summary).",
    },
    "amphibian": {
        "scientific_name": "Amphibia",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Amphibia"},
        "habitat": "Moist forests, streams, wetlands, vernal pools, and riparian zones.",
        "distribution": "Global temperate and tropical regions.",
        "conservation_status": "Many amphibian species are threatened or declining globally (IUCN Red List).",
        "sensitive_location_warning": False,
        "attribution": "IUCN Red List / GBIF Backbone Taxonomy (class-level summary).",
    },
    "butterfly": {
        "scientific_name": "Papilionoidea / Lepidoptera",
        "taxonomy": {"kingdom": "Animalia", "phylum": "Arthropoda", "class": "Insecta", "order": "Lepidoptera"},
        "habitat": "Meadows, forests, gardens, and flowering corridors.",
        "distribution": "Global.",
        "conservation_status": "Varies by species (verify species-level identification).",
        "sensitive_location_warning": False,
        "attribution": "Catalogue of Life / GBIF Backbone Taxonomy.",
    },
}

_LOCAL_ALIASES: Dict[str, str] = {
    "family cervidae": "deer",
    "mule deer": "deer",
    "chital": "deer",
    "sambar": "deer",
    "panthera tigris": "tiger",
    "panthera leo": "lion",
    "panthera pardus": "leopard",
    "loxodonta africana": "african elephant",
    "elephas maximus": "asian elephant",
    "equus quagga": "plains zebra",
    "chinese monal": "bird",
    "family phasianidae": "bird",
}


def lookup_gbif_taxon(query_name: str, timeout_sec: Optional[int] = None) -> Optional[EcologicalContext]:
    """Query the public GBIF Backbone Taxonomy match endpoint."""
    if not query_name or not settings.enable_online_ecology:
        return None
    timeout = timeout_sec if timeout_sec is not None else settings.gbif_timeout_sec
    try:
        resp = requests.get(
            "https://api.gbif.org/v1/species/match",
            params={"name": query_name, "verbose": "true"},
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("matchType") in (None, "NONE"):
            return None
        taxonomy = {
            rank: str(data[rank])
            for rank in ("kingdom", "phylum", "class", "order", "family", "genus", "species")
            if data.get(rank)
        }
        return EcologicalContext(
            query_name=query_name,
            data_source="GBIF Backbone Taxonomy (live API)",
            is_live_lookup=True,
            scientific_name=data.get("scientificName"),
            canonical_name=data.get("canonicalName"),
            taxonomy=taxonomy,
            habitat=None,  # GBIF species/match does not return habitat text
            distribution=None,
            conservation_status=None,
            sensitive_location_warning=False,
            attribution=(
                "GBIF.org Backbone Taxonomy (https://api.gbif.org/v1/species/match). "
                "Conservation status and habitat require separate IUCN Red List / eBird lookup."
            ),
            notes=f"Match type: {data.get('matchType')} (confidence={data.get('confidence', 'n/a')}).",
        )
    except Exception:
        return None


def get_ecological_context(
    label_or_taxon: str,
    try_live_gbif: bool = True,
    scientific_name: Optional[str] = None,
) -> EcologicalContext:
    """Return sourced ecological context without inventing missing fields."""
    raw_key = label_or_taxon.strip().lower()
    key = _LOCAL_ALIASES.get(raw_key, raw_key)
    sci_key = _LOCAL_ALIASES.get(scientific_name.strip().lower(), "") if scientific_name else ""

    matched_key = key if key in LOCAL_TAXON_REFERENCE else (sci_key if sci_key in LOCAL_TAXON_REFERENCE else "")
    if matched_key:
        ref = LOCAL_TAXON_REFERENCE[matched_key]
        return EcologicalContext(
            query_name=label_or_taxon,
            data_source="Local curated taxonomic reference",
            is_live_lookup=False,
            scientific_name=ref["scientific_name"],
            canonical_name=ref["scientific_name"],
            taxonomy=dict(ref["taxonomy"]),
            habitat=ref["habitat"],
            distribution=ref["distribution"],
            conservation_status=ref["conservation_status"],
            sensitive_location_warning=bool(ref["sensitive_location_warning"]),
            attribution=ref["attribution"],
            notes=(
                "Curated taxon summary only. Do not infer migration, invasion, "
                "or population estimates from a single detection."
            ),
        )

    if try_live_gbif:
        for candidate_query in (scientific_name, label_or_taxon):
            if candidate_query and candidate_query.strip():
                live = lookup_gbif_taxon(candidate_query.strip())
                if live is not None:
                    return live

    return EcologicalContext(
        query_name=label_or_taxon,
        data_source="Unavailable",
        is_live_lookup=False,
        attribution="No verified source record retrieved (GBIF/IUCN/Catalogue of Life/eBird).",
        notes=(
            "Ecological context is unavailable for this query. "
            "Habitat, distribution, and conservation status are intentionally left blank rather than guessed."
        ),
    )


def list_reference_taxa() -> List[Dict[str, Any]]:
    return [{"coarse_label": k, **v} for k, v in sorted(LOCAL_TAXON_REFERENCE.items())]

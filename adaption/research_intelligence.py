"""WILD EXPLORER RESEARCH INTELLIGENCE module.

Connects to Adaption Labs' documented Responses API (`/responses`) when
ADAPTION_API_KEY is configured, and falls back to a strictly grounded local
scientific synthesis when offline or unconfigured.

Never fabricates species identities, sources, coordinates, migration events,
or population estimates. Never consumes API credits unless explicitly invoked
with a valid key.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import requests

from adaption.client import AdaptionClient
from config.settings import settings

RESEARCH_SYSTEM_PROMPT = """You are the WILD EXPLORER RESEARCH INTELLIGENCE analyst.
Strictly obey these rules:
1. Only cite detections, scores, taxonomy, habitat, and history explicitly provided in INPUT_JSON.
2. Separate detection confidence (localization) from species confidence (classification).
3. Explain identification uncertainty honestly; never override UNKNOWN to a guessed species.
4. Do NOT fabricate coordinates, migration events, invasive status, or population changes.
5. Clearly distinguish sourced facts from model-generated interpretations.
6. Return concise structured Markdown covering: Evidence Summary, Uncertainty Analysis,
   Taxonomy & Habitat Context, Historical Comparison, Ecological Anomalies, and Recommended Verification Steps.
"""


def _local_research_synthesis(payload: Dict[str, Any], status: str, error: Optional[str] = None) -> Dict[str, Any]:
    photo = payload.get("photo_analysis") or {}
    audio = payload.get("audio_analysis") or {}
    eco = payload.get("ecological_context") or {}
    history_count = payload.get("historical_observation_count", 0)

    lines: List[str] = [
        "### WILD EXPLORER Research Intelligence Report",
        f"**Engine Status:** `{status}`" + (f" ({error})" if error else ""),
        "",
        "#### 1. Evidence Summary",
    ]
    if photo:
        lines.append(
            f"- **Photo:** `{photo.get('file_name')}` — {photo.get('detected_regions_count', 0)} detected region(s), "
            f"lighting=`{photo.get('lighting_condition', 'unknown')}`, "
            f"status=`{photo.get('identification_status', 'UNKNOWN')}`, "
            f"counts=`{photo.get('species_counts', {})}`."
        )
    if audio:
        lines.append(
            f"- **Audio:** `{audio.get('file_name')}` — {audio.get('duration_sec', 0)}s, "
            f"status=`{audio.get('identification_status', 'UNKNOWN')}` (`{audio.get('model_status', 'n/a')}`)."
        )
    if not photo and not audio:
        lines.append("- No photo or audio evidence supplied in this request.")

    lines.extend(
        [
            "",
            "#### 2. Taxonomy & Habitat Context (Sourced Only)",
            f"- **Source:** {eco.get('data_source', 'Unavailable')}",
            f"- **Scientific name/group:** {eco.get('scientific_name', 'Not resolved')}",
            f"- **Habitat:** {eco.get('habitat') or 'Not retrieved (intentionally left blank)'}",
            f"- **Conservation status:** {eco.get('conservation_status') or 'Not retrieved'}",
            "",
            "#### 3. Historical Context & Anomalies",
            f"- **Matching local historical observations:** {history_count}",
            "- Single or isolated records are **not** sufficient to claim migration, invasion, or local extinction.",
            "",
            "#### 4. Recommended Verification Steps",
            "- Review individual bounding-box crops and low-margin candidates.",
            "- Confirm rare, nocturnal/IR, or threatened wildlife sightings with a taxonomic specialist.",
            "- Record capture timestamp, habitat type, and coarsened region (protect exact coordinates for sensitive species).",
        ]
    )

    return {
        "status": status,
        "endpoint": "local_grounded_fallback",
        "credits_consumed": 0,
        "markdown": "\n".join(lines),
        "error": error,
    }


def _encode_thumbnail_data_url(image_path: Optional[str], max_dim: int = 512) -> Optional[str]:
    """Encode a downscaled JPEG thumbnail for supported Adaption VLM models."""
    if not image_path:
        return None
    try:
        import base64
        from io import BytesIO
        from pathlib import Path
        from PIL import Image

        p = Path(image_path)
        if not p.exists():
            return None
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((max_dim, max_dim))
            buf = BytesIO()
            rgb.save(buf, format="JPEG", quality=82)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def call_adaption_responses_api(
    payload: Dict[str, Any],
    client: Optional[AdaptionClient] = None,
    image_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Send structured biodiversity evidence (and optional accepted photo) to Adaption Labs Responses API."""
    cli = client or AdaptionClient()
    if not cli.is_configured:
        return _local_research_synthesis(payload, status="OFFLINE_NO_API_KEY")

    url = f"{cli.base_url}/responses"
    headers = {
        "Authorization": f"Bearer {cli._api_key}",
        "Content-Type": "application/json",
    }
    text_input = f"INPUT_JSON:\n```json\n{json.dumps(payload, indent=2, ensure_ascii=False, default=str)}\n```"
    data_url = _encode_thumbnail_data_url(image_path)
    if data_url:
        user_input: Any = [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": text_input},
                    {"type": "input_image", "image_url": data_url},
                ],
            }
        ]
    else:
        user_input = text_input

    body = {
        "model": cli.model,
        "instructions": RESEARCH_SYSTEM_PROMPT,
        "input": user_input,
        "store": False,
        "temperature": 0.1,
    }
    try:
        resp = requests.post(url, headers=headers, json=body, timeout=cli.timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        text = data.get("output_text")
        if not text:
            chunks: List[str] = []
            for item in data.get("output", []):
                for c in item.get("content", []):
                    if isinstance(c, dict) and c.get("text"):
                        chunks.append(str(c["text"]))
            text = "\n".join(chunks) or json.dumps(data, indent=2)
        usage = data.get("usage", {})
        return {
            "status": "GENERATED_VIA_ADAPTION_RESPONSES_API",
            "endpoint": url,
            "multimodal_image_sent": bool(data_url),
            "credits_consumed": usage.get("total_tokens", "reported_by_dashboard"),
            "markdown": text,
            "error": None,
        }
    except Exception as exc:
        return _local_research_synthesis(payload, status="API_ERROR_FALLBACK", error=str(exc))


RESEARCH_WORKFLOWS = {
    "WILDLIFE RESEARCHER": "Interpret animal identification evidence, taxonomy, habitat, range, conservation status, and alternatives.",
    "AUDIO INTERPRETER": "Interpret detected sound events, candidate species, overlapping sound sources, and acoustic uncertainty.",
    "EVIDENCE VERIFIER": "Compare independent photo and audio results; distinguish nearby animals from photographed subjects without inventing metadata.",
    "MEDIA AUTHENTICITY ANALYST": "Explain authenticity-screening signals, warning signs, and provenance limits without claiming forensic certainty.",
    "ECOLOGICAL RESEARCHER": "Compare observations with sourced biodiversity references and highlight unusual detections without unsupported claims.",
    "SCIENTIFIC REPORT GENERATOR": "Generate a structured scientific report with summary, photo/audio findings, authenticity, agreement, taxonomy, ecology, limitations, and sources.",
}


def run_research_workflow(
    workflow_name: str,
    payload: Dict[str, Any],
    client: Optional[AdaptionClient] = None,
    image_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one of the 6 named Adaption AI research workflows."""
    role = workflow_name.strip().upper()
    role_desc = RESEARCH_WORKFLOWS.get(role, RESEARCH_WORKFLOWS["SCIENTIFIC REPORT GENERATOR"])
    enriched = {"workflow_role": role, "workflow_objective": role_desc, **payload}
    out = call_adaption_responses_api(enriched, client=client, image_path=image_path)
    out["workflow"] = role
    return out

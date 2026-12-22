"""High-level observation history helpers built on DatabaseStorage."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

from database.storage import DatabaseStorage


def get_dashboard_metrics(storage: DatabaseStorage) -> Dict[str, Any]:
    counts = storage.summary_counts()
    recent = storage.list_observations(limit=10)
    alerts = storage.list_alerts(limit=10, include_acknowledged=False)

    all_obs = storage.list_observations(limit=500)
    label_counter: Counter[str] = Counter()
    modality_counter: Counter[str] = Counter()
    for obs in all_obs:
        modality_counter[obs["input_type"]] += 1
        label = obs.get("primary_label") or "UNKNOWN"
        if label not in ("NO ANIMAL DETECTED", ""):
            label_counter[label] += 1

    return {
        **counts,
        "recent_observations": recent,
        "active_alerts": alerts,
        "label_distribution": dict(label_counter.most_common(15)),
        "modality_distribution": dict(modality_counter),
    }


def search_observations(
    storage: DatabaseStorage,
    query: str = "",
    input_type: Optional[str] = None,
    only_unknown: bool = False,
    limit: int = 200,
) -> List[Dict[str, Any]]:
    rows = storage.list_observations(limit=limit, input_type=input_type, only_unknown=only_unknown)
    if not query.strip():
        return rows
    q = query.strip().lower()
    return [
        r
        for r in rows
        if q in str(r.get("observation_id", "")).lower()
        or q in str(r.get("file_name", "")).lower()
        or q in str(r.get("primary_label", "")).lower()
        or q in str(r.get("identification_status", "")).lower()
    ]

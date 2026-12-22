"""Open-set unknown observation clustering foundation.

Clusters stored feature vectors from unfamiliar observations using DBSCAN (cosine
distance) to highlight recurring unfamiliar patterns for human investigation.

Important: An unfamiliar cluster is NEVER labeled as a newly discovered species
without formal scientific validation.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.cluster import DBSCAN


def cluster_unknown_observations(
    records: List[Dict[str, Any]],
    eps: float = 0.25,
    min_samples: int = 2,
) -> Dict[str, Any]:
    """Cluster unknown observation feature vectors of matching dimensionality.

    Returns summary stats, cluster descriptions, and investigation priority labels.
    """
    if not records:
        return {
            "total_records": 0,
            "clusters": [],
            "unclustered_count": 0,
            "method": "DBSCAN (cosine distance)",
            "note": "No unfamiliar observations stored yet. Analyze photos or audio to populate this view.",
        }

    # Group by (modality, vector_length) so image and audio vectors are never mixed
    grouped: Dict[tuple, List[Dict[str, Any]]] = {}
    for rec in records:
        vec = rec.get("feature_vector") or []
        if len(vec) < 3:
            continue
        key = (rec.get("modality", "unknown"), len(vec))
        grouped.setdefault(key, []).append(rec)

    clusters_out: List[Dict[str, Any]] = []
    unclustered = 0
    cluster_counter = 1

    for (modality, dim), group in grouped.items():
        if len(group) < min_samples:
            unclustered += len(group)
            continue

        mat = np.array([g["feature_vector"] for g in group], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms < 1e-8] = 1.0
        mat = mat / norms

        model = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
        labels = model.fit_predict(mat)

        unique_labels = sorted(set(labels))
        for lbl in unique_labels:
            members = [group[i] for i in range(len(group)) if labels[i] == lbl]
            if lbl == -1:
                unclustered += len(members)
                continue

            bio_count = sum(1 for m in members if m.get("category") != "environmental_noise")
            if bio_count >= 4:
                priority = "HIGH"
            elif bio_count >= 2:
                priority = "MEDIUM"
            else:
                priority = "LOW"

            hints = sorted({m.get("label_hint") or "unlabeled" for m in members})
            clusters_out.append(
                {
                    "cluster_id": f"PAT-{cluster_counter:03d}",
                    "modality": modality,
                    "feature_dim": dim,
                    "size": len(members),
                    "biological_members": bio_count,
                    "priority": priority,
                    "label_hints": hints,
                    "observation_ids": [m["observation_id"] for m in members],
                    "interpretation": (
                        f"Recurring {modality} pattern across {len(members)} unfamiliar observation(s). "
                        "Requires expert review — NOT a verified new species."
                    ),
                }
            )
            cluster_counter += 1

    return {
        "total_records": len(records),
        "clusters": clusters_out,
        "unclustered_count": unclustered,
        "method": f"DBSCAN (cosine metric, eps={eps}, min_samples={min_samples})",
        "note": (
            "Clusters represent similarity in lightweight CPU feature space "
            "(HSV+gradient descriptors for images, spectral descriptors for audio). "
            "Not a claim of taxonomic novelty."
        ),
    }

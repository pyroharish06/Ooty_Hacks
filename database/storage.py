"""Lightweight SQLite persistence layer for WILD EXPLORER AI.

Stores real observations, unknown observation feature vectors for clustering,
and generated alerts. Never stores API keys or unmasked sensitive coordinates.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.settings import settings
from core.contracts import AlertSeverity, ObservationRecord, utc_now_iso


def mask_coordinates(lat: Optional[float], lon: Optional[float], sensitive: bool = False) -> Optional[str]:
    """Return a privacy-safe coordinate string.

    For sensitive/threatened wildlife, coordinates are rounded to ~10km (0.1 deg)
    or withheld so exact locations are never exposed in logs or dashboards.
    """
    if lat is None or lon is None:
        return None
    if sensitive:
        return f"{lat:.1f}°, {lon:.1f}° (coarsened for species protection)"
    return f"{lat:.2f}°, {lon:.2f}°"


class DatabaseStorage:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS observations (
                    observation_id TEXT PRIMARY KEY,
                    created_at_utc TEXT NOT NULL,
                    input_type TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    file_sha256 TEXT NOT NULL,
                    identification_status TEXT NOT NULL,
                    detected_regions_count INTEGER NOT NULL DEFAULT 0,
                    primary_label TEXT NOT NULL DEFAULT 'UNKNOWN',
                    authenticity_status TEXT NOT NULL DEFAULT 'NOT SCREENED',
                    evidence_match_status TEXT,
                    is_unknown INTEGER NOT NULL DEFAULT 1,
                    is_verified_observation INTEGER NOT NULL DEFAULT 0,
                    verification_status TEXT NOT NULL DEFAULT 'unverified',
                    location_masked TEXT,
                    payload_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_obs_sha256 ON observations(file_sha256);
                CREATE INDEX IF NOT EXISTS idx_obs_created ON observations(created_at_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_obs_unknown ON observations(is_unknown);

                CREATE TABLE IF NOT EXISTS unknown_features (
                    observation_id TEXT PRIMARY KEY,
                    modality TEXT NOT NULL,
                    feature_vector_json TEXT NOT NULL,
                    label_hint TEXT,
                    category TEXT NOT NULL DEFAULT 'unknown_biological',
                    created_at_utc TEXT NOT NULL,
                    FOREIGN KEY (observation_id) REFERENCES observations(observation_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    observation_id TEXT,
                    severity TEXT NOT NULL,
                    category TEXT NOT NULL,
                    message TEXT NOT NULL,
                    acknowledged INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(observations)").fetchall()}
            if "verification_status" not in cols:
                conn.execute(
                    "ALTER TABLE observations ADD COLUMN verification_status TEXT NOT NULL DEFAULT 'unverified'"
                )
            conn.commit()

    def update_verification_status(self, observation_id: str, status: str) -> bool:
        allowed = {"unverified", "expert_confirmed", "rejected", "needs_review"}
        if status not in allowed:
            raise ValueError(f"Invalid verification status '{status}'. Allowed: {sorted(allowed)}")
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE observations
                SET verification_status = ?, is_verified_observation = ?
                WHERE observation_id = ?
                """,
                (status, 1 if status == "expert_confirmed" else 0, observation_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def find_duplicate_by_hash(self, file_sha256: str, input_type: str) -> Optional[Dict[str, Any]]:
        if not file_sha256:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT observation_id, created_at_utc, file_name, primary_label, identification_status
                FROM observations
                WHERE file_sha256 = ? AND input_type = ?
                ORDER BY created_at_utc DESC
                LIMIT 1
                """,
                (file_sha256, input_type),
            ).fetchone()
            return dict(row) if row else None

    def save_observation(self, record: ObservationRecord) -> str:
        payload_json = json.dumps(record.payload, ensure_ascii=False, default=str)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO observations (
                    observation_id, created_at_utc, input_type, file_name, file_sha256,
                    identification_status, detected_regions_count, primary_label,
                    authenticity_status, evidence_match_status, is_unknown,
                    is_verified_observation, location_masked, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.observation_id,
                    record.created_at_utc,
                    record.input_type,
                    record.file_name,
                    record.file_sha256,
                    record.identification_status,
                    int(record.detected_regions_count),
                    record.primary_label,
                    record.authenticity_status,
                    record.evidence_match_status,
                    1 if record.is_unknown else 0,
                    1 if record.is_verified_observation else 0,
                    record.location_masked,
                    payload_json,
                ),
            )
            conn.commit()
        return record.observation_id

    def get_observation(self, observation_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM observations WHERE observation_id = ?", (observation_id,)
            ).fetchone()
            if not row:
                return None
            return self._row_to_dict(row)

    def list_observations(
        self,
        limit: int = 100,
        input_type: Optional[str] = None,
        only_unknown: bool = False,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if input_type:
            clauses.append("input_type = ?")
            params.append(input_type)
        if only_unknown:
            clauses.append("is_unknown = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM observations
                {where}
                ORDER BY created_at_utc DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def delete_observation(self, observation_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM observations WHERE observation_id = ?", (observation_id,)
            )
            conn.execute(
                "DELETE FROM unknown_features WHERE observation_id = ?", (observation_id,)
            )
            conn.commit()
            return cur.rowcount > 0

    def save_unknown_feature(
        self,
        observation_id: str,
        modality: str,
        feature_vector: List[float],
        label_hint: str = "",
        category: str = "unknown_biological",
    ) -> None:
        if not feature_vector:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO unknown_features (
                    observation_id, modality, feature_vector_json, label_hint, category, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    observation_id,
                    modality,
                    json.dumps([float(x) for x in feature_vector]),
                    label_hint,
                    category,
                    utc_now_iso(),
                ),
            )
            conn.commit()

    def list_unknown_features(self, modality: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if modality:
                rows = conn.execute(
                    "SELECT * FROM unknown_features WHERE modality = ? ORDER BY created_at_utc DESC",
                    (modality,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM unknown_features ORDER BY created_at_utc DESC"
                ).fetchall()
            results: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["feature_vector"] = json.loads(d.pop("feature_vector_json"))
                results.append(d)
            return results

    def create_alert(
        self,
        category: str,
        message: str,
        severity: str = AlertSeverity.INFO.value,
        observation_id: Optional[str] = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO alerts (created_at_utc, observation_id, severity, category, message)
                VALUES (?, ?, ?, ?, ?)
                """,
                (utc_now_iso(), observation_id, severity, category, message),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_alerts(self, limit: int = 50, include_acknowledged: bool = True) -> List[Dict[str, Any]]:
        where = "" if include_acknowledged else "WHERE acknowledged = 0"
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM alerts {where} ORDER BY created_at_utc DESC, alert_id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def acknowledge_alert(self, alert_id: int) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE alerts SET acknowledged = 1 WHERE alert_id = ?", (int(alert_id),))
            conn.commit()

    def summary_counts(self) -> Dict[str, int]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
            regions = conn.execute(
                "SELECT COALESCE(SUM(detected_regions_count), 0) FROM observations"
            ).fetchone()[0]
            unknowns = conn.execute(
                "SELECT COUNT(*) FROM observations WHERE is_unknown = 1"
            ).fetchone()[0]
            identified_labels = conn.execute(
                """
                SELECT COUNT(DISTINCT primary_label) FROM observations
                WHERE is_unknown = 0
                  AND primary_label NOT IN ('UNKNOWN', 'NO ANIMAL DETECTED', 'ENVIRONMENTAL / NON-BIOLOGICAL SOUND', '')
                """
            ).fetchone()[0]
            open_alerts = conn.execute(
                "SELECT COUNT(*) FROM alerts WHERE acknowledged = 0"
            ).fetchone()[0]
            return {
                "total_observations": int(total),
                "detected_regions": int(regions),
                "identified_labels": int(identified_labels),
                "unknown_observations": int(unknowns),
                "open_alerts": int(open_alerts),
            }

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["is_unknown"] = bool(d["is_unknown"])
        d["is_verified_observation"] = bool(d["is_verified_observation"])
        try:
            d["payload"] = json.loads(d.pop("payload_json"))
        except Exception:
            d["payload"] = {}
        return d

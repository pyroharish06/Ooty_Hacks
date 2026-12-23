"""Tests for SQLite storage, privacy masking, duplicate detection, alerts, and DBSCAN clustering."""

from pathlib import Path

from core.contracts import AlertSeverity, ObservationRecord
from core.novelty_detection import cluster_unknown_observations
from database.storage import DatabaseStorage, mask_coordinates


def test_mask_coordinates():
    assert mask_coordinates(None, None) is None
    assert "coarsened" in (mask_coordinates(11.4123, 76.7012, sensitive=True) or "")
    assert mask_coordinates(11.4123, 76.7012, sensitive=False) == "11.41°, 76.70°"


def test_sqlite_save_query_duplicate_delete(tmp_path: Path):
    db = DatabaseStorage(tmp_path / "test.db")
    rec = ObservationRecord(
        observation_id="IMG-TEST01",
        created_at_utc="2026-12-22T00:00:00+00:00",
        input_type="photo",
        file_name="owl.jpg",
        file_sha256="deadbeef1234",
        identification_status="UNKNOWN / UNIDENTIFIED WILDLIFE",
        detected_regions_count=2,
        primary_label="bird",
        is_unknown=True,
        payload={"sample": True},
    )
    db.save_observation(rec)

    dup = db.find_duplicate_by_hash("deadbeef1234", "photo")
    assert dup is not None
    assert dup["observation_id"] == "IMG-TEST01"

    counts = db.summary_counts()
    assert counts["total_observations"] == 1
    assert counts["detected_regions"] == 2
    assert counts["unknown_observations"] == 1

    alert_id = db.create_alert("Review", "Needs check", AlertSeverity.WARNING.value, "IMG-TEST01")
    assert alert_id > 0
    assert len(db.list_alerts(include_acknowledged=False)) == 1
    db.acknowledge_alert(alert_id)
    assert len(db.list_alerts(include_acknowledged=False)) == 0

    assert db.update_verification_status("IMG-TEST01", "expert_confirmed") is True
    assert db.get_observation("IMG-TEST01")["verification_status"] == "expert_confirmed"

    assert db.delete_observation("IMG-TEST01") is True
    assert db.get_observation("IMG-TEST01") is None


def test_dbscan_clustering_groups_similar_vectors():
    records = [
        {"observation_id": "U1", "modality": "audio", "feature_vector": [0.9, 0.1, 0.0, 0.0], "category": "unknown_biological", "label_hint": "call_a"},
        {"observation_id": "U2", "modality": "audio", "feature_vector": [0.89, 0.12, 0.0, 0.0], "category": "unknown_biological", "label_hint": "call_a"},
        {"observation_id": "U3", "modality": "audio", "feature_vector": [0.0, 0.0, 0.1, 0.99], "category": "unknown_biological", "label_hint": "call_b"},
    ]
    res = cluster_unknown_observations(records, eps=0.2, min_samples=2)
    assert res["total_records"] == 3
    assert len(res["clusters"]) == 1
    assert res["clusters"][0]["size"] == 2
    assert res["unclustered_count"] == 1

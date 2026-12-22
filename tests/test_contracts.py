"""Tests for core data contracts and honesty guarantees."""

from core.contracts import (
    AnimalDetection,
    BoundingBox,
    IdentificationStatus,
    SpeciesCandidate,
)


def test_bounding_box_validity():
    box = BoundingBox(10.0, 20.0, 110.0, 220.0)
    assert box.width == 100.0
    assert box.height == 200.0
    assert box.area == 20000.0
    assert box.is_valid(640, 480)
    assert not box.is_valid(50, 50)

    bad = BoundingBox(100.0, 20.0, 50.0, 200.0)
    assert not bad.is_valid(640, 480)


def test_species_candidate_not_calibrated_by_default():
    cand = SpeciesCandidate(common_name="Bird (unspecified species)", scientific_name="Aves")
    assert cand.is_calibrated_probability is False
    d = cand.to_dict()
    assert d["scientific_name"] == "Aves"


def test_animal_detection_serialization():
    det = AnimalDetection(
        region_id=1,
        class_id=14,
        label="bird",
        score=0.81,
        box=BoundingBox(5, 5, 100, 120),
    )
    d = det.to_dict()
    assert d["box"]["x2"] == 100
    assert "unique individual" in d["notes"]
    assert IdentificationStatus.UNKNOWN.value == "UNKNOWN / UNIDENTIFIED WILDLIFE"

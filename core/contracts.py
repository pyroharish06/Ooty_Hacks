"""Typed, JSON-serializable data contracts for WILD EXPLORER AI.

All modules communicate through these contracts so uncertainty, provenance,
model limitations, and honest statuses are preserved end-to-end.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class IdentificationStatus(str, Enum):
    PROVISIONAL = "PROVISIONAL CANDIDATE"
    UNKNOWN = "UNKNOWN / UNIDENTIFIED WILDLIFE"
    NO_ANIMAL_DETECTED = "NO ANIMAL DETECTED"
    MODEL_UNAVAILABLE = "MODEL UNAVAILABLE"
    ENVIRONMENTAL_NOISE = "ENVIRONMENTAL / NON-BIOLOGICAL SOUND"


class AuthenticityCategory(str, Enum):
    LIKELY_REAL = "Likely real photograph"
    POSSIBLY_AI = "Possibly AI-generated"
    POSSIBLY_MANIPULATED = "Possibly manipulated or heavily edited"
    ILLUSTRATION = "Illustration / cartoon / animation / 3D render"
    UNCERTAIN = "Uncertain or insufficient evidence"
    NOT_SCREENED = "NOT SCREENED"
    EXPERIMENTAL = "EXPERIMENTAL SCREENING — manual review recommended"


class EvidenceMatchStatus(str, Enum):
    MATCHING = "MATCHING"
    POSSIBLE_MATCH = "POSSIBLE MATCH"
    MISMATCH = "MISMATCH"
    POSSIBLE_NEARBY_ANIMAL = "POSSIBLE NEARBY ANIMAL"
    UNKNOWN = "UNKNOWN"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT EVIDENCE"


class ConfidenceBand(str, Enum):
    HIGH = "High (detector score — not calibrated species probability)"
    MODERATE = "Moderate"
    LOW = "Low"
    UNAVAILABLE = "Unavailable"


class AlertSeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    HIGH = "HIGH"


class InputType(str, Enum):
    PHOTO = "photo"
    AUDIO = "audio"
    COMBINED = "combined"


@dataclass
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def is_valid(self, img_width: int, img_height: int) -> bool:
        return (
            0 <= self.x1 < self.x2 <= img_width + 1e-3
            and 0 <= self.y1 < self.y2 <= img_height + 1e-3
            and self.width > 0
            and self.height > 0
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SpeciesCandidate:
    common_name: str
    scientific_name: Optional[str] = None
    taxonomic_rank: str = "coarse_group"
    raw_score: Optional[float] = None
    score_type: str = "detector_confidence"
    source_model: str = "unknown"
    evidence: str = ""
    is_calibrated_probability: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnimalDetection:
    region_id: int
    class_id: int
    label: str
    score: float
    box: BoundingBox
    is_animal: bool = True
    is_partial_or_edge: bool = False
    taxonomy_hint: str = ""
    notes: str = "Detected region — does not guarantee a unique individual."

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["box"] = self.box.to_dict()
        return d


@dataclass
class ImageQualityReport:
    width: int
    height: int
    brightness_mean: float
    contrast_std: float
    blur_laplacian_var: float
    is_dark: bool
    is_blurry: bool
    is_grayscale_or_ir_like: bool
    enhancements_applied: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AuthenticityAssessment:
    status: str  # AuthenticityCategory value
    screening_mode: str  # "EXPERIMENTAL" | "NOT_SCREENED"
    reason: str
    signals: Dict[str, Any] = field(default_factory=dict)
    should_count_as_verified_observation: bool = True
    requires_manual_review: bool = False
    disclaimer: str = (
        "Heuristic/experimental screening only. Do NOT treat as forensic certainty. "
        "Night, infrared, and compressed wildlife photos are never automatically rejected."
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ImageAnalysisResult:
    observation_id: str
    file_name: str
    file_sha256: str
    timestamp_utc: str
    model_name: str
    model_status: str  # "READY" | "UNAVAILABLE"
    model_license: str
    detected_regions_count: int
    detections: List[AnimalDetection] = field(default_factory=list)
    non_animal_detections_count: int = 0
    species_candidates: List[SpeciesCandidate] = field(default_factory=list)
    identification_status: str = IdentificationStatus.UNKNOWN.value
    uncertainty_explanation: str = ""
    verification_suggestions: List[str] = field(default_factory=list)
    quality: Optional[ImageQualityReport] = None
    authenticity: Optional[AuthenticityAssessment] = None
    annotated_image_path: Optional[str] = None
    original_image_path: Optional[str] = None
    species_counts: Dict[str, int] = field(default_factory=dict)
    lighting_condition: str = "unknown"
    unknown_crop_paths: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    feature_vector: List[float] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "file_name": self.file_name,
            "file_sha256": self.file_sha256,
            "timestamp_utc": self.timestamp_utc,
            "model_name": self.model_name,
            "model_status": self.model_status,
            "model_license": self.model_license,
            "detected_regions_count": self.detected_regions_count,
            "detections": [d.to_dict() for d in self.detections],
            "non_animal_detections_count": self.non_animal_detections_count,
            "species_candidates": [c.to_dict() for c in self.species_candidates],
            "identification_status": self.identification_status,
            "uncertainty_explanation": self.uncertainty_explanation,
            "verification_suggestions": list(self.verification_suggestions),
            "quality": self.quality.to_dict() if self.quality else None,
            "authenticity": self.authenticity.to_dict() if self.authenticity else None,
            "annotated_image_path": self.annotated_image_path,
            "original_image_path": self.original_image_path,
            "species_counts": dict(self.species_counts),
            "lighting_condition": self.lighting_condition,
            "unknown_crop_paths": list(self.unknown_crop_paths),
            "metadata": dict(self.metadata),
            "feature_vector": list(self.feature_vector),
            "errors": list(self.errors),
        }


@dataclass
class SoundEvent:
    label: str
    category: str  # "biological" | "environmental_noise" | "unknown_biological"
    start_sec: float
    end_sec: float
    raw_score: Optional[float]
    source_model: str
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AudioAnalysisResult:
    observation_id: str
    file_name: str
    file_sha256: str
    timestamp_utc: str
    duration_sec: float
    sample_rate: int
    channels: int
    model_name: str
    model_status: str  # "READY" | "LIMITED_DSP_ONLY" | "UNAVAILABLE"
    identification_status: str = IdentificationStatus.UNKNOWN.value
    sound_events: List[SoundEvent] = field(default_factory=list)
    species_candidates: List[SpeciesCandidate] = field(default_factory=list)
    environmental_sounds: List[str] = field(default_factory=list)
    acoustic_features: Dict[str, float] = field(default_factory=dict)
    feature_vector: List[float] = field(default_factory=list)
    uncertainty_explanation: str = ""
    limitations: List[str] = field(default_factory=list)
    audio_file_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "file_name": self.file_name,
            "file_sha256": self.file_sha256,
            "timestamp_utc": self.timestamp_utc,
            "duration_sec": self.duration_sec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "model_name": self.model_name,
            "model_status": self.model_status,
            "identification_status": self.identification_status,
            "sound_events": [e.to_dict() for e in self.sound_events],
            "species_candidates": [c.to_dict() for c in self.species_candidates],
            "environmental_sounds": list(self.environmental_sounds),
            "acoustic_features": dict(self.acoustic_features),
            "feature_vector": list(self.feature_vector),
            "uncertainty_explanation": self.uncertainty_explanation,
            "limitations": list(self.limitations),
            "audio_file_path": self.audio_file_path,
            "metadata": dict(self.metadata),
            "errors": list(self.errors),
        }


@dataclass
class EcologicalContext:
    query_name: str
    data_source: str
    is_live_lookup: bool
    scientific_name: Optional[str] = None
    canonical_name: Optional[str] = None
    taxonomy: Dict[str, str] = field(default_factory=dict)
    habitat: Optional[str] = None
    distribution: Optional[str] = None
    conservation_status: Optional[str] = None
    sensitive_location_warning: bool = False
    predator_prey_context: Optional[str] = None
    attribution: str = ""
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceComparison:
    status: str  # EvidenceMatchStatus value
    photo_summary: str
    audio_summary: str
    explanation: str
    matching_signals: List[str] = field(default_factory=list)
    conflicting_signals: List[str] = field(default_factory=list)
    metadata_used: Dict[str, Any] = field(default_factory=dict)
    missing_metadata: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AdaptionReport:
    status: str  # "GENERATED" | "UNAVAILABLE_NO_API_KEY" | "API_ERROR"
    model_used: str
    observation_summary: str
    species_candidate_explanation: str
    evidence_interpretation: str
    uncertainty_explanation: str
    conflicting_evidence_analysis: str
    ecological_context_summary: str
    verification_steps: List[str] = field(default_factory=list)
    investigation_priority: str = "LOW"
    structured_report_markdown: str = ""
    disclaimer: str = (
        "Generated strictly from supplied model outputs and sourced context. "
        "Does not invent species IDs, probabilities, locations, or ecological facts."
    )
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ObservationRecord:
    observation_id: str
    created_at_utc: str
    input_type: str
    file_name: str
    file_sha256: str
    identification_status: str
    detected_regions_count: int = 0
    primary_label: str = "UNKNOWN"
    authenticity_status: str = AuthenticityCategory.NOT_SCREENED.value
    evidence_match_status: Optional[str] = None
    is_unknown: bool = True
    is_verified_observation: bool = False
    location_masked: Optional[str] = None
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

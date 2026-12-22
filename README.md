# WILDWATCH AI

**Global Biodiversity Discovery & Wildlife Monitoring**  
*Ooty Hacks 2026 | Mission 02: Beyond the Canopy*

WILDWATCH AI is a scientifically responsible, CPU-friendly multimodal biodiversity discovery platform built with **Streamlit**, **ONNX Runtime (CPU)**, **SciPy**, **scikit-learn**, and **SQLite**—no GPU or PyTorch required.

---

## Problem Statement

Modern camera traps and passive acoustic monitors collect massive volumes of wildlife media, yet:
1. Off-the-shelf detectors often overclaim coarse labels (e.g., `"bird"`) as exact species.
2. Unfamiliar, nocturnal, blurry, or out-of-distribution observations are forced into known classes instead of flagged for review.
3. Visual and acoustic evidence are rarely compared independently.
4. AI-generated/illustrated images and sensitive endangered-species coordinates pose real scientific and conservation risks.

## Solution & Architecture

```mermaid
flowchart LR
    U[Uploaded Photo / Audio] --> V[Validation & SHA-256 Hash]
    V --> P[Photo Pipeline: Quality + CLAHE/Gamma + ONNX YOLO CPU]
    V --> A[Audio Pipeline: SoundFile + SciPy STFT/Welch DSP]
    P --> S[Honest Species Candidate Ranking]
    P --> AU[Experimental Authenticity Screening]
    P --> F[Independent Evidence Comparison]
    A --> F
    S --> E[Ecological Context: Local + Live GBIF]
    F --> R[Adaption AI Report + Grounded Fallback]
    P --> DB[(SQLite: Observations, Unknown Vectors, Alerts)]
    A --> DB
    DB --> CL[DBSCAN Unknown Pattern Clustering]
    DB --> UI[10-Section Streamlit Dashboard]
```

## Key Features

1. **Photo Analysis (Highest Priority):** Real ONNX Runtime CPU animal detection (`yolo11n.onnx` preferred / `yolov8n.onnx` verified fallback), bounding boxes, region counts, original vs. annotated views, conservative CLAHE/gamma enhancement for dark/night frames, and honest `UNKNOWN / UNIDENTIFIED WILDLIFE` handling.
2. **Image Authenticity Screening:** Separate `EXPERIMENTAL` screening inspecting embedded generative-AI metadata and flat-shading/saturation cues. Night/IR images are never auto-rejected.
3. **Audio Analysis:** Playback, waveform & STFT spectrogram rendering, bioacoustic band energy ratios, environmental noise screening, and transparent `LIMITED_DSP_ONLY` reporting when neural audio models (`yamnet.onnx` / BirdNET) are not installed.
4. **Combined Photo + Audio Comparison:** Independent analysis followed by verdict (`MATCHING`, `POSSIBLE MATCH`, `MISMATCH`, `POSSIBLE NEARBY ANIMAL`, `UNKNOWN`, `INSUFFICIENT EVIDENCE`) with optional timestamp metadata alignment.
5. **Ecological Intelligence:** Live public **GBIF Backbone Taxonomy** lookup plus conservative coarse-taxon reference records (with IUCN/GBIF/Catalogue of Life attribution).
6. **Unknown Pattern Discovery:** `DBSCAN` cosine clustering on lightweight CPU feature vectors stored from unfamiliar observations.
7. **Adaption AI Integration:** Reads `ADAPTION_API_KEY` from environment variables or Streamlit secrets (never hardcoded). Gracefully degrades to a strictly grounded local Markdown report when no key is set.
8. **Persistence & Privacy:** SQLite database (`data/wildwatch.db`) storing real observations only—no fabricated dashboard records. Sensitive taxon coordinates are coarsened.

## Installation & Setup (CPU / Intel i3 Friendly)

```bash
git clone <your-repo-url>
cd Ooty_Hacks
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Optional environment variables in `.env`:
- `ADAPTION_API_KEY` — Enables live Adaption AI report generation.
- `WILDWATCH_AUTO_DOWNLOAD_MODELS=true` — Downloads verified `yolov8n.onnx` (~13 MB) into `models/` on first run.

## Run the Application

```bash
streamlit run app.py
```

## Run Tests

```bash
pytest -v
python3 -m compileall -q app.py config core image audio multimodal adaption database dashboard tests
```

## Models, Sources & Licenses

| Component | Artifact | Role | License |
|---|---|---|---|
| Animal Detector | `models/yolov8n.onnx` (or `yolo11n.onnx`) | Detects 10 coarse COCO animal classes via ONNX Runtime CPU | Ultralytics AGPL-3.0 (or Enterprise); COCO annotations CC BY 4.0 |
| Audio Class Map | `models/yamnet_class_map.csv` | AudioSet class labels for optional YAMNet ONNX | Apache-2.0 (`tensorflow/models`) |
| Taxonomy Lookup | GBIF Species Match API | Live taxonomic backbone lookup (no key) | CC BY 4.0 / GBIF Terms |

See [`models/README.md`](models/README.md) for checksums and optional extensions.

## Current Limitations & Capability Status

- **Implemented & Tested:** ONNX Runtime CPU animal detection, image quality/enhancement, honest species candidate ranking, audio DSP/waveform/spectrogram, multimodal evidence comparison, SQLite history & alerts, DBSCAN unknown clustering, GBIF lookup, Adaption AI integration with fallback.
- **Experimental:** Image authenticity screening (metadata + heuristic cues only; not forensic certainty).
- **Optional / Not Bundled:** BioCLIP fine-grained species classifier, BirdNET bird-call classifier, YAMNet ONNX weights.
- **Scientific Guardrail:** Coarse detector labels (`bird`, `cat`, etc.) are never promoted to exact species names, single detections never claim new species discoveries, and camera-trap counts are never treated as population estimates.

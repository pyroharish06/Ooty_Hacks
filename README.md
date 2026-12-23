# WILD EXPLORER AI

**Global Biodiversity Discovery & Wildlife Intelligence Platform**  
*Ooty Hacks 2026 | Mission 02: Beyond the Canopy + 12th-Hour Bonus Mission: THE GHOST POPULATION*

**WILD EXPLORER AI** is a scientifically responsible, CPU-friendly multimodal biodiversity discovery platform built with **Streamlit**, **ONNX Runtime (CPU)**, **SciPy**, **scikit-learn**, and **SQLite**—no GPU or PyTorch required.

---

## Navigation & Primary Experience

1. **PHOTO ANALYSIS** *(Primary Landing Page)* — Drag-and-drop upload, original image preview, `Analyze Photo` button, multi-animal ONNX YOLO detection, 88-taxon zero-shot CLIP candidate ranking with margin-based `UNKNOWN WILDLIFE` abstention gate, IR/night-vision detection, conservative CLAHE/gamma enhancement, experimental authenticity screening, ecological context, and Adaption AI reports.
2. **AUDIO ANALYSIS** — Playback, waveform & STFT spectrogram, bioacoustic band energy ratios, environmental noise screening, and transparent `LIMITED_DSP_ONLY` capability reporting.
3. **COMBINED ANALYSIS** — Independent photo + audio evaluation (`MATCHING`, `POSSIBLE MATCH`, `MISMATCH`, `POSSIBLE NEARBY ANIMAL`, `UNKNOWN`, `INSUFFICIENT EVIDENCE`).
4. **THE GHOST POPULATION** *(Bonus Mission)* — Offline sampling-bias correction over the 6 supplied CSV files (`data/ghost_population/`), strict `CAL`/`BLIND` separation, 5-fold `GroupKFold` occupancy probability (`W0`–`W3`), genuine local species loss vs. misleading trend classification, uncertainty quantification, and 30-unit field-verification budget optimization (≥ 2 sites per region) with CSV export.
5. **BIODIVERSITY MONITORING** — Live SQLite KPIs, active alerts manager, and modality/label distributions (zero fabricated data).
6. **UNKNOWN OBSERVATIONS** — `DBSCAN` cosine clustering on lightweight CPU feature vectors from unfamiliar observations.
7. **OBSERVATION HISTORY** — Search, filter, inspect JSON payloads, and delete real SQLite records.
8. **SPECIES DATABASE** — Bundled coarse-taxon reference records and optional live GBIF Backbone Taxonomy lookup.
9. **ABOUT** — Live runtime diagnostics for ONNX detector, 88-taxon CLIP classifier, audio engine, and Adaption AI.

## System Architecture

```mermaid
flowchart LR
    U[Uploaded Photo / Audio] --> V[Validation & SHA-256 Hash]
    V --> P[Photo Pipeline: Quality + CLAHE/Gamma + ONNX YOLO CPU]
    P --> CLF[88-Taxon CLIP INT8 ONNX + Margin Abstention Gate]
    V --> A[Audio Pipeline: SoundFile + SciPy STFT/Welch DSP]
    P --> AU[Experimental Authenticity Screening]
    CLF --> F[Independent Evidence Comparison]
    A --> F
    CLF --> E[Ecological Context: Local + Live GBIF]
    F --> R[Adaption AI Report + Grounded Fallback]
    P --> DB[(SQLite: Observations, Unknown Vectors, Alerts)]
    A --> DB
    DB --> CL[DBSCAN Unknown Pattern Clustering]
    GP[(Ghost Population CSVs)] --> GPE[Offline Bias-Correction + 30-Unit Optimizer]
    DB --> UI[WILD EXPLORER AI — 9-Section Streamlit App]
    GPE --> UI
```

## Installation & Setup (CPU / Intel i3 Friendly)

```bash
git clone <your-repo-url>
cd Ooty_Hacks
git fetch origin && git checkout wildwatch-final-submission
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Optional environment variables in `.env`:
- `ADAPTION_API_KEY` — Enables live Adaption AI report generation.
- `WILDWATCH_AUTO_DOWNLOAD_MODELS=true` — Automatically downloads verified `yolov8n.onnx` (~13 MB) and `clip_vision_int8.onnx` (~85 MB) into `models/` on first run. *(Internal environment variable names retain the `WILDWATCH_*` prefix for backward compatibility.)*

## Run the Application

```bash
streamlit run app.py --server.port 8501 --server.headless true
```

## Run Tests

```bash
python3 -m compileall -q app.py config core image audio multimodal adaption database dashboard tests
pytest -v
```

## Models, Sources & Licenses

| Component | Artifact | Role | License |
|---|---|---|---|
| Animal Detector | `models/yolov8n.onnx` (or `yolo11n.onnx`) | Localizes 10 coarse COCO animal regions via ONNX Runtime CPU | Ultralytics AGPL-3.0 (or Enterprise); COCO CC BY 4.0 |
| Wildlife Classifier | `models/clip_vision_int8.onnx` + `data/wildlife_clip_catalog.npz` | Zero-shot ranking over 88 common global & Indian wildlife taxa (with abstention gate) | OpenAI CLIP ViT-B/32 (MIT License) |
| Audio Class Map | `models/yamnet_class_map.csv` | AudioSet class labels for optional YAMNet ONNX | Apache-2.0 (`tensorflow/models`) |
| Taxonomy Lookup | GBIF Species Match API | Live taxonomic backbone lookup (no key) | CC BY 4.0 / GBIF Terms |

See [`models/README.md`](models/README.md) for checksums and [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) for scientific guardrails.

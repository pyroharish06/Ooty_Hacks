# WILD EXPLORER AI

**Global Biodiversity Discovery & Wildlife Intelligence Platform**  
*Ooty Hacks 2026 | Mission 02: Beyond the Canopy + 12th-Hour Bonus Mission: THE GHOST POPULATION*

**WILD EXPLORER AI** is a scientifically responsible, CPU-first multimodal biodiversity discovery platform built with **Streamlit**, **ONNX Runtime (CPU)**, **SciPy**, **scikit-learn**, **SQLite**, and **Adaption Labs AI**—no GPU or PyTorch required.

---

## Navigation & Workflows (11 Sections)

1. **PHOTO ANALYSIS** *(Primary Landing Page)* — Drag-and-drop upload, `Analyze Photo` button, pre-pipeline **3-layer Media Authenticity Gate**, **Stage A** (`MegaDetector V6`) animal localization, **Stage B** (`Google SpeciesNet v4.0.3b`, 2,498 wildlife taxa + `CLIP ViT-B/32 INT8` macro fallback), **Stage C** per-crop classification, taxonomic roll-up, total & species-wise counts, separate detection vs. species confidence, unknown crop saving, lighting/condition detection (`daylight`, `low_light_night`, `extremely_dark`, `infrared_or_monochrome`, `thermal_style`, `blurry`, `haze_fog_rain`), conservative `gamma + CLAHE` comparison, ecological context, and Adaption Labs AI reports.
2. **SOUND ANALYSIS** — Audio player, waveform + STFT spectrogram, real **YAMNet ONNX** (`AudioSet-521`, 16 kHz mono) timestamped overlapping sound events mapped into a curated wildlife catalogue (mammals, birds, amphibians, insects, environmental noise), with transparent SciPy DSP fallback.
3. **PHOTO + AUDIO VERIFICATION** — Independent photo and audio analysis followed by structured semantic comparison (`MATCHING`, `POSSIBLE MATCH`, `MISMATCH`, `POSSIBLE NEARBY ANIMAL`, `UNKNOWN`, `INSUFFICIENT EVIDENCE`). Never labels a mismatch as fake media.
4. **MEDIA AUTHENTICITY CHECK** — Dedicated provenance/metadata, 9-category CLIP visual-style ensemble, and texture/palette screening (`REAL_PHOTOGRAPH_LIKELY`, `AI_GENERATED_POSSIBLE`, `CARTOON_OR_ILLUSTRATION`, `HEAVILY_MANIPULATED_POSSIBLE`, `UNCERTAIN`).
5. **THE GHOST POPULATION** *(Bonus Mission)* — 100% offline sampling-bias correction over the 6 supplied CSV files (`data/ghost_population/`), strict `CAL` (60) / `BLIND` (60) separation, 5-fold `GroupKFold` occupancy probability (`W0`–`W3`), genuine local species loss vs. misleading trend classification, uncertainty quantification, and **30-unit field-verification budget optimization** (≥ 2 sites per region) with CSV export.
6. **BIODIVERSITY MONITORING** — Live SQLite KPIs, active alerts manager, and modality/label distributions (zero fabricated data).
7. **UNKNOWN OBSERVATIONS** — `DBSCAN` cosine clustering on lightweight CPU feature vectors from unfamiliar observations.
8. **OBSERVATION HISTORY** — Search, filter, inspect JSON payloads, update expert verification status (`unverified`, `needs_review`, `expert_confirmed`, `rejected`), and delete real SQLite records.
9. **SPECIES DATABASE** — Bundled coarse-taxon reference records and optional live **GBIF Backbone Taxonomy** lookup.
10. **SCIENTIFIC VALIDATION** — Displays real measured outputs from `docs/VALIDATION_REPORT.json` and `docs/ADAPTION_EXPERIMENTS.json` (zero fabricated accuracy claims).
11. **ABOUT** — Live runtime diagnostics for MegaDetector V6, SpeciesNet v4.0.3b, CLIP fallback, fallback YOLO, audio engine, and Adaption Labs AI connection status.

---

## System Architecture

```mermaid
flowchart LR
    U[Uploaded Photo / Audio] --> V[Validation & SHA-256 Hash]
    V --> AG["3-Layer Media Authenticity Gate<br/>(EXIF + 9-Cat CLIP + Texture Cues)"]
    AG -->|CARTOON_OR_ILLUSTRATION| REJ["REJECTED Immediately<br/>(Stops before detection & Adaption)"]
    AG -->|Accepted| SA["Stage A: MegaDetector V6 ONNX<br/>(animal / person / vehicle)"]
    SA --> SB["Stage B: Google SpeciesNet v4.0.3b ONNX<br/>(2,498 taxa, calibrated softmax)"]
    SB --> CLF["Stage B Fallback: CLIP ViT-B/32 INT8<br/>(88-taxon macro catalog)"]
    V --> YM["Audio: YAMNet ONNX (AudioSet-521)<br/>+ SciPy STFT/Welch DSP"]
    CLF --> F[Independent Photo + Audio Verification]
    YM --> F
    CLF --> E[Ecological Context: Local + Live GBIF]
    F --> R["Adaption Labs AI Responses API<br/>(gemma-4-31b-it + Offline Fallback)"]
    CLF --> DB[(SQLite: Observations, Unknown Crops, Alerts)]
    YM --> DB
    DB --> CL[DBSCAN Unknown Pattern Clustering]
    GP[(Ghost Population CSVs)] --> GPE[Offline Bias-Correction + 30-Unit Optimizer]
    DB --> UI[WILD EXPLORER AI — 11-Section Streamlit App]
    GPE --> UI
```

---

## Media Authenticity Gate (Pre-Pipeline Order)

```text
UPLOAD → FILE VALIDATION → METADATA/PROVENANCE → 9-CATEGORY VISUAL-STYLE GATE
       → AI-GENERATED / EDIT CHECK → WILDLIFE ANALYSIS ONLY IF ACCEPTED
```

- When **`CARTOON_OR_ILLUSTRATION`** is detected (`CARTOON`, `ANIME`, `DIGITAL_ILLUSTRATION`, `DIGITAL_PAINTING`, `3D_ANIMATION`), processing **stops immediately**: MegaDetector V6, SpeciesNet, animal counting, SQLite observation saving, and Adaption AI are **not called**, and the UI displays:
  > `"UPLOAD REJECTED: Cartoon or illustrated images are not accepted. Please upload a genuine wildlife photograph."`
- Genuine dark, night, infrared, grayscale, blurry, and filtered wildlife photographs are protected from cartoon false-rejections.

---

## Models, Artifacts & Licenses

All large `.onnx` weights are excluded from Git via `.gitignore` and auto-downloaded with SHA-256 verification on first run when `WILDWATCH_AUTO_DOWNLOAD_MODELS=true`.

| Stage | Artifact | Size | Role | License |
|---|---|---|---|---|
| **Stage A (Primary)** | `models/megadetector_v6.onnx` | 114 MB | Camera-trap localization (`animal`, `person`, `vehicle`) | AGPL-3.0 |
| **Stage A (Fallback)** | `models/yolov8n.onnx` | 13 MB | Fallback coarse COCO localization | Ultralytics AGPL-3.0 |
| **Stage B (Primary)** | `models/speciesnet_v403b.onnx` + `models/speciesnet_labels.txt` | 214 MB | 2,498 global wildlife taxa, calibrated softmax + taxonomic roll-up | Apache-2.0 |
| **Stage B (Fallback)** | `models/clip_vision_int8.onnx` + `data/wildlife_clip_catalog.npz` | 85 MB | 88-taxon zero-shot macro/non-camera-trap fallback | MIT |
| **Authenticity Style** | `data/authenticity_clip_catalog.npz` (reuses `clip_vision_int8.onnx`) | 17 KB | 9-category prompt-ensembled style comparison | MIT |
| **Audio Events** | `models/yamnet.onnx` + `models/yamnet_class_map.csv` | 16 MB | 521 AudioSet classes, 16 kHz mono, timestamped overlapping events | Apache-2.0 |
| **Taxonomy Lookup** | GBIF Species Match API | Online | Live taxonomic backbone lookup (no API key) | CC BY 4.0 |
| **Research AI** | Adaption Labs Responses API (`gemma-4-31b-it`) | Online | 6 named scientific reasoning workflows + grounded offline fallback | Adaption Labs |

See [`models/README.md`](models/README.md) for SHA-256 checksums, [`data/README.md`](data/README.md) for data tracking, and [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) for scientific guardrails.

---

## Adaption Labs AI Integration

Configure credentials securely in `.env` (never commit `.env` to Git):

```env
ADAPTION_API_KEY=your_key_here
ADAPTION_API_BASE_URL=https://api.prod.adaptionlabs.ai/api/v1
ADAPTION_MODEL=gemma-4-31b-it
```

On **Streamlit Community Cloud**, set the same values under **App Settings → Secrets**.

Implemented modules:
- [`adaption/research_intelligence.py`](adaption/research_intelligence.py) — Responses API (`/responses`) with 6 named workflows: `WILDLIFE RESEARCHER`, `AUDIO INTERPRETER`, `EVIDENCE VERIFIER`, `MEDIA AUTHENTICITY ANALYST`, `ECOLOGICAL RESEARCHER`, and `SCIENTIFIC REPORT GENERATOR`.
- [`adaption/adaptive_data.py`](adaption/adaptive_data.py) — Offline dataset quality auditor (duplicates, nulls, imbalance, synthetic-data tagging).
- [`data/adaption_training_examples.jsonl`](data/adaption_training_examples.jsonl) — 10-scenario curated training draft (`expert_reviewed: false`).
- If `ADAPTION_API_KEY` is missing or unreachable, all workflows fall back cleanly to zero-credit grounded local reports.

---

## Installation & Quick Start (Local / GitHub Codespaces)

```bash
git clone https://github.com/pyroharish06/Ooty_Hacks.git
cd Ooty_Hacks
git fetch origin && git checkout wildwatch-final-submission
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp -n .env.example .env
```

Launch the app:

```bash
python3 -m streamlit run app.py --server.port 8501 --server.headless true
```

*(In GitHub Codespaces, open the **Ports** tab and click the preview icon next to port **`8501`**.)*

Verify Adaption Labs API connectivity (without printing your key):

```bash
python3 -c "from adaption.client import AdaptionClient; import requests; c=AdaptionClient(); print('Configured:', c.is_configured, '| Model:', c.model); r=requests.get(f'{c.base_url}/models', headers={'Authorization': f'Bearer {c._api_key}'}, timeout=10) if c.is_configured else None; print('HTTP Status:', r.status_code if r else 'Skipped')"
```

---

## Automated Testing & Benchmarks

```bash
python3 -m compileall -q app.py adaption audio config core dashboard database image multimodal scripts tests
pytest -v
PYTHONPATH=. python3 scripts/run_autoscientist_experiments.py
PYTHONPATH=. python3 scripts/run_validation_benchmark.py
PYTHONPATH=. python3 scripts/run_adversarial_eval.py
```

### Latest Measured Results (Verified in Workspace)

| Suite | Result | Report / Details |
|---|---|---|
| **Pytest Regression & Unit Suite** | **`57 / 57 passed`** in `21.81s` (`0` failures) | `tests/` (image, audio, multimodal, DB, Ghost Population, authenticity gate, adversarial) |
| **Five-Pillar Red-Team Lab** | **`27 / 27 passed`** (`100%`) | [`docs/ADVERSARIAL_EVAL_REPORT.json`](docs/ADVERSARIAL_EVAL_REPORT.json) (`PHOTO 10/10`, `AUTH 4/4`, `AUDIO 5/5`, `FUSION 3/3`, `SYSTEM 5/5`) |
| **10-Taxon Vision Benchmark (`n=60`)** | **88.3% det. recall · 85.0% Top-5 · 70.0% Top-1** | [`docs/VALIDATION_REPORT.json`](docs/VALIDATION_REPORT.json) (`day` & `haze_fog_rain` 90.0% Top-1; `ir_monochrome` 100% det. recall) |
| **Multi-Animal Counting** | Elephants **`2/2`** · IR Lionesses **`3/3`** · Composite **`6/6`** | `2 African Elephants + 1 Tiger + 3 Family Cervidae` (`6/6` exact); see [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md) |
| **Media Authenticity Gate** | `0 / 10` real-photo false rejections · `100%` cartoon stop | [`tests/test_authenticity_gate.py`](tests/test_authenticity_gate.py) (mock-verified detectors never called) |
| **Ghost Population (CAL 5-fold `GroupKFold`)** | **ROC-AUC `0.9268` · Brier `0.1060` · F1 `0.8537`** | [`docs/ADAPTION_EXPERIMENTS.json`](docs/ADAPTION_EXPERIMENTS.json) (21 BLIND sites, `30/30` budget) |
| **Adaption Labs Responses API (VLM)** | **`HTTP 200` · Multimodal `gemma-4-31b-it`** | `input_image` verified (`1,677` tokens on Tiger; `703` tokens on `EVIDENCE VERIFIER`) |
| **CPU Resource Profile & UI Health** | **Peak RSS `836.7 MB` · `/_stcore/health` `ok`** | [`TEST_RESULTS.md`](TEST_RESULTS.md), [`MODEL_CARDS.md`](MODEL_CARDS.md), [`RUN_INSTRUCTIONS.md`](RUN_INSTRUCTIONS.md) |

---

## Known Limitations

- **Authenticity screening** combines metadata/EXIF, 9-category CLIP style comparison, and texture cues—it is **not** forensic proof against metadata-stripped photorealistic AI images.
- **Macro amphibians & insects** sit largely outside vertebrate camera-trap detector training (`MegaDetector V6` missed 5/6 `amphibian` condition variants) and rely on whole-image `CLIP-ViT-B/32 INT8` fallback.
- **Severely blurred or occluded IR crops** can degrade per-crop classification confidence even when localization counts are exact (`blurry` Top-1: `30.0%`; IR rear flank on occluded lioness misclassified as `Asian Elephant`).
- **BirdNET** bird-species-level audio model is optional and not bundled; `YAMNet ONNX` provides general AudioSet-521 sound events.


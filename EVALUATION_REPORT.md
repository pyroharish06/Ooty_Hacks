# WILD EXPLORER AI — Evaluation Report

All metrics below are **measured** on this workspace using real CPU-only ONNX Runtime inference (`CPUExecutionProvider`). No fabricated, estimated, or placeholder accuracy values are included.

---

## 1. Six-Condition Wildlife Vision Benchmark (`scripts/run_validation_benchmark.py`)

Pipeline evaluated:
- **Stage A:** Microsoft MegaDetector V6 (`MDV6-yolov10-e`, `megadetector_v6.onnx`)
- **Stage B (Primary):** Google SpeciesNet v4.0.3b (`speciesnet_v403b.onnx`, 2,498 taxa)
- **Stage B (Secondary):** CLIP ViT-B/32 INT8 (`clip_vision_int8.onnx`, 88 taxa)

Dataset: **5 cached real Wikimedia Commons wildlife images** (`amphibian.jpg`, `bird.jpg`, `deer.jpg`, `leopard.jpg`, `lion.jpg`) × **6 imaging conditions** = **30 total evaluations**.

*(Note: Wikimedia Commons returned HTTP 429 rate limits when attempting to download `tiger`, `elephant`, `reptile`, and `insect` samples into `data/validation_samples/`. Those taxa are therefore not included in the 30-eval score below.)*

### Summary by Condition

| Condition | `n` | Detection Recall | Top-1 Correct | Top-5 Correct | Top-1 Accuracy | Top-5 Accuracy | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `day` | 5 | 0.800 | 4 | 4 | **0.800** | **0.800** | 2,566.0 |
| `night_dark` | 5 | 0.800 | 2 | 4 | 0.400 | **0.800** | 1,313.9 |
| `ir_monochrome` | 5 | **1.000** | 2 | 4 | 0.400 | **0.800** | 1,173.3 |
| `thermal_style` | 5 | 0.800 | 2 | 4 | 0.400 | **0.800** | 1,192.6 |
| `blurry` | 5 | 0.800 | 2 | 4 | 0.400 | **0.800** | 1,283.3 |
| `haze_fog_rain` | 5 | 0.800 | 4 | 4 | **0.800** | **0.800** | 1,235.0 |
| **Overall** | **30** | **0.833** | **16** | **24** | **0.533** | **0.800** | — |

### Per-Species Observations
- **`leopard`:** 6/6 exact `Leopard` detections across all 6 conditions (`day`, `night_dark`, `ir_monochrome`, `thermal_style`, `blurry`, `haze_fog_rain`).
- **`deer`:** 6/6 correct (`Family Cervidae` × 5, `Mule Deer` × 1 under IR monochrome).
- **`bird`:** 6/6 detected; 2/6 exact top-1 (`Chinese Monal`), 6/6 in top-5 (`Family Phasianidae`, `Argos Real`, or `UNKNOWN WILDLIFE` when blurry).
- **`lion`:** 6/6 detected; 2/6 exact top-1 (`Lion` in `day` and `haze_fog_rain`), 6/6 in top-5 (shifted to `Puma` / `Giant Anteater` / `Bobcat` under severe degraded/thermal/blurry conditions).
- **`amphibian`:** 1/6 detected (`ir_monochrome` → abstained as `UNKNOWN WILDLIFE`); 5/6 missed by MegaDetector V6 because macro amphibians are largely outside vertebrate camera-trap training data.

---

## 2. Multi-Animal Counting Cases

| Case | Expected Count | Detected Count | Exact Count | Species-Wise Output | Lighting Tags |
|---|---:|---:|---|---|---|
| User Elephants (mother + calf) | 2 | 2 | **Yes** | `African Elephant: 2` | `daylight` |
| User Night-Vision IR Lionesses | 3 | 3 | **Yes** | `Lion: 1`, `UNKNOWN WILDLIFE: 1`, `Asian Elephant: 1` | `infrared_or_monochrome, blurry` |

*(Known limitation: on the heavily blurred monochrome IR lionesses image, bounding-box localization is exact at `3/3`, but one partially occluded flank crop was misclassified as `Asian Elephant` by SpeciesNet.)*

---

## 3. Adversarial & Stress-Test Suite (`scripts/run_adversarial_eval.py`)

**Result: 10 / 10 passed (100% pass rate on structured harness checks)** → [`docs/ADVERSARIAL_EVAL_REPORT.json`](docs/ADVERSARIAL_EVAL_REPORT.json)

| ID | Category | Actual Output | Latency (ms) | Status |
|---|---|---|---:|---|
| `ADV-01` | `ordinary_wildlife` | `det=1, status=LION (IDENTIFIED)` | 8,787.5 | PASS |
| `ADV-02` | `extremely_dark` | `det=0, lighting=extremely_dark, infrared_or_monochrome, blurry` | 766.9 | PASS |
| `ADV-03` | `cartoon_rejection` | `REJECTED — CARTOON_OR_ILLUSTRATION` (before Stage A/B) | 158.4 | PASS |
| `ADV-04` | `ai_generated_flag` | `AI_GENERATED_POSSIBLE` (flagged non-verified) | 1,516.3 | PASS |
| `ADV-05` | `edited_photo_flag` | `HEAVILY_MANIPULATED_POSSIBLE` | 904.5 | PASS |
| `ADV-06` | `corrupted_image` | `INVALID_OR_CORRUPTED_IMAGE` | 49.6 | PASS |
| `ADV-07` | `corrupted_audio` | `UNAVAILABLE` (structured error, no crash) | 1.0 | PASS |
| `ADV-08` | `noisy_audio` | `status=ENVIRONMENTAL / NON-BIOLOGICAL SOUND, events=6` | 114.1 | PASS |
| `ADV-09` | `photo_audio_mismatch` | `POSSIBLE NEARBY ANIMAL` (not flagged fake) | 0.1 | PASS |
| `ADV-10` | `api_failure` | `API_ERROR_FALLBACK` (0 credits consumed) | 3.8 | PASS |

---

## 4. Ghost Population Occupancy Modeling (`scripts/run_autoscientist_experiments.py`)

Evaluated strictly on the **60 `CAL` sites** (2,400 site-species-wave rows) using 5-fold `GroupKFold` by `site_id`. **Zero `BLIND` labels were used.** → [`docs/ADAPTION_EXPERIMENTS.json`](docs/ADAPTION_EXPERIMENTS.json)

| Model | Backend | ROC-AUC | Brier Score | F1 (@0.5) | Runtime (ms) |
|---|---|---:|---:|---:|---:|
| **`LogisticRegression_Standardized`** *(selected)* | offline `scikit-learn` | **0.9268** | **0.1060** | **0.8537** | 99.8 |
| `RandomForest_200_depth8` | offline `scikit-learn` | 0.9236 | 0.1098 | 0.8412 | 4,534.0 |
| `HistGradientBoosting_lr0.06` | offline `scikit-learn` | 0.9226 | 0.1104 | 0.8488 | 1,447.7 |

### Field-Verification Budget Optimizer (`BLIND` sites)
- Budget cap: **30 resource units** (constraint satisfied).
- Selected sites: **21 `BLIND` sites** — `CENTRAL`: **5**, `NORTH`: **9**, `SOUTH`: **7** (≥ 2 per region constraint satisfied).

---

## 5. Known Limitations
1. **No hosted Adaption AutoScientist fine-tuning run executed:** `scripts/run_autoscientist_experiments.py` runs controlled offline `scikit-learn` experiments on `CAL` data (`0` Adaption credits consumed).
2. **Macro amphibians & insects:** MegaDetector V6 is trained primarily on vertebrate camera traps and missed 5/6 `amphibian` condition variants.
3. **Severe IR / blur species shift:** Counting remained accurate (`3/3`), while per-crop classification degraded on low-detail monochrome flanks.
4. **Audio specialist species model:** YAMNet ONNX (`AudioSet-521`) detects broad biological/environmental sound events with timestamps. Optional BirdNET species-level bird audio inference is not bundled.
5. **Authenticity screening:** Heuristic + EXIF + 9-category CLIP visual style ensemble is **not** forensic proof of authenticity.
6. **Validation sample coverage:** Wikimedia rate limiting prevented caching `tiger`, `elephant`, `reptile`, and `insect` benchmark photos during this run; live tests ran on the 5 cached species plus the 2 multi-animal user images.

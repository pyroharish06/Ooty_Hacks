# WILD EXPLORER AI — Evaluation Report

All metrics below are **measured** on this workspace using real CPU-only ONNX Runtime inference (`CPUExecutionProvider`). No fabricated, estimated, or placeholder accuracy values are included.

---

## 1. Ten-Taxon × Six-Condition Wildlife Vision Benchmark (`scripts/run_validation_benchmark.py`)

Pipeline evaluated:
- **Stage A:** Microsoft MegaDetector V6 (`MDV6-yolov10-e`, `megadetector_v6.onnx`)
- **Stage B (Primary):** Google SpeciesNet v4.0.3b (`speciesnet_v403b.onnx`, 2,498 taxa) + neutral-grayscale IR crop normalization
- **Stage B (Secondary):** CLIP ViT-B/32 INT8 (`clip_vision_int8.onnx`, 88 macro/wildlife taxa)

Dataset: **10 real Wikimedia/Wikipedia wildlife photos** (`amphibian`, `bird`, `deer`, `elephant`, `insect`, `leopard`, `lion`, `reptile`, `tiger`, `zebra`) × **6 imaging conditions** = **60 total evaluations**.

### Summary by Condition

| Condition | `n` | Detection Recall | Top-1 Correct | Top-5 Correct | Top-1 Accuracy | Top-5 Accuracy | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `day` | 10 | 0.900 | 9 | 9 | **0.900** | **0.900** | 1,478.8 |
| `night_dark` | 10 | 0.800 | 7 | 9 | 0.700 | **0.900** | 1,087.5 |
| `ir_monochrome` | 10 | **1.000** | 7 | 9 | 0.700 | **0.900** | 904.3 |
| `thermal_style` | 10 | 0.900 | 7 | 9 | 0.700 | **0.900** | 995.4 |
| `blurry` | 10 | 0.900 | 3 | 6 | 0.300 | 0.600 | 1,068.6 |
| `haze_fog_rain` | 10 | 0.800 | 9 | 9 | **0.900** | **0.900** | 1,063.3 |
| **Overall** | **60** | **0.883** | **42** | **51** | **0.700** | **0.850** | — |

### Per-Taxon Observations (60 Evaluations)
- **`elephant` (`African Elephant`):** 6/6 exact across all 6 conditions.
- **`leopard` (`Leopard`):** 6/6 exact across all 6 conditions.
- **`deer` (`Family Cervidae`):** 6/6 exact across all 6 conditions.
- **`zebra` (`Plains Zebra`):** 5/6 exact (`day`, `night_dark`, `ir_monochrome`, `thermal_style`, `haze_fog_rain`), 6/6 top-5 (`Domestic Horse` when blurry).
- **`tiger` (`Tiger`):** 5/6 exact (`day` `p=0.995`, `night_dark`, `ir_monochrome`, `thermal_style`, `haze_fog_rain`; **0 zebra confusions**), abstained honestly (`UNKNOWN WILDLIFE`) on heavy Gaussian blur.
- **`reptile` (`Reptile` / `Varanus spp.`):** 5/6 correct (`UNKNOWN WILDLIFE` on heavy blur).
- **`insect` (`Butterfly` via CLIP macro fallback):** 5/6 correct (misclassified as `Primate` on severe blur).
- **`bird` (`Chinese Monal` / `Family Phasianidae`):** 2/6 strict top-1 (`day`, `haze_fog_rain`), 6/6 top-5 (`Argos Real` / `Family Phasianidae` / `UNKNOWN WILDLIFE`).
- **`lion` (`Lion`):** 2/6 strict top-1 (`day`, `haze_fog_rain`), 6/6 top-5 (shifted to `Puma`, `Giant Anteater`, or `Bobcat` under severe synthetic degradation).
- **`amphibian`:** 1/6 detected (`ir_monochrome` → `UNKNOWN WILDLIFE`), 5/6 missed by MegaDetector V6 because macro amphibians sit largely outside vertebrate camera-trap training data.

---

## 2. Multi-Animal Counting Cases

| Case | Expected Count | Detected Count | Exact Count | Species-Wise Output | Lighting Tags |
|---|---:|---:|---|---|---|
| User Elephants (mother + calf) | 2 | 2 | **Yes** | `African Elephant: 2` | `daylight` |
| User Night-Vision IR Lionesses | 3 | 3 | **Yes** | `Lion: 1`, `UNKNOWN WILDLIFE: 1`, `Asian Elephant: 1` | `infrared_or_monochrome, blurry` |
| Composite Multi-Species Layout (2 Elephants + 1 Tiger + 3 Deer) | 6 | 6 | **Yes** | `African Elephant: 2`, `Tiger: 1`, `Family Cervidae: 3` | `thermal_style` |

*(Known limitation: on the heavily blurred monochrome IR lionesses frame, IR tint neutralization eliminated the false elephant prediction on Region #2 → `UNKNOWN WILDLIFE`, while Region #3's occluded rear flank remained misclassified as `Asian Elephant`.)*

---

## 3. Five-Pillar Red-Team Adversarial Lab (`scripts/run_adversarial_eval.py`)

**Result: `27 / 27 passed` (100% pass rate across all 5 Section 10 pillars)** → [`docs/ADVERSARIAL_EVAL_REPORT.json`](docs/ADVERSARIAL_EVAL_REPORT.json)

| Pillar | Cases Passed | Verified Scenarios |
|---|---:|---|
| **`PHOTO`** | **10 / 10** | `tiger` (not zebra), `elephant`, `zebra`, `lion`, `leopard`, `deer`, `bird`, `reptile`, `insect`, `extremely_dark` (`det=0`) |
| **`AUTHENTICITY`** | **4 / 4** | Cartoon pre-detection stop + exact rejection message, `AI_GENERATED_POSSIBLE`, `HEAVILY_MANIPULATED_POSSIBLE`, IR/night protection (`UNCERTAIN`) |
| **`AUDIO`** | **5 / 5** | Near-silence noise guard, low-frequency rumble (`env=8`), mixed tonal+noise (`READY`), 0-sample WAV (`INVALID_AUDIO`), corrupted WAV (`UNAVAILABLE`) |
| **`FUSION`** | **3 / 3** | Elephant photo + bird audio (`POSSIBLE NEARBY ANIMAL`), Tiger photo + uncertain mammal audio (`POSSIBLE MATCH`), Timestamp mismatch downgrade (`POSSIBLE MATCH`) |
| **`SYSTEM`** | **5 / 5** | Corrupted JPEG (`INVALID_IMAGE`), Unsupported `.exe` upload, Missing API key fallback (`0` credits), Unreachable HTTP fallback (`0` credits), SQLite duplicates + masked GPS + Ghost Population 30/30 budget |

---

## 4. Ghost Population Occupancy Modeling (`scripts/run_autoscientist_experiments.py`)

Evaluated strictly on the **60 `CAL` sites** (2,400 rows) using 5-fold `GroupKFold` by `site_id`. **Zero `BLIND` labels were used.** → [`docs/ADAPTION_EXPERIMENTS.json`](docs/ADAPTION_EXPERIMENTS.json)

| Model | Backend | ROC-AUC | Brier Score | F1 (@0.5) | Runtime (ms) |
|---|---|---:|---:|---:|---:|
| **`LogisticRegression_Standardized`** *(selected)* | offline `scikit-learn` | **0.9268** | **0.1060** | **0.8537** | 99.8 |
| `RandomForest_200_depth8` | offline `scikit-learn` | 0.9236 | 0.1098 | 0.8412 | 4,553.4 |
| `HistGradientBoosting_lr0.06` | offline `scikit-learn` | 0.9226 | 0.1104 | 0.8488 | 1,371.3 |

### Field-Verification Budget Optimizer (`BLIND` sites)
- Budget cap: **30 resource units** (constraint satisfied).
- Selected sites: **21 `BLIND` sites** — `CENTRAL`: **5**, `NORTH`: **9**, `SOUTH`: **7** (`>= 2` per region constraint satisfied).

---

## 5. Adaption Labs AI Live Integration & CPU Resource Profile
- **Responses API (`/responses`, `gemma-4-31b-it`):** Live verified `HTTP 200` with multimodal `input_image` attachment (`VLM_img_sent: True`, `1,677` tokens on Tiger observation review) and `EVIDENCE VERIFIER` (`703` tokens).
- **Offline Training Status:** Controlled offline `scikit-learn` experiments run locally on synthetic `CAL` data (`0` Adaption credits consumed); `data/adaption_training_examples.jsonl` is preserved as an unreviewed template draft (`expert_reviewed: false`).
- **Measured CPU Memory & Latency:** Peak RSS **`836.7 MB`** with MDv6 + SpeciesNet v4.0.3b + CLIP ViT-B/32 INT8 loaded; warm inference averages **`0.90–1.48 s/image`** on CPU, `yamnet.onnx` `~17–114 ms`, cartoon pre-gate rejection `~164 ms`, Ghost Population CV `~100 ms`.

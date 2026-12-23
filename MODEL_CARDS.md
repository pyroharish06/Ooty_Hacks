# WILD EXPLORER AI — Model Cards

All vision and audio models run on **CPU-only ONNX Runtime** (`CPUExecutionProvider`) — no GPU or PyTorch required. Large binary weights are excluded from Git and auto-downloaded with SHA-256 verification when `WILDWATCH_AUTO_DOWNLOAD_MODELS=true`.

---

## 1. Stage A — Microsoft MegaDetector V6 (`MDV6-yolov10-e`)
- **Artifact:** `models/megadetector_v6.onnx` (114 MB)
- **SHA-256:** `986dbefa4e942600596d9bb76f8b206c840f3a3a44564f380bc65fadc0ed9ad1`
- **License:** AGPL-3.0
- **Source:** `mgranberry/megadetector-v6-yolov10e-320-nhwc-fp16-onnx` (HuggingFace)
- **Input / Output:** `[1, 320, 320, 3]` RGB `uint8` → `[1, 7, 300]` (`cx, cy, w, h, animal, person, vehicle`)
- **Role:** Detects individual animal regions independently across day, night, IR, distant, and overlapping scenes. **Never** assigns species names.
- **Limitations:** Trained primarily on vertebrate camera traps; very small macro amphibians/insects may be missed.
- **Fallback:** `models/yolov8n.onnx` (13 MB, Ultralytics AGPL-3.0, SHA-256 `65158dad735be799c2466fa15e260c09558080bd530b42a8d0c3d1b419afd8b5`).

---

## 2. Stage B (Primary) — Google SpeciesNet v4.0.3b
- **Artifacts:** `models/speciesnet_v403b.onnx` (214 MB) + `models/speciesnet_labels.txt` (250 KB, **2,498 taxa**)
- **Model SHA-256:** `7d345ad09a2132910e6e811c8ccd9c2b08967fe5cb42b0c2213068fd863986f5`
- **Labels SHA-256:** `e0c41415d9b29dfd6d2e2494205d1197d28595cc6f69cb129495f9827155547e`
- **License:** Apache-2.0 (`google/cameratrapai` export via `sasakiuri/speciesnet-v4.0.3b-onnx`)
- **Input / Output:** `[batch, 480, 480, 3]` RGB `float32` `[0..1]` → `[batch, 2498]` logits → softmax probabilities
- **Role:** Per-crop species identification with full scientific taxonomy (`class;order;family;genus;species;common_name`) and hierarchical roll-up (`species → genus → family → UNKNOWN`).
- **Limitations:** Trained primarily on camera-trap wildlife; heavily occluded low-res IR flanks can still produce errors. Geographic range filtering from Google's full ensemble is not enabled offline.

---

## 3. Stage B (Secondary) & Authenticity Style — CLIP ViT-B/32 INT8
- **Artifact:** `models/clip_vision_int8.onnx` (85 MB)
- **SHA-256:** `0ab0c1b3ace708e539633af1744d5a95247fe4e14d3e08ff197ef82a6cb9bd93`
- **License:** MIT (OpenAI CLIP ViT-B/32 via `Xenova/clip-vit-base-patch32`)
- **Catalogs (tracked in Git):**
  - `data/wildlife_clip_catalog.npz` (166 KB, 88 common global & Indian wildlife taxa)
  - `data/authenticity_clip_catalog.npz` (17 KB, 9 style/authenticity categories)
- **Preprocessing:** Aspect-ratio-preserving (`resize shortest side + center-crop` for aspect ≤ 1.6; neutral letterbox-pad for extreme aspect > 1.6).
- **Limitations:** Cosine similarities are **not** calibrated species probabilities and are **not** forensic proof of authenticity.

---

## 4. Audio Event Classifier — YAMNet ONNX (`AudioSet-521`)
- **Artifacts:** `models/yamnet.onnx` (16 MB) + `models/yamnet_class_map.csv` (14 KB, 521 AudioSet classes)
- **SHA-256:** `1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19`
- **License:** Apache-2.0 (`zeropointnine/yamnet-onnx` / `tensorflow/models`)
- **Input / Output:** 16 kHz mono `float32` waveform → `(frames, 521)` probabilities (0.48s hop)
- **Role:** Detects multiple overlapping biological and environmental sound events with timestamps.
- **Limitations:** General sound-event labels (not guaranteed exact species ID). Falls back to `LIMITED_DSP_ONLY` if weights are unavailable. BirdNET species-level bird audio model is optional and not bundled.

---

## 5. Ghost Population Occupancy Models (Offline `scikit-learn`)
- **Selected model:** Standardized `LogisticRegression` (5-fold `GroupKFold` by `site_id` on 60 `CAL` sites only; zero `BLIND` leakage).
- **Alternatives benchmarked:** `RandomForestClassifier` (200 trees, depth 8) and `HistGradientBoostingClassifier` (`lr=0.06`).
- **Role:** Estimates occupancy probability across waves `W0–W3`, separating genuine local species losses from sampling/effort bias.

---

## 6. Research Intelligence — Adaption Labs Responses API
- **Endpoint:** `https://api.prod.adaptionlabs.ai/api/v1/responses`
- **Default model:** `gemma-4-31b-it` (verified live HTTP 200 via `/models`, `/responses`, `/chat/completions`, and multimodal `input_image`)
- **Role:** 6 named research workflows (`WILDLIFE RESEARCHER`, `AUDIO INTERPRETER`, `EVIDENCE VERIFIER`, `MEDIA AUTHENTICITY ANALYST`, `ECOLOGICAL RESEARCHER`, `SCIENTIFIC REPORT GENERATOR`) interpreting structured model outputs + optional accepted image thumbnails without overriding local ONNX predictions.
- **Fallback:** Zero-credit grounded local Markdown report whenever `ADAPTION_API_KEY` is missing or unreachable.

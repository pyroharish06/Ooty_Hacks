# Model Weights Directory

Large model weights (`.onnx`, `.tflite`, `.pt`, `.bin`, `.csv`, `.txt`) are excluded from Git via `.gitignore` and auto-downloaded with SHA-256 verification on first run when `WILDWATCH_AUTO_DOWNLOAD_MODELS=true`.

## 1. Stage A — Animal Detector: Microsoft MegaDetector V6 (`MDV6-yolov10-e`)
- **File:** `models/megadetector_v6.onnx` (~114 MB)
- **Source:** `https://huggingface.co/mgranberry/megadetector-v6-yolov10e-320-nhwc-fp16-onnx/resolve/main/model.onnx`
- **SHA-256:** `986dbefa4e942600596d9bb76f8b206c840f3a3a44564f380bc65fadc0ed9ad1`
- **Classes:** `animal`, `person`, `vehicle` (never assigns fake species labels during detection)
- **License:** **AGPL-3.0**
- **Fallback:** `models/yolov8n.onnx` (~13 MB, SHA-256 `65158dad735be799c2466fa15e260c09558080bd530b42a8d0c3d1b419afd8b5`)

## 2. Stage B (Primary) — Species Classifier: Google SpeciesNet v4.0.3b
- **Files:** `models/speciesnet_v403b.onnx` (~214 MB) + `models/speciesnet_labels.txt` (~250 KB, **2,498 global wildlife taxa** with full scientific taxonomy)
- **Source:** `https://huggingface.co/sasakiuri/speciesnet-v4.0.3b-onnx` (exported from `google/cameratrapai` SpeciesNet v4.0.3b)
- **Model SHA-256:** `7d345ad09a2132910e6e811c8ccd9c2b08967fe5cb42b0c2213068fd863986f5`
- **Labels SHA-256:** `e0c41415d9b29dfd6d2e2494205d1197d28595cc6f69cb129495f9827155547e`
- **License:** **Apache-2.0**
- **Output:** Calibrated softmax probabilities with hierarchical taxonomic roll-up (`species -> genus -> family -> UNKNOWN`).

## 3. Stage B (Secondary) — Zero-Shot Fallback & Style Screening: CLIP ViT-B/32 INT8
- **File:** `models/clip_vision_int8.onnx` (~85 MB)
  - Wildlife catalog: `data/wildlife_clip_catalog.npz` (166 KB, 88 common global & Indian wildlife taxa)
  - Authenticity catalog: `data/authenticity_clip_catalog.npz` (17 KB, 9 style/authenticity categories)
- **Source:** `https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_int8.onnx`
- **SHA-256:** `0ab0c1b3ace708e539633af1744d5a95247fe4e14d3e08ff197ef82a6cb9bd93`
- **License:** **MIT License**
- **Role:** Complementary second opinion for non-camera-trap macro taxa (e.g., frogs, butterflies, snakes, lizards) and 9-category visual-style authenticity screening.

## 4. Audio Event Classifier: YAMNet ONNX (`AudioSet-521`)
- **Files:** `models/yamnet.onnx` (~16 MB) + `models/yamnet_class_map.csv` (~14 KB, AudioSet 521 classes)
- **Source:** `https://huggingface.co/zeropointnine/yamnet-onnx/resolve/main/yamnet.onnx`
- **SHA-256:** `1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19`
- **License:** **Apache-2.0**
- **Role:** Real CPU-only frame-level sound-event classification (16 kHz mono, timestamped overlapping events). Falls back transparently to `LIMITED_DSP_ONLY` if weights are unavailable.

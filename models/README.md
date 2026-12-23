# Model Weights Directory

Large model weights (`.onnx`, `.tflite`, `.pt`, `.bin`, `.csv`) are excluded from Git via `.gitignore`.

## 1. Object Detection (Animal Regions) — ONNX Runtime CPU

WILD EXPLORER AI prefers **`models/yolo11n.onnx`** if present, and falls back to **`models/yolov8n.onnx`** (automatically downloaded when `WILDWATCH_AUTO_DOWNLOAD_MODELS=true`).

- **Format:** Standard Ultralytics YOLO ONNX (`[1, 3, 640, 640]` input, `[1, 84, 8400]` output, 80 COCO classes).
- **Verified download source (YOLOv8n ONNX, ~13 MB):**
  `https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx`
- **SHA-256 (verified 2026-12-22):**
  `65158dad735be799c2466fa15e260c09558080bd530b42a8d0c3d1b419afd8b5`
- **License & Attribution:**
  Ultralytics YOLOv8 / YOLO11 pretrained weights are released under **AGPL-3.0** (or Ultralytics Enterprise license). If distributing commercially or as a closed-source service, ensure compliance with AGPL-3.0 or obtain an appropriate license. COCO dataset annotations are licensed under CC BY 4.0.
- **Role & Limitation:**
  Detects 10 coarse COCO animal classes (`bird`, `cat`, `dog`, `horse`, `sheep`, `cow`, `elephant`, `bear`, `zebra`, `giraffe`). It does **not** perform fine-grained species identification and does **not** cover many reptiles, amphibians, or insects.

## 2. Optional Audio Event Model (YAMNet)

- **Class map:** `models/yamnet_class_map.csv` (AudioSet 521 classes, Apache-2.0, from `tensorflow/models`).
- **ONNX model:** Place an exported `models/yamnet.onnx` in this folder to enable neural audio-event classification. If absent, WILD EXPLORER AI runs honest CPU acoustic DSP analysis (waveform, spectrogram, band energy, bioacoustic vs. broadband noise indicators) and clearly labels neural audio event recognition as `LIMITED_DSP_ONLY`—it never fabricates predictions.

## 3. Zero-Shot Wildlife Candidate Classifier (CLIP ViT-B/32 INT8 ONNX)

To cover **88 common global & Indian wildlife taxa** that COCO lacks (e.g., lion, tiger, leopard, snow leopard, cheetah, deer, sambar, chital, nilgiri tahr, gaur, rhinoceros, wolf, fox, hyena, monkey, peacock, hornbill, crocodile, cobra, frog, butterfly), WILD EXPLORER AI uses a lightweight CPU-only vision encoder paired with a precomputed prompt-ensembled text embedding catalog:

- **Vision Model:** `models/clip_vision_int8.onnx` (~85 MB, auto-downloaded when `WILDWATCH_AUTO_DOWNLOAD_MODELS=true`)
- **Verified download source:** `https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_int8.onnx`
- **SHA-256 (verified 2026-12-22):** `0ab0c1b3ace708e539633af1744d5a95247fe4e14d3e08ff197ef82a6cb9bd93`
- **Precomputed Catalog:** `data/wildlife_clip_catalog.npz` (166 KB, reproducible via `scripts/build_wildlife_catalog.py`)
- **License:** OpenAI CLIP ViT-B/32 (**MIT License**), quantized ONNX export via `Xenova/clip-vit-base-patch32`.
- **Important Note:** CLIP cosine similarity is **not** a calibrated species probability; results are shown as provisional rankings requiring verification.

## 4. Optional Specialist Species Classifiers

- **BioCLIP / BirdNET:** Not bundled by default to keep the installation lightweight and PyTorch-free for Intel i3 CPU laptops. See the main `README.md` for optional future integration guidance.

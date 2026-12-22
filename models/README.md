# Model Weights Directory

Large model weights (`.onnx`, `.tflite`, `.pt`, `.bin`, `.csv`) are excluded from Git via `.gitignore`.

## 1. Object Detection (Animal Regions) — ONNX Runtime CPU

WILDWATCH AI prefers **`models/yolo11n.onnx`** if present, and falls back to **`models/yolov8n.onnx`** (automatically downloaded when `WILDWATCH_AUTO_DOWNLOAD_MODELS=true`).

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
- **ONNX model:** Place an exported `models/yamnet.onnx` in this folder to enable neural audio-event classification. If absent, WILDWATCH AI runs honest CPU acoustic DSP analysis (waveform, spectrogram, band energy, bioacoustic vs. broadband noise indicators) and clearly labels neural audio event recognition as `LIMITED_DSP_ONLY`—it never fabricates predictions.

## 3. Optional Specialist Species Classifiers

- **BioCLIP / BirdNET:** Not bundled by default to keep the installation lightweight and PyTorch-free for Intel i3 CPU laptops. See the main `README.md` for optional future integration guidance.

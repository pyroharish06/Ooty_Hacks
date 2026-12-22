# Known Limitations & Scientific Guardrails

1. **Coarse Object Detection Only:** The bundled ONNX detector (`yolov8n.onnx`, COCO 80 classes) recognizes 10 coarse animal classes (`bird`, `cat`, `dog`, `horse`, `sheep`, `cow`, `elephant`, `bear`, `zebra`, `giraffe`). It does not cover most reptiles, amphibians, or insects and cannot assign exact species names.
2. **Audio Neural Models Not Bundled:** Without `models/yamnet.onnx` or `birdnetlib`, audio analysis runs transparent CPU DSP screening (`LIMITED_DSP_ONLY`). It detects tonal biological-band activity vs. broadband/low-frequency environmental noise without fabricating species labels.
3. **Experimental Authenticity Screening:** No forensic deepfake model is bundled in this CPU-only build. Metadata/saturation/flat-region checks cannot provide forensic certainty and never auto-reject night or infrared camera-trap frames.
4. **No Calibrated Probabilities:** Detector scores and DSP ratios are NOT calibrated species probabilities.
5. **Single-Observation Limit:** One photograph or audio clip cannot confirm a new species discovery, migration event, invasive spread, or population estimate.
6. **External Services:** Live GBIF taxonomy lookup and Adaption AI report generation require network access (and `ADAPTION_API_KEY` for Adaption AI). The app degrades gracefully when offline or unconfigured.

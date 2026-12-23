# WILD EXPLORER AI — Test Results

Executed on branch `wildwatch-final-submission` (Python `3.12.16`, `pytest-9.2.0`, Linux x86_64 CPU-only ONNX Runtime).

---

## 1. Automated Verification Summary

| Check | Command | Result |
|---|---|---|
| Bytecode compilation | `python3 -m compileall -q app.py adaption audio config core dashboard database image multimodal scripts tests` | **PASS** (exit 0) |
| Full codebase module imports | All `43` Python modules (`app`, `adaption.*`, `audio.*`, `config.*`, `core.*`, `dashboard.*`, `database.*`, `image.*`, `multimodal.*`) | **PASS** (`43 / 43 OK`) |
| Unit & integration test suite | `pytest -v` | **57 passed in 21.81s** (0 failed, 0 skipped) |
| Five-pillar Red-Team harness | `PYTHONPATH=. python3 scripts/run_adversarial_eval.py` | **27 / 27 passed** → [`docs/ADVERSARIAL_EVAL_REPORT.json`](docs/ADVERSARIAL_EVAL_REPORT.json) |
| Controlled occupancy experiments | `PYTHONPATH=. python3 scripts/run_autoscientist_experiments.py` | **PASS** (best CV ROC-AUC `0.9268`, 0 credits) → [`docs/ADAPTION_EXPERIMENTS.json`](docs/ADAPTION_EXPERIMENTS.json) |
| 10-species × 6-condition vision benchmark | `PYTHONPATH=. python3 scripts/run_validation_benchmark.py` | **PASS** (60 evals: recall `0.883`, top-1 `0.700`, top-5 `0.850`; multi-animal `2/2`, `3/3`, `6/6`) → [`docs/VALIDATION_REPORT.json`](docs/VALIDATION_REPORT.json) |
| Live Adaption Responses API + VLM check | `run_research_workflow('WILDLIFE RESEARCHER', ..., image_path='tiger.jpg')` | **PASS** (`GENERATED_VIA_ADAPTION_RESPONSES_API`, `VLM_img_sent=True`, `1,677` tokens, peak RSS `836.7 MB`) |
| Streamlit startup smoke test | `streamlit run app.py --server.headless true --server.port 8505` + `/_stcore/health` | **PASS** (`ok <- STREAMLIT HEALTH OK`) |

---

## 2. `pytest -v` Breakdown (57 Tests)

| Test File | Tests | Key Coverage |
|---|---:|---|
| `tests/test_adversarial.py` | 12 | Corrupted image/audio bytes, empty/unsupported files, 1×1 image, pitch-black abstention, mixed noise audio, edited metadata flag, cartoon rejection pre-detection, extreme aspect ratio, missing metadata fusion, Adaption API failure fallback |
| `tests/test_app.py` | 7 | Missing-key fallback, coarse & species ecological context (no hallucination), `app.py` 11-section import, Adaptive Data synthetic flagging, offline Research Intelligence fallback, cartoon skipping Adaption AI |
| `tests/test_audio.py` | 5 | Invalid audio extension, tonal bird-band unknown biological detection, broadband noise environmental detection, spectrogram PNG rendering, real `yamnet.onnx` inference |
| `tests/test_authenticity_gate.py` | 6 | Mock-verified stop **before** `get_megadetector`/`get_speciesnet` on cartoon rejection, real photo preservation, filtered real photo preservation, AI-metadata non-verified flag, IR night protection, 9-category CLIP score population |
| `tests/test_contracts.py` | 3 | Bounding box validity, uncalibrated CLIP candidate default, `AnimalDetection` serialization |
| `tests/test_database.py` | 3 | Coordinate masking, SQLite save/query/duplicate/delete, DBSCAN clustering |
| `tests/test_ghost_population.py` | 1 | End-to-end Ghost Population pipeline, CAL/BLIND separation, 30-unit budget & ≥2-per-region constraints |
| `tests/test_image.py` | 12 | Upload validation, dark-image gamma/CLAHE enhancement, IR/night protection, AI metadata flag, cartoon rejection, normalized feature vectors, real ONNX detector, green-tinted IR detection, COCO out-of-class warning, CLIP wildlife classifier, MegaDetector V6 load & run, SpeciesNet v4.0.3b load & roll-up |
| `tests/test_multimodal.py` | 8 | Missing modality `INSUFFICIENT EVIDENCE`, no photo animal + bio audio → `POSSIBLE NEARBY ANIMAL`, species match/mismatch, coarse bird possible match, elephant photo + bird audio → `POSSIBLE NEARBY ANIMAL`, elephant+elephant → `MATCHING`, tiger photo + uncertain mammal audio → `POSSIBLE MATCH`, timestamp mismatch downgrade |
| **Total** | **57** | **57 passed, 0 failed** |

---

## 3. Capabilities Requiring Optional External Services or Unbundled Assets
- **Adaption Labs Responses API:** Live tested with `gemma-4-31b-it` (`HTTP 200`, multimodal `input_image` enabled). Requires `ADAPTION_API_KEY` in gitignored `.env` / Streamlit secrets; falls back to grounded zero-credit local reports when absent or offline.
- **BirdNET:** Optional specialist bird-call species classifier (`birdnetlib`) is not bundled; audio relies on bundled `yamnet.onnx` (`AudioSet-521`) with `LIMITED_DSP_ONLY` fallback if weights are absent.

---

## 4. Environment Notes
- On CPU-only Linux VMs / GitHub Codespaces, ONNX Runtime logs a benign `VMBUS` `pci_bus_id` notice before initializing `CPUExecutionProvider`.

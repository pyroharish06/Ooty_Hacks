# WILD EXPLORER AI — Test Results

Executed on branch `wildwatch-final-submission` (Python `3.12.16`, `pytest-9.2.0`, Linux x86_64 CPU-only ONNX Runtime).

---

## 1. Automated Verification Summary

| Check | Command | Result |
|---|---|---|
| Bytecode compilation | `python3 -m compileall -q app.py adaption audio config core dashboard database image multimodal scripts tests` | **PASS** (exit 0) |
| Unit & integration test suite | `pytest -v` | **54 passed in 25.73s** (0 failed, 0 skipped) |
| Adversarial & stress-test harness | `PYTHONPATH=. python3 scripts/run_adversarial_eval.py` | **10 / 10 passed** → [`docs/ADVERSARIAL_EVAL_REPORT.json`](docs/ADVERSARIAL_EVAL_REPORT.json) |
| Controlled occupancy experiments | `PYTHONPATH=. python3 scripts/run_autoscientist_experiments.py` | **PASS** (best CV ROC-AUC `0.9268`) → [`docs/ADAPTION_EXPERIMENTS.json`](docs/ADAPTION_EXPERIMENTS.json) |
| 6-condition vision benchmark | `PYTHONPATH=. python3 scripts/run_validation_benchmark.py` | **PASS** (30 evaluations; recall `0.833`, top-1 `0.533`, top-5 `0.800`) → [`docs/VALIDATION_REPORT.json`](docs/VALIDATION_REPORT.json) |
| Streamlit startup smoke test | `streamlit run app.py --server.headless true --server.port 8504` + `/_stcore/health` | **PASS** (`ok <- HEALTH OK`) |

---

## 2. `pytest -v` Breakdown (54 Tests)

| Test File | Tests | Key Coverage |
|---|---:|---|
| `tests/test_adversarial.py` | 12 | Corrupted image/audio bytes, empty/unsupported files, 1×1 image, pitch-black abstention, mixed noise audio, edited metadata flag, cartoon rejection pre-detection, extreme aspect ratio, missing metadata fusion, Adaption API failure fallback |
| `tests/test_app.py` | 6 | Missing-key fallback, coarse taxon & unknown ecological context (no hallucination), `app.py` import, Adaptive Data synthetic flagging, offline Research Intelligence fallback |
| `tests/test_audio.py` | 5 | Invalid audio extension, tonal bird-band unknown biological detection, broadband noise environmental detection, spectrogram PNG rendering, real `yamnet.onnx` inference |
| `tests/test_authenticity_gate.py` | 6 | Mock-verified stop **before** `get_megadetector`/`get_speciesnet` on cartoon rejection, real photo acceptance, filtered real photo acceptance, AI-metadata non-verified flag, IR night protection, 9-category CLIP score population |
| `tests/test_contracts.py` | 3 | Bounding box validity, uncalibrated CLIP candidate default, `AnimalDetection` serialization |
| `tests/test_database.py` | 3 | Coordinate masking, SQLite save/query/duplicate/delete, DBSCAN clustering |
| `tests/test_ghost_population.py` | 1 | End-to-end Ghost Population pipeline, CAL/BLIND separation, 30-unit budget & ≥2-per-region constraints |
| `tests/test_image.py` | 12 | Upload validation, dark-image gamma/CLAHE enhancement, IR/night protection, AI metadata flag, cartoon rejection, normalized feature vectors, real ONNX detector, green-tinted IR detection, COCO out-of-class warning, CLIP wildlife classifier, MegaDetector V6 load & run, SpeciesNet v4.0.3b load & roll-up |
| `tests/test_multimodal.py` | 6 | Missing modality `INSUFFICIENT EVIDENCE`, no photo animal + bio audio → `POSSIBLE NEARBY ANIMAL`, species match/mismatch, coarse bird possible match, elephant photo + bird audio → `POSSIBLE NEARBY ANIMAL`, elephant photo + elephant audio → `MATCH` |
| **Total** | **54** | **54 passed, 0 failed** |

---

## 3. Capabilities Requiring Optional External Services or Additional Assets
- **Adaption Labs Responses API:** Requires `ADAPTION_API_KEY` in gitignored `.env` / Streamlit secrets (`HTTP 200` previously verified against `https://api.prod.adaptionlabs.ai/api/v1` with `gemma-4-31b-it`). Without a key, grounded offline fallback reports are used.
- **BirdNET:** Optional specialist bird-call species classifier is not bundled; audio relies on bundled `yamnet.onnx` (`AudioSet-521`) with `LIMITED_DSP_ONLY` fallback if weights are removed.
- **Additional Wikimedia benchmark photos:** `tiger`, `elephant`, `reptile`, and `insect` fetches hit HTTP 429 during this session; cached benchmark currently evaluates `amphibian`, `bird`, `deer`, `leopard`, and `lion` plus 2 multi-animal images.

---

## 4. Environment Notes
- On CPU-only Linux VMs / GitHub Codespaces, ONNX Runtime may log a harmless `VMBUS` `pci_bus_id` warning before initializing `CPUExecutionProvider`.

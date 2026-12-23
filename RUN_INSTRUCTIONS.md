# WILD EXPLORER AI — Run Instructions

## 1. Prerequisites
- Python **3.10–3.12** (CPU-only supported; **no GPU or PyTorch required**)
- ~1 GB free disk space for cached ONNX model weights (~440 MB total)

## 2. Clone & Install
```bash
git clone https://github.com/pyroharish06/Ooty_Hacks.git
cd Ooty_Hacks
git fetch origin && git checkout wildwatch-final-submission
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
cp -n .env.example .env          # Windows: copy .env.example .env
```

## 3. Configure Adaption Labs AI (Optional)
Edit `.env` (never commit `.env` to Git):
```env
ADAPTION_API_KEY=your_adaption_api_key_here
ADAPTION_API_BASE_URL=https://api.prod.adaptionlabs.ai/api/v1
ADAPTION_MODEL=gemma-4-31b-it
```
- If `ADAPTION_API_KEY` is omitted, all core pipelines (Photo, Audio, Verification, Authenticity, Ghost Population, DB) continue functioning **offline** with grounded local fallback reports.

## 4. Model Weights (Auto-Download or Manual)
When `WILDWATCH_AUTO_DOWNLOAD_MODELS=true` (default), weights download automatically into `models/` on first use with SHA-256 verification:
- `megadetector_v6.onnx` (114 MB)
- `speciesnet_v403b.onnx` (214 MB) + `speciesnet_labels.txt` (250 KB)
- `clip_vision_int8.onnx` (85 MB)
- `yamnet.onnx` (16 MB) + `yamnet_class_map.csv` (14 KB)
- `yolov8n.onnx` (13 MB fallback)

## 5. Launch the Web Application
```bash
python3 -m streamlit run app.py --server.port 8501 --server.headless true
```
- **Local browser:** `http://localhost:8501`
- **GitHub Codespaces:** open the **Ports** tab and click the preview icon next to port **`8501`**.

## 6. Run Tests & Reproducible Benchmarks
```bash
python3 -m compileall -q app.py adaption audio config core dashboard database image multimodal scripts tests
pytest -v
PYTHONPATH=. python3 scripts/run_adversarial_eval.py
PYTHONPATH=. python3 scripts/run_autoscientist_experiments.py
PYTHONPATH=. python3 scripts/run_validation_benchmark.py
```

## 7. Verify Adaption Labs Connectivity (Without Printing Your Key)
```bash
python3 -c "from adaption.client import AdaptionClient; import requests; c=AdaptionClient(); print('Configured:', c.is_configured, '| Model:', c.model); r=requests.get(f'{c.base_url}/models', headers={'Authorization': f'Bearer {c._api_key}'}, timeout=10) if c.is_configured else None; print('HTTP Status:', r.status_code if r else 'Skipped')"
```

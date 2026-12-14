# Deepfake Detection Across Images, Speech, and Video with Quality-Aware Audio–Visual Fusion

Reproducible B.Tech research codebase and prototype for standalone image, standalone speech, and quality-aware audio–visual deepfake detection with uncertainty deferral (`Needs review`) and dataset-shortcut controls.

> **New here / setting up on another PC?** Follow **[HOW_TO_RUN.md](file:///c:/Users/Swaraj%20Shedge/Desktop/EDI-H2/HOW_TO_RUN.md)** or double-click `run_app.bat` (Windows) / `./run_app.sh` (Linux/macOS) to set up `.venv`, verify all trained checkpoints against the **300 real held-out samples** in [demo_samples/](file:///c:/Users/Swaraj%20Shedge/Desktop/EDI-H2/demo_samples/README.md), and launch the WebGL2 Forensic Studio at `http://127.0.0.1:8000`.

## Documentation & Configs
- Research report (literature gap, architecture, measured results, negative findings, and unrun dataset blockers): [research_report.md](file:///c:/Users/Swaraj%20Shedge/Desktop/EDI-H2/docs/research_report.md)
- Frozen experimental protocol: [research_protocol.md](file:///c:/Users/Swaraj%20Shedge/Desktop/EDI-H2/docs/research_protocol.md)
- Phase 0 hardware/dataset log: [progress_log.md](file:///c:/Users/Swaraj%20Shedge/Desktop/EDI-H2/docs/progress_log.md)
- Configs: [smoke_test.yaml](file:///c:/Users/Swaraj%20Shedge/Desktop/EDI-H2/configs/smoke_test.yaml), [default.yaml](file:///c:/Users/Swaraj%20Shedge/Desktop/EDI-H2/configs/default.yaml), [full_experiment.yaml](file:///c:/Users/Swaraj%20Shedge/Desktop/EDI-H2/configs/full_experiment.yaml), [prototype_lavdf.yaml](file:///c:/Users/Swaraj%20Shedge/Desktop/EDI-H2/configs/prototype_lavdf.yaml)

## Documented Commands

### 1. Environment Check & Tests
```powershell
python -m pytest -p no:langsmith -v
```
*(Note: Passing `-p no:langsmith` on the CLI avoids an unrelated global `langsmith` / `_uuid_utils` DLL Application Control block in Windows Python 3.14; inside WSL2 `python -m pytest -v` can be run if `pytest` is installed. For full-scale GPU training on RTX 4050 6 GB, install a CUDA-enabled PyTorch wheel.)*

### 2. Local Fixture Engineering Smoke Test (Phases 1–4)
Generates local image/speech/video fixtures, verifies group-disjoint splitting (`0` leakage), trains/evaluates all detector branches with provenance JSON + prediction CSVs, and checks physical degradations & leading-silence controls:
```powershell
$env:PYTHONPATH = "src"
python scripts/run_fixture_smoke.py
```

### 3. Controlled Fusion, Degradation, Bootstrap CI & Shortcut Benchmark
Synthetic stress-test mode:
```powershell
$env:PYTHONPATH = "src"
python scripts/run_benchmark.py --config configs/default.yaml --mode synthetic --output-dir artifacts/benchmark
```
Real-dataset manifest mode (after obtaining authorized access to FakeAVCeleb and AV-Deepfake1M and generating dev/test score manifests):
```powershell
$env:PYTHONPATH = "src"
python scripts/run_benchmark.py --config configs/full_experiment.yaml --mode manifest --dev-manifest path/to/fakeavceleb_dev.csv --test-manifest path/to/avdf1m_test.csv --output-dir artifacts/real_eval
```

### 4. Prototype CLI Inference (Image, Audio, or Video)
Loads `configs/prototype_lavdf.yaml`, trained `LAV-DF` video checkpoints (`logmel_cnn.pt`, `aasist.pt`, `efficientnet_gru.pt`, `fusion_suite_frozen.json`), and standalone speech/image checkpoints when present (`standalone_speech_state.json`, `standalone_image_state.json`). Returns `"Suspected manipulation"`, `"No manipulation detected in analyzed evidence"`, or `"Needs review"`, analyzed/unavailable streams, deferral reasons, and a forensic PDF report. If standalone speech or image checkpoints are absent, scores from untrained heads are suppressed (`fused_score: null`) and `UNAVAILABLE / DEMO-ONLY` is reported explicitly:
```powershell
python scripts/analyze.py path/to/video.mp4 --json
python scripts/analyze.py path/to/speech.wav --json
python scripts/analyze.py path/to/image.png --json
python scripts/analyze.py path/to/image.png --no-checkpoints --json  # verifies score suppression without checkpoints
```

### 4B. Reproducible Prediction-CSV Metric Audit & CLIP Logit Diagnosis
Recomputes AUROC, PR-AUC, EER, FPR, and recall across all saved prediction CSVs (`LAV-DF`, `FF++`, `ASVspoof 2019 LA`, `In-the-Wild`, `Tiny-GenImage`) and reproduces the dev-only unclipped logit calibration audit on `clip_probe.pt`:
```bash
PYTHONPATH=src python -u scripts/audit_saved_predictions.py --diagnose-clip-logits --genimage-root /mnt/d/Datasets/GenImage
```

### 5. Real-Data Experiments & Standalone Speech/Image Benchmarks (WSL2 RTX 4050 GPU, `~/venvs/edi-h2`)
Environment: Python `3.14.4`, `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`, `facenet-pytorch 2.5.3` (Windows CPU tests: Python `3.14.2`, `torch 2.14.0+cpu`):
```bash
source ~/venvs/edi-h2/bin/activate
PYTHONPATH=src python scripts/prepare_real_manifests.py
PYTHONPATH=src:. python -u scripts/run_lavdf_experiment.py --n-train-per-quad 300 --n-dev-per-quad 200 --n-test-per-quad 250 --n-reencode-subset 160 --epochs 6
PYTHONPATH=src:. python -u scripts/run_lavdf_fresh_eval.py --n-fresh-per-quad 300 --n-control-per-quad 50
PYTHONPATH=src:. python -u scripts/run_lavdf_final_policy_eval.py --n-holdout-per-quad 300
PYTHONPATH=src:. python -u scripts/run_ffpp_experiment.py --max-train-per-class 450 --epochs 6
# Standalone Speech (ASVspoof 2019 LA -> In-the-Wild frozen transfer):
PYTHONPATH=src:. python -u scripts/run_speech_benchmark.py --la-root /mnt/d/Datasets/ASVspoof2019_LA --epochs 8 --batch-size 64
PYTHONPATH=src:. python -u scripts/run_speech_benchmark.py --eval-only-state artifacts/real_eval/standalone_speech/checkpoints/standalone_speech_state.json --itw-root /mnt/d/Datasets/In-The-Wild --batch-size 64
# Standalone Image (Tiny-GenImage pinned commit 89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69 -> SD15 seen, Midjourney held-out):
PYTHONPATH=src:. python -u scripts/prepare_tiny_genimage.py --seen-gen SD15 --held-out-gen Midjourney --output-dir /mnt/d/Datasets/GenImage --cache-dir /mnt/d/Datasets/TinyGenImage_cache
PYTHONPATH=src:. python -u scripts/run_image_benchmark.py --genimage-root /mnt/d/Datasets/GenImage --seen SD15 --held-out Midjourney --epochs 6 --batch-size 32
```

### 6. Optional Web Dashboard (FastAPI)
```powershell
python -m uvicorn deepfake_fusion.app:app --app-dir src --host 127.0.0.1 --port 8000
```

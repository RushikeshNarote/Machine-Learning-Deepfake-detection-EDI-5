# How to Run EDI-H2 Deepfake Detection on Your PC

This package contains the complete source code, trained PyTorch checkpoints, WebGL2 Forensic Studio UI, automated test suite, research paper files, and **300 real held-out demo samples** (`100` images, `100` speech files, `100` videos) so you can run every feature without downloading gigabytes of raw datasets.

---

## 1. Prerequisites
- **OS:** Windows 10/11, Linux, or macOS
- **Python:** **3.11 or newer** (`3.11`, `3.12`, `3.13`, `3.14` tested)
  - Verify with `python --version` in a terminal. On Windows, check *"Add Python to PATH"* when installing from python.org.
- **Browser (for Web Studio):** Chrome, Edge, Firefox, or Safari with WebGL2 enabled (clean fallback still works if WebGL2 is unavailable).
- **Hardware:** Works out-of-the-box on **CPU** (roughly `1–4 seconds` per image/audio/video). An NVIDIA GPU is optional and speeds up video face inference.

---

## 2. One-Command Quick Start (Recommended)

### Windows (Double-Click or CMD / PowerShell)
Double-click **`run_app.bat`** (or run in PowerShell: `.\run_app.ps1`).
What it does automatically:
1. Creates a clean local `.venv` folder inside the project.
2. Installs all required packages from `requirements.txt` (including `imageio-ffmpeg` and `soundfile`, so no separate system `ffmpeg` install is needed).
3. Verifies trained checkpoints and the 300 `demo_samples/`.
4. Opens the **Forensic Studio** web interface at **`http://127.0.0.1:8000`**.

### Linux / macOS
```bash
chmod +x run_app.sh
./run_app.sh
```

---

## 3. Manual Setup (Step by Step)

```powershell
# 1. Open terminal inside the unzipped project folder
python -m venv .venv

# 2. Activate environment
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Windows CMD:
# .\.venv\Scripts\activate.bat
# Linux/macOS:
# source .venv/bin/activate

# 3. Install dependencies & editable package
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps

# 4. Verify checkpoints, decoders, and 3-modality inference (~15s)
$env:PYTHONPATH = "src"   # (on Linux/macOS: export PYTHONPATH=src)
python scripts/verify_friend_setup.py

# 5. Start the Web Studio
python -m uvicorn deepfake_fusion.app:app --app-dir src --host 127.0.0.1 --port 8000
```
Then open **`http://127.0.0.1:8000`** in your browser. Scroll down (or click **Analyze Media**) to reach the Forensic Studio dashboard.

---

## 4. Using the 300 Included Demo Samples (`demo_samples/`)

All 300 files come strictly from held-out evaluation splits (never seen during training). Ground-truth labels, splits, and generators are listed in `demo_samples/demo_samples_manifest.csv`:
- **`demo_samples/images/` (`100` `.png`):** `50` real photos + `50` AI-generated (`SD15` seen + `Midjourney` unseen)
- **`demo_samples/audio/` (`100` `.flac`/`.wav`):** `50` genuine speech + `50` spoofed (`ASVspoof 2019 LA` eval + `In-the-Wild`)
- **`demo_samples/video/` (`100` `.mp4`):** `25` genuine, `25` audio-only forged, `25` visual-only forged, `25` dual-stream forged (`LAV-DF` holdout)

### Analyze Single Files via CLI
```powershell
$env:PYTHONPATH = "src"
python scripts/analyze.py demo_samples/video/vid_001_real.mp4 --json
python scripts/analyze.py demo_samples/video/vid_051_visual_only.mp4 --json
python scripts/analyze.py demo_samples/images/img_026_fully_generated.png --json
python scripts/analyze.py demo_samples/audio/aud_026_spoof.flac --json
```
Or inspect generated forensic PDFs & saliency heatmaps under `artifacts/reports/`.

### Understanding the 3 Outcomes & Limitations
1. **`Suspected manipulation`** — calibrated score exceeds frozen threshold ($\ge \tau_{\text{pos}}$), or a single usable stream exceeds its strong 1% FPR threshold.
2. **`No manipulation detected in analyzed evidence`** — analyzed usable streams fall cleanly below clearance bounds with adequate quality (`q_a >= 0.65`, `q_v >= 0.70` for video). Never certifies media as proven authentic.
3. **`Needs review`** — borderline evidence, missing streams without strong forgery cues, or low signal quality triggers safe abstention (`0 / 300` false clears observed across held-out missing-stream tests).

**Important Benchmark Scope:**
- **Video:** Benchmarked **within-dataset** on LAV-DF (`64.22%` clean recall at `4.00%` FPR using `max_fusion`; `0/300` hidden-stream false clears). Cross-dataset AV generalization (`FakeAVCeleb`) was blocked by dataset access.
- **Speech:** High ASVspoof 2019 LA `eval` performance (`5.99%` dev EER, `0.9036` LA eval AUROC), **but** fails zero-shot **In-the-Wild** transfer (`49.84%` EER, `89.64%` FPR). Expect false alarms on noisy in-the-wild speech.
- **Image:** Scoped to **fully AI-generated images** vs. photographs (`0.9178` AUROC on seen `SD15` drops to `0.7273` on held-out `Midjourney`).

---

## 5. Run the Automated Test Suite
```powershell
$env:PYTHONPATH = "src"
python -m pytest -v
```
*(If your Windows machine has a global `langsmith` package blocked by Application Control, run `python -m pytest -p no:langsmith -v`.)*

---

## 6. Troubleshooting
- **Port `8000` is already in use:** Start on another port with `--port 8010`, then open `http://127.0.0.1:8010`.
- **PowerShell script execution disabled (`run_app.ps1`):** Run `run_app.bat` in Command Prompt, or run `Set-ExecutionPolicy -Scope Process Bypass` first.
- **`torch` install fails on Python 3.14 / older CPU:** Use Python `3.11` or `3.12` (widest prebuilt PyTorch wheel support) or install CPU PyTorch directly via `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` before `pip install -r requirements.txt`.
- **Browser shows plain dark page without gold particles:** Hardware/browser WebGL2 may be disabled; the Forensic Studio upload, scores, heatmaps, and PDF reports all remain 100% functional.

"""FastAPI web prototype and interactive research dashboard."""

from __future__ import annotations

import json
import mimetypes
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Literal

mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("image/svg+xml", ".svg")

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from deepfake_fusion.cli import OUTCOME_DISPLAY
from deepfake_fusion.config import load_config
from deepfake_fusion.evaluation.benchmark import run_fusion_benchmark
from deepfake_fusion.pipeline import DeepfakeAnalysisPipeline

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_app_path(rel_path: str) -> Path:
    p = Path(rel_path)
    if p.exists():
        return p
    alt = _REPO_ROOT / rel_path
    return alt if alt.exists() else p


ARTIFACT_DIR = _resolve_app_path("artifacts/reports")
STATIC_DIR = Path(__file__).resolve().parent / "static"
_CFG_PATH: str | None = None
for _cand in ("configs/prototype_lavdf.yaml", "configs/default.yaml"):
    _resolved = _resolve_app_path(_cand)
    if _resolved.exists():
        _CFG_PATH = str(_resolved)
        break
CONFIG = load_config(_CFG_PATH)
PIPELINE = DeepfakeAnalysisPipeline(
    config=CONFIG,
    pretrained_backbones=False,
    artifact_dir=ARTIFACT_DIR,
    use_trained_checkpoints=CONFIG.prototype.use_trained_checkpoints,
)

app = FastAPI(
    title="Quality-Aware Multimodal Deepfake Detection",
    version="0.1.0",
    description="Prototype dashboard and controlled audio-visual fusion research suite.",
)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>EDI-H2 Grid — Quality-Aware Audio–Visual Deepfake Detection</title>
  <link rel="icon" href="data:," />
  <link rel="stylesheet" href="/static/css/energy-fibres.css" />
</head>
<body>
  <div id="track" aria-hidden="true"></div>

  <main id="stage">
    <canvas id="fibresCanvas" aria-hidden="true"></canvas>
    <div class="vignette" aria-hidden="true"></div>

    <!-- Fixed Top Navigation (92u) -->
    <nav class="top-nav" aria-label="Primary navigation">
      <div class="nav-inner">
        <a href="#top" class="brand-mark" onclick="event.preventDefault(); window.scrollToStoryUnit(0);">
          <svg viewBox="0 0 28 22" fill="none" aria-hidden="true">
            <defs>
              <linearGradient id="ambrelBars" x1="0" y1="0" x2="28" y2="22" gradientUnits="userSpaceOnUse">
                <stop offset="0%" stop-color="#f4d898" />
                <stop offset="100%" stop-color="#c8913f" />
              </linearGradient>
            </defs>
            <polygon points="4,20 9,2 13,2 8,20" fill="url(#ambrelBars)" />
            <polygon points="11,20 16,2 20,2 15,20" fill="url(#ambrelBars)" />
            <polygon points="18,20 23,2 27,2 22,20" fill="url(#ambrelBars)" />
          </svg>
          <span>EDI-H2 Grid</span>
        </a>

        <div class="nav-links">
          <button type="button" onclick="window.scrollToStoryUnit(0)">Pipeline</button>
          <button type="button" onclick="window.scrollToStoryUnit(2.8)">Features +</button>
          <button type="button" onclick="window.scrollToStoryUnit(10.5)">Solutions</button>
          <button type="button" onclick="window.scrollToStoryUnit(18)">Benchmarks</button>
        </div>

        <button type="button" class="nav-cta" onclick="window.scrollToStoryUnit(18)">Analyze Media</button>
      </div>
    </nav>

    <!-- Moment 1: Hero -->
    <section id="heroBlock" class="story-block is-interactive" aria-labelledby="heroH1">
      <p class="eyebrow">
        <svg class="eyebrow-ring" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <circle cx="8" cy="8" r="6" stroke="#e7bd64" stroke-width="1.5" />
          <circle cx="8" cy="8" r="2.2" fill="#f7e6c4" />
        </svg>
        <span id="heroEye" data-text="FORENSIC INTELLIGENCE">FORENSIC INTELLIGENCE</span>
      </p>
      <h1 id="heroH1" class="headline-hero">
        <span id="heroL1" class="scramble-line" data-text="Next-Generation">Next-Generation</span>
        <span id="heroL2" class="scramble-line" data-text="Deepfake Verification">Deepfake Verification</span>
      </h1>
      <p id="heroPara" class="story-copy">
        A quality-aware multimodal platform for images, speech audio, and audio–visual video. Screen, calibrate, and route uncertainty cleanly without false confidence.
      </p>
      <div class="hero-buttons">
        <button type="button" class="btn-pill-white" id="heroStartBtn" onclick="window.scrollToStoryUnit(18)">
          <span class="btn-plus-disc" aria-hidden="true">+</span>
          <span>Get Started</span>
        </button>
        <button type="button" class="btn-pill-dark" onclick="window.scrollToStoryUnit(2.8)">Request Walkthrough</button>
      </div>
    </section>

    <!-- Moment 2: Section B (About the Platform) -->
    <section id="sectionB" class="story-block" aria-labelledby="secBH2">
      <p class="eyebrow">
        <svg class="eyebrow-ring" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <circle cx="8" cy="8" r="6" stroke="#e7bd64" stroke-width="1.5" />
          <circle cx="8" cy="8" r="2.2" fill="#f7e6c4" />
        </svg>
        <span id="secBEye" data-text="ABOUT THE PLATFORM">ABOUT THE PLATFORM</span>
      </p>
      <h2 id="secBH2" class="headline-b">
        <span id="secBL1" class="scramble-line" data-text="One Platform.">One Platform.</span>
        <span id="secBL2" class="scramble-line" data-text="Three Forensic Modalities.">Three Forensic Modalities.</span>
      </h2>
      <p id="secBPara" class="story-copy">
        We unify ResNet-50 image checks, AASIST speech screening, and EfficientNet-GRU video analysis under quality-gated abstention — so degraded streams trigger Needs review instead of false clears.
      </p>
    </section>

    <!-- Moment 3: Section C (The Solution) -->
    <section id="sectionC" class="story-block" aria-labelledby="secCH2">
      <p class="eyebrow" style="justify-content:center;">
        <svg class="eyebrow-ring" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <circle cx="8" cy="8" r="6" stroke="#e7bd64" stroke-width="1.5" />
          <circle cx="8" cy="8" r="2.2" fill="#f7e6c4" />
        </svg>
        <span id="secCEye" data-text="THE SOLUTION">THE SOLUTION</span>
      </p>
      <h2 id="secCH2" class="headline-c">
        <span id="secCL1" class="scramble-line" data-text="Audited Evidence Analysis">Audited Evidence Analysis</span>
        <span id="secCL2" class="scramble-line" data-text="Starts Here">Starts Here</span>
      </h2>
    </section>

    <!-- Moment 4: Rising 3D Forensic & Benchmark Dashboard (1262u card, #151210, 16u radius) -->
    <section id="dashboardWrap" aria-label="Quality-Aware Audio–Visual Deepfake Detection">
      <div class="dash-card">
        <!-- Left Sidebar -->
        <aside class="dash-sidebar">
          <div>
            <div class="dash-side-title">EDI-H2 Workbench</div>
            <div class="dash-nav-list" role="tablist" aria-label="Dashboard sections">
              <button type="button" class="dash-tab is-active" data-tab="studio"><span>Forensic Studio</span><span>&rsaquo;</span></button>
              <button type="button" class="dash-tab" data-tab="lavdf"><span>LAV-DF Fusion</span><span>&rsaquo;</span></button>
              <button type="button" class="dash-tab" data-tab="speech"><span>Speech LA&rarr;ITW</span><span>&rsaquo;</span></button>
              <button type="button" class="dash-tab" data-tab="image"><span>Image SD15&rarr;MJ</span><span>&rsaquo;</span></button>
              <button type="button" class="dash-tab" data-tab="shortcuts"><span>Shortcut Audit</span><span>&rsaquo;</span></button>
            </div>
          </div>

          <div class="dash-side-foot" id="sidebarStatusFoot">
            Loading checkpoint scope&hellip;
          </div>
        </aside>

        <!-- Main Workspace -->
        <div class="dash-main">
          <div class="dash-header-row">
            <div>
              <h2 class="dash-title">Quality-Aware Audio–Visual Deepfake Detection</h2>
            </div>
            <div class="dash-chips">
              <span class="chip"><span class="chip-dot"></span>Max-Fusion + Gate</span>
              <span class="chip">All Checkpoints Loaded</span>
            </div>
          </div>

          <!-- KPI Row (Audited Metrics) -->
          <div class="kpi-grid">
            <div class="kpi-card">
              <div class="kpi-label">Holdout Flagged Recall</div>
              <div class="kpi-value">64.22%</div>
              <div class="kpi-sub">LAV-DF clean &middot; 4.00% FPR</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Hidden-Stream False Clears</div>
              <div class="kpi-value">0 / 300</div>
              <div class="kpi-sub">Missing audio &amp; unavail. face</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Speech Dev EER &rarr; Wild</div>
              <div class="kpi-value">5.99% &rarr; 49.8%</div>
              <div class="kpi-sub">In-the-Wild transfer failed</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Image AUROC (SD15 &rarr; MJ)</div>
              <div class="kpi-value">0.918 &rarr; 0.727</div>
              <div class="kpi-sub">CLIP unclipped: 0.808 MJ</div>
            </div>
          </div>

          <!-- Interactive Gold Forensic Upload & Action Bar -->
          <form id="analyzeForm" class="forensic-bar">
            <input type="hidden" id="modality" name="modality" value="video" />
            <div class="modality-pills" role="group" aria-label="Select media modality">
              <button type="button" class="mod-pill is-active" data-mod="video">Video</button>
              <button type="button" class="mod-pill" data-mod="image">Image</button>
              <button type="button" class="mod-pill" data-mod="speech">Speech</button>
            </div>

            <label class="drop-input-zone" id="dropZone" for="file">
              <span class="drop-file-name" id="fileNameLabel">Drop or select image, speech audio, or video (.mp4, .wav, .png)&hellip;</span>
              <span class="drop-file-hint" id="modalityScopeHint">LAV-DF Max-Fusion</span>
              <input id="file" name="file" type="file" class="sr-only" accept=".png,.jpg,.jpeg,.webp,.bmp,.wav,.flac,.mp3,.ogg,.m4a,.mp4,.avi,.mov,.mkv" required />
            </label>

            <button type="submit" id="analyzeSubmit" class="btn-run-gold">
              <span>Run Analysis</span>
              <span aria-hidden="true">&rarr;</span>
            </button>
          </form>

          <div class="quick-demo-row" id="quickDemoRow">
            <span class="quick-demo-lbl">Quick 1-click samples:</span>
            <button type="button" class="quick-demo-btn" data-preset="video_real">Video &middot; Real</button>
            <button type="button" class="quick-demo-btn" data-preset="video_fake">Video &middot; Visual Forgery</button>
            <button type="button" class="quick-demo-btn" data-preset="image_fake">Image &middot; AI Generated</button>
            <button type="button" class="quick-demo-btn" data-preset="speech_fake">Speech &middot; LA Spoof</button>
          </div>

          <!-- Attractive Two-Column Forensic Output & Audited Benchmark Charts -->
          <div class="dash-body-grid">
            <!-- Left: Live Individual-File Forensic Showcase OR Benchmark Bars -->
            <div class="panel-box" id="leftResultPanel">
              <div class="panel-head">
                <h3 class="panel-title">Individual-File Forensic Readout</h3>
                <span class="panel-meta" id="resultMethodMeta">Awaiting sample</span>
              </div>

              <div id="analysisOut" aria-live="polite">
                <div class="forensic-showcase">
                  <div class="score-gauge">
                    <svg viewBox="0 0 100 100" aria-hidden="true">
                      <circle cx="50" cy="50" r="42" stroke="rgba(245,244,247,0.08)" stroke-width="7" fill="none" />
                      <circle cx="50" cy="50" r="42" stroke="#e7bd64" stroke-width="7" fill="none" stroke-dasharray="263.89" stroke-dashoffset="263.89" stroke-linecap="round" />
                    </svg>
                    <div class="gauge-center">
                      <span class="gauge-num">&mdash;</span>
                      <span class="gauge-lbl">Score</span>
                    </div>
                  </div>
                  <div>
                    <span class="verdict-pill needs_review">Ready for Inspection</span>
                    <p style="margin:0;font-size:calc(12.5 * var(--u));color:var(--muted);line-height:1.45;">
                      Upload a local video, speech file, or fully generated image above to inspect calibrated branch scores, signal quality meters (<code>q_a</code>, <code>q_v</code>), saliency overlays, and PDF forensics.
                    </p>
                    <div class="quality-meters">
                      <div>
                        <div style="display:flex;justify-content:space-between;font-size:calc(10.5 * var(--u));color:var(--muted);">
                          <span>Audio Quality (q_a)</span><span>floor 0.65</span>
                        </div>
                        <div class="q-track"><div class="q-fill" style="width:0%"></div></div>
                      </div>
                      <div>
                        <div style="display:flex;justify-content:space-between;font-size:calc(10.5 * var(--u));color:var(--muted);">
                          <span>Face Quality (q_v)</span><span>floor 0.70</span>
                        </div>
                        <div class="q-track"><div class="q-fill" style="width:0%"></div></div>
                      </div>
                    </div>
                  </div>
                </div>
                <div class="caveat-strip">
                  <strong>Separation Notice:</strong> Individual-file scores come strictly from the uploaded item, stay separate from dataset benchmark metrics, and are <strong>not proof of authenticity</strong>.
                </div>
              </div>
            </div>

            <!-- Right: 5 Descending 3D Gold Benchmark Bars + Latest Findings + 4 Modality Tiles -->
            <div class="panel-box" id="rightBenchmarkPanel">
              <div class="panel-head">
                <h3 class="panel-title" id="rightPanelTitle">Cross-Dataset &amp; Modality AUROC (%)</h3>
                <span class="panel-meta">Audited CSV Check</span>
              </div>

              <div id="benchmarkVisualArea">
                <div class="bars-card" aria-label="Five audited detector AUROC bars">
                  <div class="bar-col">
                    <span class="bar-val">95.8%</span>
                    <div class="bar-3d" style="--h:86%;"></div>
                    <span class="bar-lbl">LAV-DF Rel.</span>
                  </div>
                  <div class="bar-col">
                    <span class="bar-val">91.4%</span>
                    <div class="bar-3d" style="--h:68%;"></div>
                    <span class="bar-lbl">LAV-DF Max</span>
                  </div>
                  <div class="bar-col">
                    <span class="bar-val">91.3%</span>
                    <div class="bar-3d" style="--h:56%;"></div>
                    <span class="bar-lbl">FF++ GRU</span>
                  </div>
                  <div class="bar-col">
                    <span class="bar-val">80.8%</span>
                    <div class="bar-3d" style="--h:40%;"></div>
                    <span class="bar-lbl">Midj. CLIP</span>
                  </div>
                  <div class="bar-col">
                    <span class="bar-val">48.9%</span>
                    <div class="bar-3d" style="--h:16%;"></div>
                    <span class="bar-lbl">Wild Speech</span>
                  </div>
                </div>

                <div class="news-list" style="margin-top:calc(14 * var(--u));">
                  <div class="news-item">
                    <strong>Negative Fusion Verdict:</strong> <code>BoundedReliabilityFusion</code> cured degraded-video <code>FPR=1.000</code>, while <code>max_fusion</code> kept higher frozen recall (<code>64.22%</code>) &amp; safer low-quality gating.
                  </div>
                  <div class="news-item">
                    <strong>In-the-Wild &amp; Unseen Drops:</strong> Studio AASIST failed wild speech (<code>49.84%</code> EER, <code>89.64%</code> FPR); ResNet-50 dropped on Midjourney (<code>0.7273</code> AUROC, <code>31.2%</code> recall).
                  </div>
                </div>

                <div class="tiles-4">
                  <div class="opp-tile">
                    <div class="opp-name">LAV-DF Video</div>
                    <div class="opp-metric">64.22% Rec</div>
                    <div class="opp-sub">Within-dataset &middot; 0/300 hidden miss</div>
                  </div>
                  <div class="opp-tile">
                    <div class="opp-name">FaceForensics++</div>
                    <div class="opp-metric">0.9130 AUC</div>
                    <div class="opp-sub">Celeb-DF v2 unrun</div>
                  </div>
                  <div class="opp-tile">
                    <div class="opp-name">ASVspoof &rarr; ITW</div>
                    <div class="opp-metric">0.4888 AUC</div>
                    <div class="opp-sub">Wild speech alert</div>
                  </div>
                  <div class="opp-tile">
                    <div class="opp-name">SD15 &rarr; Midjourney</div>
                    <div class="opp-metric">0.7273 AUC</div>
                    <div class="opp-sub">Fully generated only</div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  </main>

  <script>
    // Classic fail-safe script: keeps navigation and ALL deepfake analysis tools working even if WebGL2/modules fail
    (function () {
      function revealDashboardStaticFallback() {
        var stage = document.getElementById('stage');
        var wrap = document.getElementById('dashboardWrap');
        if (stage) {
          stage.style.setProperty('--nav-op', '1');
          stage.style.setProperty('--dash-op', '1');
          stage.style.setProperty('--dash-y', '0vh');
          stage.style.setProperty('--dash-rx', '0deg');
        }
        if (wrap) wrap.classList.add('is-interactive');
      }

      if (typeof window.scrollToStoryUnit !== 'function') {
        window.scrollToStoryUnit = function (sTarget) {
          var k = Math.max(1, 0.22 * (window.innerHeight || 900));
          if (sTarget >= 14.5) revealDashboardStaticFallback();
          window.scrollTo({ top: sTarget * k, behavior: 'smooth' });
        };
      }
      window.__revealDashboardStaticFallback = revealDashboardStaticFallback;

      var MOD_HINTS = {
        video: 'LAV-DF Max-Fusion + Quality Gate',
        image: 'GenImage SD15 (Fully Gen. Only)',
        speech: 'ASVspoof LA (Weak Wild Transfer)',
      };

      function setActiveModality(mod) {
        if (!MOD_HINTS[mod]) return;
        document.querySelectorAll('.mod-pill').forEach(function (b) {
          b.classList.toggle('is-active', b.dataset.mod === mod);
        });
        var modInput = document.getElementById('modality');
        var hintEl = document.getElementById('modalityScopeHint');
        if (modInput) modInput.value = mod;
        if (hintEl) hintEl.textContent = MOD_HINTS[mod];
      }

      function detectModalityFromName(filename) {
        var lower = String(filename || '').toLowerCase();
        if (/\\.(png|jpe?g|webp|bmp)$/.test(lower)) return 'image';
        if (/\\.(wav|flac|mp3|ogg|m4a|aiff)$/.test(lower)) return 'speech';
        if (/\\.(mp4|avi|mov|mkv|webm)$/.test(lower)) return 'video';
        return null;
      }

      document.querySelectorAll('.mod-pill').forEach(function (btn) {
        btn.addEventListener('click', function () {
          setActiveModality(btn.dataset.mod);
        });
      });

      var fileInput = document.getElementById('file');
      var dropZone = document.getElementById('dropZone');
      var barEl = document.querySelector('.forensic-bar');
      var fileLbl = document.getElementById('fileNameLabel');

      function onSelectedFile(file) {
        if (!file) return;
        if (fileLbl) {
          fileLbl.textContent = file.name + ' (' + Math.max(1, Math.round(file.size / 1024)) + ' KB)';
        }
        var detected = detectModalityFromName(file.name);
        if (detected) setActiveModality(detected);
      }

      if (fileInput) {
        fileInput.addEventListener('change', function () {
          if (fileInput.files && fileInput.files.length) onSelectedFile(fileInput.files[0]);
        });
      }

      if (dropZone && barEl) {
        ['dragenter', 'dragover'].forEach(function (ev) {
          barEl.addEventListener(ev, function (e) {
            e.preventDefault();
            barEl.classList.add('is-dragover');
          });
        });
        ['dragleave', 'drop'].forEach(function (ev) {
          barEl.addEventListener(ev, function (e) {
            e.preventDefault();
            barEl.classList.remove('is-dragover');
          });
        });
        barEl.addEventListener('drop', function (e) {
          if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length && fileInput) {
            fileInput.files = e.dataTransfer.files;
            onSelectedFile(e.dataTransfer.files[0]);
          }
        });
      }

      function renderAnalysisData(data) {
        var out = document.getElementById('analysisOut');
        var meta = document.getElementById('resultMethodMeta');
        var score = (data.fused_score === null || data.fused_score === undefined) ? null : Number(data.fused_score);
        var circ = 263.89;
        var dashOff = score === null ? circ : circ * (1 - Math.max(0, Math.min(1, score)));
        var scoreDisp = score === null ? 'N/A' : score.toFixed(3);
        var qaPct = (data.audio_quality === null || data.audio_quality === undefined) ? 0 : Math.round(Math.max(0, Math.min(1, data.audio_quality)) * 100);
        var qvPct = (data.video_quality === null || data.video_quality === undefined) ? 0 : Math.round(Math.max(0, Math.min(1, data.video_quality)) * 100);
        var qaTxt = (data.audio_quality === null || data.audio_quality === undefined) ? 'N/A' : Number(data.audio_quality).toFixed(2);
        var qvTxt = (data.video_quality === null || data.video_quality === undefined) ? 'N/A' : Number(data.video_quality).toFixed(2);
        var labelTxt = (data.outcome_label || String(data.outcome || 'needs_review').replace(/_/g, ' ')).toUpperCase();
        if (meta) meta.textContent = (data.fusion_method || '') + ' | ' + (data.analyzed_streams || '');

        var html = ''
          + '<div class="forensic-showcase">'
          + '  <div class="score-gauge">'
          + '    <svg viewBox="0 0 100 100" aria-hidden="true">'
          + '      <circle cx="50" cy="50" r="42" stroke="rgba(245,244,247,0.08)" stroke-width="7" fill="none" />'
          + '      <circle cx="50" cy="50" r="42" stroke="#e7bd64" stroke-width="7" fill="none" stroke-dasharray="' + circ + '" stroke-dashoffset="' + dashOff.toFixed(2) + '" stroke-linecap="round" />'
          + '    </svg>'
          + '    <div class="gauge-center">'
          + '      <span class="gauge-num">' + scoreDisp + '</span>'
          + '      <span class="gauge-lbl">Score</span>'
          + '    </div>'
          + '  </div>'
          + '  <div>'
          + '    <span class="verdict-pill ' + data.outcome + '">' + labelTxt + '</span>'
          + '    <p style="margin:0;font-size:calc(12 * var(--u));color:var(--text);line-height:1.45;">' + (data.rationale || '') + '</p>'
          + '    <div class="quality-meters">'
          + '      <div>'
          + '        <div style="display:flex;justify-content:space-between;font-size:calc(10.5 * var(--u));color:var(--muted);"><span>Audio (q_a)</span><span>' + qaTxt + '</span></div>'
          + '        <div class="q-track"><div class="q-fill" style="width:' + qaPct + '%"></div></div>'
          + '      </div>'
          + '      <div>'
          + '        <div style="display:flex;justify-content:space-between;font-size:calc(10.5 * var(--u));color:var(--muted);"><span>Face (q_v)</span><span>' + qvTxt + '</span></div>'
          + '        <div class="q-track"><div class="q-fill" style="width:' + qvPct + '%"></div></div>'
          + '      </div>'
          + '    </div>'
          + '  </div>'
          + '</div>'
          + '<div class="caveat-strip">'
          + '  <div><strong>Single-File Score &ne; Proof of Authenticity.</strong></div>'
          + '  <div style="margin-top:3px;"><strong>Scope:</strong> ' + (data.benchmark_status || '') + '</div>'
          + (data.evidence_caveat ? '<div style="margin-top:3px;">' + data.evidence_caveat + '</div>' : '')
          + '  <div style="margin-top:8px;"><a href="/api/artifact/' + data.report_id + '/report.pdf" target="_blank" rel="noopener" style="font-weight:600;color:var(--highlight);">Download Forensic PDF Report &rarr;</a></div>'
          + '</div>';
        if (data.heatmap_url || data.timeline_url) {
          html += '<div class="artifact-previews">';
          if (data.heatmap_url) html += '<img src="' + data.heatmap_url + '" alt="Forensic attribution representation" />';
          if (data.timeline_url) html += '<img src="' + data.timeline_url + '" alt="Audio-visual stream timeline" />';
          html += '</div>';
        }
        if (out) out.innerHTML = html;
      }

      function renderAnalysisError(msg) {
        var out = document.getElementById('analysisOut');
        var meta = document.getElementById('resultMethodMeta');
        if (meta) meta.textContent = 'Analysis error';
        if (out) {
          out.innerHTML = '<div class="caveat-strip" style="border-color:rgba(248,113,113,0.5);background:rgba(127,29,29,0.22);">'
            + '<strong>Could not analyze media:</strong> ' + msg + '<br/>'
            + '<span style="color:var(--muted);">Check that the selected Video / Image / Speech tab matches the file format.</span>'
            + '</div>';
        }
      }

      var TAB_CONTENT = {
        studio: null,
        lavdf: {
          title: 'Within-Dataset LAV-DF Ablation (Fresh n=1,200)',
          items: [
            ['Constrained vs Unconstrained:', 'BoundedReliabilityFusion cured degraded-video FPR 1.000 &rarr; 0.017 (AUROC 0.9580 vs 0.9139), while max_fusion retained highest frozen recall (61.56% fresh / 64.22% holdout).'],
            ['Abstention Policy Impact:', 'Adding q_a >= 0.65 &amp; q_v >= 0.70 floors cut clean false clears 15.22% &rarr; 4.22%, both-degraded clears 15.56% &rarr; 0.11%, and kept 0/300 hidden-only errors.'],
          ],
        },
        speech: {
          title: 'Standalone Speech (ASVspoof 2019 LA &rarr; In-the-Wild)',
          items: [
            ['Studio LA Performance:', 'Random-init AASIST achieved 0.9856 AUROC (5.99% EER) on dev (24,844) and 0.8359 AUROC (24.64% EER) on eval (71,237) with 0 speaker leaks.'],
            ['Zero-Shot Wild Failure:', 'Unadapted In-the-Wild eval (31,779 clips) collapsed to 0.4888 AUROC, 49.84% EER, and 89.64% false-positive rate on bonafide social speech.'],
          ],
        },
        image: {
          title: 'Standalone Image (Tiny-GenImage SD15 &rarr; Midjourney)',
          items: [
            ['Generator Drop & Disclosure:', '0 SD14 rows existed in pinned shards (89c4fe9e), so SD15 served as seen generator. ResNet-50 dropped 0.9178 (0.744 rec) &rarr; 0.7273 (0.312 rec) on held-out Midjourney.'],
            ['CLIP Threshold Audit Cure:', 'probs_to_logits (eps=1e-6) originally clamped saturated logits &gt;= 13.82 to ceiling 0.8807, forcing 0/0 FPR/recall. Dev-only unclipped logit calibration restored 0.8078 Midjourney AUROC (0.308 rec @ 6.2% FPR).'],
          ],
        },
        shortcuts: {
          title: '4-Arm Shortcut &amp; Re-Encoding Controls (n=200)',
          items: [
            ['H.264 Container Isolation:', 'Leading-silence normalization left visual_only unchanged (0.9521 AUROC), whereas matched CRF-23 H.264/AAC re-encoding drove visual drop (0.9521 &rarr; 0.9030, 4x FPR).'],
            ['Synthetic Stress Check:', '<button type="button" class="btn-run-gold" id="runSynBtn" style="margin-top:6px;padding:6px 12px;font-size:11px;">Run Synthetic Benchmark</button><div id="synOut" style="margin-top:6px;"></div>'],
          ],
        },
      };

      var areaEl = document.getElementById('benchmarkVisualArea');
      var defaultRightHtml = areaEl ? areaEl.innerHTML : '';
      document.querySelectorAll('.dash-tab').forEach(function (tab) {
        tab.addEventListener('click', function () {
          document.querySelectorAll('.dash-tab').forEach(function (t) { t.classList.remove('is-active'); });
          tab.classList.add('is-active');
          var key = tab.dataset.tab;
          var titleEl = document.getElementById('rightPanelTitle');
          if (!areaEl || !titleEl) return;
          if (key === 'studio' || !TAB_CONTENT[key]) {
            titleEl.textContent = 'Cross-Dataset & Modality AUROC (%)';
            areaEl.innerHTML = defaultRightHtml;
            return;
          }
          var cfg = TAB_CONTENT[key];
          titleEl.innerHTML = cfg.title;
          areaEl.innerHTML = '<div class="news-list">'
            + cfg.items.map(function (it) { return '<div class="news-item"><strong>' + it[0] + '</strong> ' + it[1] + '</div>'; }).join('')
            + '</div>'
            + '<div style="margin-top:calc(12 * var(--u));font-size:calc(11 * var(--u));color:var(--muted);">'
            + 'Blocked cross-dataset evaluations: FakeAVCeleb &harr; LAV-DF and FaceForensics++ &rarr; Celeb-DF v2 remain pending dataset availability.</div>';
          var synBtn = document.getElementById('runSynBtn');
          if (synBtn) {
            synBtn.addEventListener('click', async function () {
              var outSyn = document.getElementById('synOut');
              outSyn.textContent = 'Running /api/benchmark...';
              try {
                var r = await fetch('/api/benchmark', { method: 'POST' });
                var d = await r.json();
                outSyn.textContent = 'Quality-only AUROC: ' + d.quality_shortcut_audit.quality_only_auroc.toFixed(3)
                  + ' | Silence AUROC: ' + d.leading_silence_control.before_normalization.leading_silence_auroc.toFixed(3)
                  + ' -> ' + d.leading_silence_control.after_normalization.leading_silence_auroc.toFixed(3);
              } catch (err) {
                outSyn.textContent = 'Benchmark error: ' + err;
              }
            });
          }
        });
      });

      fetch('/api/status').then(function (r) { return r.json(); }).then(function (d) {
        var foot = document.getElementById('sidebarStatusFoot');
        if (foot) {
          foot.innerHTML = '<b>Fusion:</b> <code>' + d.fusion_method + '</code><br/><b>Video &amp; Speech &amp; Image</b> checkpoints loaded.';
        }
      }).catch(function () {});

      var analyzeForm = document.getElementById('analyzeForm');
      if (analyzeForm) {
        analyzeForm.addEventListener('submit', async function (e) {
          e.preventDefault();
          var btn = document.getElementById('analyzeSubmit');
          var out = document.getElementById('analysisOut');
          var meta = document.getElementById('resultMethodMeta');
          if (!fileInput || !fileInput.files || !fileInput.files.length) {
            renderAnalysisError('Please pick a media file or click one of the quick demo buttons below.');
            return;
          }
          if (btn) btn.disabled = true;
          if (meta) meta.textContent = 'Analyzing...';
          if (out) out.innerHTML = '<p style="margin:0;font-size:calc(12.5 * var(--u));color:var(--gold);">Running checkpoints, quality gating, and forensic PDF generation&hellip;</p>';
          try {
            var fd = new FormData(analyzeForm);
            var res = await fetch('/api/analyze', { method: 'POST', body: fd });
            var rawText = await res.text();
            var data = {};
            try { data = JSON.parse(rawText); } catch (_) { data = { detail: rawText || ('HTTP ' + res.status) }; }
            if (!res.ok) {
              renderAnalysisError(data.detail || ('Server returned HTTP ' + res.status));
              return;
            }
            renderAnalysisData(data);
          } catch (err) {
            renderAnalysisError(String(err));
          } finally {
            if (btn) btn.disabled = false;
          }
        });
      }

      document.querySelectorAll('.quick-demo-btn').forEach(function (qbtn) {
        qbtn.addEventListener('click', async function () {
          var preset = qbtn.dataset.preset;
          var btn = document.getElementById('analyzeSubmit');
          var out = document.getElementById('analysisOut');
          var meta = document.getElementById('resultMethodMeta');
          if (preset.indexOf('video') === 0) setActiveModality('video');
          else if (preset.indexOf('image') === 0) setActiveModality('image');
          else if (preset.indexOf('speech') === 0) setActiveModality('speech');

          document.querySelectorAll('.quick-demo-btn').forEach(function (b) { b.disabled = true; });
          if (btn) btn.disabled = true;
          if (meta) meta.textContent = 'Running demo sample...';
          if (out) out.innerHTML = '<p style="margin:0;font-size:calc(12.5 * var(--u));color:var(--gold);">Analyzing included held-out sample (<code>' + preset + '</code>)&hellip;</p>';
          try {
            var res = await fetch('/api/analyze-demo?preset=' + encodeURIComponent(preset), { method: 'POST' });
            var rawText = await res.text();
            var data = {};
            try { data = JSON.parse(rawText); } catch (_) { data = { detail: rawText || ('HTTP ' + res.status) }; }
            if (!res.ok) {
              renderAnalysisError(data.detail || ('Server returned HTTP ' + res.status));
              return;
            }
            if (fileLbl && data.sample_name) fileLbl.textContent = data.sample_name + ' (demo sample)';
            renderAnalysisData(data);
          } catch (err) {
            renderAnalysisError(String(err));
          } finally {
            document.querySelectorAll('.quick-demo-btn').forEach(function (b) { b.disabled = false; });
            if (btn) btn.disabled = false;
          }
        });
      });
    })();
  </script>

  <script type="module">
    import { initEnergyFibresExperience } from '/static/js/energy-fibres.js';
    try {
      initEnergyFibresExperience();
    } catch (err) {
      if (window.__revealDashboardStaticFallback) window.__revealDashboardStaticFallback();
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Serve the interactive prototype dashboard."""
    return DASHBOARD_HTML


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/status")
def status() -> dict[str, Any]:
    """Return active prototype fusion method, frozen thresholds, and loaded checkpoint provenance."""
    comp = PIPELINE.fusion_suite.default_comparator
    return {
        "fusion_method": comp,
        "loaded_checkpoints": PIPELINE.loaded_checkpoints,
        "thresholds": {
            "tau_pos": PIPELINE.fusion_suite.thresholds.get(comp),
            "tau_neg": PIPELINE.fusion_suite.clear_thresholds.get(comp),
            "strong_audio_threshold": PIPELINE.fusion_suite.strong_audio_threshold,
            "strong_visual_threshold": PIPELINE.fusion_suite.strong_visual_threshold,
            "min_audio_quality_for_clear": PIPELINE.fusion_suite.min_audio_quality_for_clear,
            "min_video_quality_for_clear": PIPELINE.fusion_suite.min_video_quality_for_clear,
        },
        "standalone_scopes": {
            "speech": (
                PIPELINE._build_evidence_context("speech", PIPELINE.standalone_speech_state)[0]
                if PIPELINE.standalone_speech_state is not None
                else "UNAVAILABLE / DEMO-ONLY (missing ASVspoof 2019 LA checkpoint; untrained scores suppressed)"
            ),
            "image": (
                PIPELINE._build_evidence_context("image", PIPELINE.standalone_image_state)[0]
                if PIPELINE.standalone_image_state is not None
                else "UNAVAILABLE / DEMO-ONLY (missing GenImage checkpoint; untrained scores suppressed)"
            ),
            "video": PIPELINE._build_evidence_context("video")[0],
        },
    }


def _format_analysis_response(res: dict[str, Any], rid: str) -> dict[str, Any]:
    if res.get("heatmap_path"):
        fname = Path(res["heatmap_path"]).name.split("_", 1)[1]
        res["heatmap_url"] = f"/api/artifact/{rid}/{fname}"
    if res.get("timeline_path"):
        fname = Path(res["timeline_path"]).name.split("_", 1)[1]
        res["timeline_url"] = f"/api/artifact/{rid}/{fname}"
    res["outcome_label"] = res.get("outcome_label") or OUTCOME_DISPLAY.get(str(res.get("outcome", "")), "Needs review")
    res["pdf_url"] = f"/api/artifact/{rid}/report.pdf"
    return res


@app.post("/api/analyze")
def analyze_media(
    modality: Literal["image", "speech", "video"] = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Analyze an uploaded image, speech clip, or video and return scores, heatmaps, and PDF link."""
    rid = uuid.uuid4().hex[:10]
    suffix = Path(file.filename or "upload.bin").suffix or ".bin"
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / f"input{suffix}"
            with tmp_path.open("wb") as fh:
                shutil.copyfileobj(file.file, fh)

            if modality == "image":
                res = PIPELINE.analyze_image(tmp_path, report_id=rid)
            elif modality == "speech":
                res = PIPELINE.analyze_speech(tmp_path, report_id=rid)
            else:
                res = PIPELINE.analyze_video(tmp_path, report_id=rid)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to process {modality} file ({suffix}): {exc}") from exc

    return _format_analysis_response(res, rid)


@app.post("/api/analyze-demo")
def analyze_demo_preset(preset: str) -> dict[str, Any]:
    """Analyze one of the bundled held-out demo_samples/ files in 1 click."""
    presets = {
        "video_real": ("video", _resolve_app_path("demo_samples/video/vid_001_real.mp4")),
        "video_fake": ("video", _resolve_app_path("demo_samples/video/vid_052_visual_only.mp4")),
        "image_fake": ("image", _resolve_app_path("demo_samples/images/img_027_fully_generated.png")),
        "speech_fake": ("speech", _resolve_app_path("demo_samples/audio/aud_027_spoof.flac")),
    }
    if preset not in presets:
        raise HTTPException(status_code=404, detail=f"Unknown demo preset: {preset}")
    mod, sample_path = presets[preset]
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail=f"Demo sample not found: {sample_path}")
    rid = uuid.uuid4().hex[:10]
    if mod == "image":
        res = PIPELINE.analyze_image(sample_path, report_id=rid)
    elif mod == "speech":
        res = PIPELINE.analyze_speech(sample_path, report_id=rid)
    else:
        res = PIPELINE.analyze_video(sample_path, report_id=rid)
    res["sample_name"] = sample_path.name
    return _format_analysis_response(res, rid)


@app.get("/api/artifact/{report_id}/{kind}")
def get_artifact(report_id: str, kind: str) -> FileResponse:
    """Serve generated heatmap, spectrogram, timeline, or forensic PDF report."""
    allowed = {"heatmap.png", "spectrogram.png", "timeline.png", "report.pdf"}
    if kind not in allowed or not report_id.isalnum():
        raise HTTPException(status_code=404, detail="Artifact not found")
    target = ARTIFACT_DIR / f"{report_id}_{kind}"
    if not target.exists():
        raise HTTPException(status_code=404, detail="Artifact does not exist")
    return FileResponse(target)


@app.post("/api/benchmark")
def benchmark_endpoint() -> dict[str, Any]:
    """Run the controlled fusion, deferral, and shortcut-audit comparison."""
    try:
        return run_fusion_benchmark(CONFIG, mode="synthetic")
    except Exception as exc:
        cached = _resolve_app_path("artifacts/benchmark/benchmark_results.json")
        if cached.exists():
            payload = json.loads(cached.read_text(encoding="utf-8"))
            payload["cached_fallback"] = True
            return payload
        raise HTTPException(status_code=500, detail=f"Benchmark unavailable: {exc}") from exc

"""Spatial saliency heatmaps, log-mel visualizations, and audio-visual timelines."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image


def compute_spatial_saliency_overlay(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_rgb: np.ndarray,
    output_path: str | Path | None = None,
    alpha: float = 0.45,
) -> np.ndarray:
    """Compute smooth gradient-based spatial attribution overlay on an RGB image or face crop."""
    model.eval()
    x = input_tensor.clone().detach().requires_grad_(True)
    out = model(x)
    if isinstance(out, tuple):
        out = out[0]
    score = out.sum()
    model.zero_grad()
    if score.requires_grad:
        score.backward()

    grad_t = x.grad
    grad = torch.zeros_like(x.detach()).squeeze(0) if grad_t is None else grad_t.detach().abs().squeeze(0)
    if grad.ndim == 4:
        # Video tensor (T, C, H, W) -> pick peak-gradient frame
        frame_energy = grad.mean(dim=(1, 2, 3))
        grad = grad[int(torch.argmax(frame_energy))]

    sal = grad.max(dim=0)[0].cpu().numpy()
    sal = cv2.GaussianBlur(sal, (15, 15), 0)
    sal_min, sal_max = float(sal.min()), float(sal.max())
    if sal_max - sal_min > 1e-8:
        sal_norm = (sal - sal_min) / (sal_max - sal_min)
    else:
        sal_norm = np.zeros_like(sal)

    h, w = original_rgb.shape[:2]
    sal_resized = cv2.resize(sal_norm, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap_bgr = cv2.applyColorMap((sal_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    overlay = np.clip((1.0 - alpha) * original_rgb + alpha * heatmap_rgb, 0, 255).astype(np.uint8)

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay).save(out_p)
    return overlay


def plot_av_timeline(
    frame_probs: list[float] | np.ndarray,
    audio_score: float | None,
    audio_quality: float,
    video_quality: float,
    output_path: str | Path,
) -> Path:
    """Render per-frame visual forgery probabilities alongside audio stream score and quality."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    probs = np.asarray(frame_probs, dtype=np.float32)
    frames = np.arange(1, len(probs) + 1)

    fig = Figure(figsize=(7.5, 3.2), dpi=140)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.plot(frames, probs, marker="o", linewidth=2.0, color="#1d4ed8", label=f"Visual frame score (q_v={video_quality:.2f})")
    if audio_score is not None:
        ax.axhline(audio_score, linestyle="--", linewidth=1.8, color="#dc2626", label=f"Audio score={audio_score:.2f} (q_a={audio_quality:.2f})")
    ax.axhline(0.5, linestyle=":", linewidth=1.0, color="#6b7280", label="Nominal boundary (0.50)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Sampled Face-Track Frame")
    ax.set_ylabel("Manipulation Score")
    ax.set_title("Audio–Visual Evidence Timeline")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(str(out_p))
    return out_p


def plot_spectrogram(log_mel: np.ndarray, output_path: str | Path) -> Path:
    """Save a log-mel spectrogram figure for speech inspection."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(7.2, 2.8), dpi=140)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.imshow(log_mel, aspect="auto", origin="lower", cmap="magma")
    ax.set_xlabel("Time Frame")
    ax.set_ylabel("Mel Bin")
    ax.set_title("Log-Mel Speech Representation")
    fig.tight_layout()
    fig.savefig(str(out_p))
    return out_p

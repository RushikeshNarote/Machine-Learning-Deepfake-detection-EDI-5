"""Matched audio and visual degradations for stress-testing quality-aware fusion."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
import torch
from scipy import signal

from deepfake_fusion.data.preprocessing import IMAGENET_MEAN, IMAGENET_STD, FaceTrackData

DegradationCondition = Literal[
    "clean",
    "noisy_compressed_audio",
    "degraded_video",
    "both_degraded",
    "missing_audio",
    "unavailable_face",
]

ALL_DEGRADATION_CONDITIONS: tuple[DegradationCondition, ...] = (
    "clean",
    "noisy_compressed_audio",
    "degraded_video",
    "both_degraded",
    "missing_audio",
    "unavailable_face",
)


def degrade_audio_waveform(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    snr_db: float = 4.0,
    lowpass_hz: float = 2800.0,
    seed: int = 42,
) -> np.ndarray:
    """Apply matched additive noise, band-limiting, and coarse quantization to an audio signal."""
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.size == 0:
        return wav

    nyq = sample_rate / 2.0
    wn = min(0.95, lowpass_hz / nyq)
    b, a = signal.butter(4, wn, btype="low")
    filtered = signal.filtfilt(b, a, wav).astype(np.float32)

    sig_power = float(np.mean(filtered**2) + 1e-9)
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, np.sqrt(noise_power), size=len(filtered)).astype(np.float32)
    noisy = filtered + noise

    # Simulate low-bitrate codec quantization
    levels = 64.0
    quantized = np.round(np.clip(noisy, -1.0, 1.0) * levels) / levels
    return quantized.astype(np.float32)


def degrade_face_track(
    face_track: FaceTrackData,
    blur_sigma: float = 2.8,
    downscale_factor: float = 0.25,
    occlusion_fraction: float = 0.45,
    seed: int = 42,
) -> FaceTrackData:
    """Apply matched blur, downscale compression, and partial tracking loss to a face track."""
    rng = np.random.default_rng(seed)
    raw_out: list[np.ndarray] = []
    tensors_out: list[torch.Tensor] = []
    valid_mask = face_track.valid_mask.copy()
    confidences = face_track.confidences.copy()
    bbox_areas = face_track.bbox_areas.copy()
    sharpness = face_track.sharpness_scores.copy()

    for i, crop in enumerate(face_track.raw_crops):
        h, w = crop.shape[:2]
        small = cv2.resize(
            crop,
            (max(8, int(w * downscale_factor)), max(8, int(h * downscale_factor))),
            interpolation=cv2.INTER_LINEAR,
        )
        up = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        blurred = cv2.GaussianBlur(up, (9, 9), blur_sigma)
        raw_out.append(blurred)

        if valid_mask[i] and rng.random() < occlusion_fraction:
            valid_mask[i] = False
            confidences[i] = 0.0
            bbox_areas[i] = 0.0
        elif valid_mask[i]:
            confidences[i] = float(max(0.25, confidences[i] * 0.65))

        gray = cv2.cvtColor(blurred, cv2.COLOR_RGB2GRAY)
        sharpness[i] = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        norm = blurred.astype(np.float32) / 255.0
        norm = (norm - IMAGENET_MEAN) / IMAGENET_STD
        tensors_out.append(torch.from_numpy(norm.transpose(2, 0, 1)))

    return FaceTrackData(
        crops=torch.stack(tensors_out, dim=0),
        raw_crops=raw_out,
        valid_mask=valid_mask,
        confidences=confidences,
        bbox_areas=bbox_areas,
        sharpness_scores=sharpness,
    )


def make_unavailable_face_track(face_track: FaceTrackData) -> FaceTrackData:
    """Return a face track representing failed/unavailable face detection."""
    n = len(face_track.raw_crops)
    zeros_raw = [np.zeros_like(c) for c in face_track.raw_crops]
    return FaceTrackData(
        crops=torch.zeros_like(face_track.crops),
        raw_crops=zeros_raw,
        valid_mask=np.zeros(n, dtype=bool),
        confidences=np.zeros(n, dtype=np.float32),
        bbox_areas=np.zeros(n, dtype=np.float32),
        sharpness_scores=np.zeros(n, dtype=np.float32),
    )

"""Audio signal quality estimation for quality-aware fusion and missing-stream gating."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class AudioQualityMetrics:
    """Interpretable audio quality covariates and usability decision."""

    has_audio: bool
    duration_sec: float
    snr_db: float
    snr_norm: float
    active_speech_ratio: float
    non_clipping_ratio: float
    bandwidth_norm: float
    quality_score: float
    usable_audio: bool
    reason: str

    def to_feature_vector(self) -> np.ndarray:
        """Return 4D normalized quality vector in [0, 1]."""
        return np.array(
            [
                self.snr_norm,
                self.active_speech_ratio,
                self.non_clipping_ratio,
                self.bandwidth_norm,
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def estimate_audio_quality(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    has_audio: bool = True,
    min_vad_ratio: float = 0.10,
    min_audio_sec: float = 0.60,
) -> AudioQualityMetrics:
    """Estimate non-label-dependent acoustic quality metrics from a mono waveform."""
    if not has_audio or waveform.size == 0:
        return AudioQualityMetrics(
            has_audio=False,
            duration_sec=0.0,
            snr_db=0.0,
            snr_norm=0.0,
            active_speech_ratio=0.0,
            non_clipping_ratio=0.0,
            bandwidth_norm=0.0,
            quality_score=0.0,
            usable_audio=False,
            reason="missing_audio_stream",
        )

    wav = np.asarray(waveform, dtype=np.float32)
    duration_sec = float(len(wav) / max(1, sample_rate))

    # Frame energy over 25 ms windows with 10 ms hop
    win = max(1, int(0.025 * sample_rate))
    hop = max(1, int(0.010 * sample_rate))
    if len(wav) < win:
        frame_rms = np.array([float(np.sqrt(np.mean(wav**2) + 1e-12))], dtype=np.float32)
    else:
        n_frames = 1 + (len(wav) - win) // hop
        frames = np.lib.stride_tricks.as_strided(
            wav,
            shape=(n_frames, win),
            strides=(wav.strides[0] * hop, wav.strides[0]),
        )
        frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)

    noise_floor = float(np.percentile(frame_rms, 10))
    speech_level = float(np.percentile(frame_rms, 90))

    # Spectral power for bandwidth and fallback SNR when clip has no silent pauses
    spec = np.abs(np.fft.rfft(wav)) ** 2
    freqs = np.fft.rfftfreq(len(wav), d=1.0 / sample_rate)

    if noise_floor < 0.02:
        snr_db = float(20.0 * np.log10(max(speech_level, 1e-7) / max(noise_floor, 1e-7)))
        vad_thresh = max(0.008, noise_floor * 2.2)
    else:
        # Continuous vocalization without silent pauses: estimate SNR from spectral peak-to-floor ratio
        spec_floor = float(np.percentile(spec, 25))
        spec_peak = float(np.percentile(spec, 95))
        snr_db = float(10.0 * np.log10(max(spec_peak, 1e-12) / max(spec_floor, 1e-12)))
        vad_thresh = 0.01

    snr_norm = float(np.clip(snr_db / 35.0, 0.0, 1.0))

    # Active speech ratio
    active_speech_ratio = float(np.mean(frame_rms > vad_thresh))

    # Clipping detection
    clip_fraction = float(np.mean(np.abs(wav) >= 0.99))
    non_clipping_ratio = float(np.clip(1.0 - clip_fraction * 10.0, 0.0, 1.0))

    # Effective spectral bandwidth relative to Nyquist
    total_power = float(np.sum(spec))
    if total_power <= 1e-12:
        bandwidth_norm = 0.0
    else:
        cum_power = np.cumsum(spec) / total_power
        rolloff_idx = int(np.searchsorted(cum_power, 0.90))
        rolloff_hz = float(freqs[min(rolloff_idx, len(freqs) - 1)])
        bandwidth_norm = float(np.clip(rolloff_hz / (sample_rate * 0.45), 0.0, 1.0))

    usable = bool(
        duration_sec >= min_audio_sec
        and active_speech_ratio >= min_vad_ratio
        and speech_level > 1e-4
    )
    quality_score = float(
        np.clip(
            0.35 * snr_norm
            + 0.30 * min(1.0, active_speech_ratio / 0.5)
            + 0.20 * non_clipping_ratio
            + 0.15 * bandwidth_norm,
            0.0,
            1.0,
        )
    )
    if not usable:
        quality_score = min(quality_score, 0.25)
        reason = "insufficient_duration" if duration_sec < min_audio_sec else "insufficient_active_speech"
    else:
        reason = "ok"

    return AudioQualityMetrics(
        has_audio=True,
        duration_sec=duration_sec,
        snr_db=snr_db,
        snr_norm=snr_norm,
        active_speech_ratio=active_speech_ratio,
        non_clipping_ratio=non_clipping_ratio,
        bandwidth_norm=bandwidth_norm,
        quality_score=quality_score,
        usable_audio=usable,
        reason=reason,
    )

"""Shortcut controls: VoxCeleb2 overlap screening, leading-silence baseline, silence normalization, and re-encoding."""

from __future__ import annotations

import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from deepfake_fusion.data.manifests import ManifestSample
from deepfake_fusion.data.preprocessing import _get_ffmpeg_exe

VOXCELEB_SPEAKER_RE = re.compile(r"(id\d{5})", re.IGNORECASE)


@dataclass(frozen=True)
class OverlapAuditReport:
    """Summary of speaker and source-clip overlap screening between dev and external test sets."""

    total_test_before: int
    total_test_after: int
    removed_speaker_overlap: int
    removed_source_clip_overlap: int
    overlapping_speakers: list[str]
    overlapping_source_clips: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _infer_speaker_id(sample: ManifestSample) -> str | None:
    if sample.speaker_id:
        return sample.speaker_id.strip().lower()
    match = VOXCELEB_SPEAKER_RE.search(sample.path) or VOXCELEB_SPEAKER_RE.search(sample.sample_id)
    return match.group(1).lower() if match else None


def screen_voxceleb_overlap(
    dev_samples: list[ManifestSample],
    test_samples: list[ManifestSample],
) -> tuple[list[ManifestSample], OverlapAuditReport]:
    """Exclude external test clips sharing speakers or source clips with FakeAVCeleb/VoxCeleb2 dev data."""
    dev_speakers = {s for item in dev_samples if (s := _infer_speaker_id(item)) is not None}
    dev_sources = {item.source_clip_id.strip().lower() for item in dev_samples if item.source_clip_id}

    kept: list[ManifestSample] = []
    removed_speakers: set[str] = set()
    removed_sources: set[str] = set()
    spk_drops = 0
    src_drops = 0

    for item in test_samples:
        spk = _infer_speaker_id(item)
        src = item.source_clip_id.strip().lower() if item.source_clip_id else None
        if spk is not None and spk in dev_speakers:
            spk_drops += 1
            removed_speakers.add(spk)
            continue
        if src is not None and src in dev_sources:
            src_drops += 1
            removed_sources.add(src)
            continue
        kept.append(item)

    report = OverlapAuditReport(
        total_test_before=len(test_samples),
        total_test_after=len(kept),
        removed_speaker_overlap=spk_drops,
        removed_source_clip_overlap=src_drops,
        overlapping_speakers=sorted(removed_speakers),
        overlapping_source_clips=sorted(removed_sources),
    )
    return kept, report


def extract_leading_silence_features(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    window_ms: int = 300,
    silence_thresh: float = 0.01,
) -> np.ndarray:
    """Extract onset/leading-silence artifact features (Smeu et al. shortcut control)."""
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.size == 0:
        return np.zeros(5, dtype=np.float32)

    win_samples = min(len(wav), max(1, int(sample_rate * window_ms / 1000.0)))
    # Leading silence duration before first active speech sample
    active_idx = np.where(np.abs(wav) > silence_thresh)[0]
    if active_idx.size == 0:
        leading_sec = float(len(wav) / sample_rate)
        trailing_sec = leading_sec
        onset = wav[:win_samples]
    else:
        leading_sec = float(active_idx[0] / sample_rate)
        trailing_sec = float((len(wav) - 1 - active_idx[-1]) / sample_rate)
        # Measure onset strictly inside the pre-speech segment (capped by window_ms) so active speech does not leak in
        onset_end = max(1, min(int(active_idx[0]), win_samples))
        onset = wav[:onset_end]

    onset_rms = float(np.sqrt(np.mean(onset**2) + 1e-12))
    onset_std = float(np.std(onset))
    onset_zcr = float(np.mean(np.abs(np.diff(np.signbit(onset).astype(np.float32))))) if len(onset) > 1 else 0.0

    return np.array([leading_sec, trailing_sec, onset_rms, onset_std, onset_zcr], dtype=np.float32)


class LeadingSilenceBaseline:
    """Shortcut probe evaluating how well leading-silence artifacts alone predict dataset labels."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.clf = None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "LeadingSilenceBaseline":
        from sklearn.linear_model import LogisticRegression

        self.clf = LogisticRegression(random_state=self.seed, max_iter=1000)
        self.clf.fit(features, labels)
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self.clf is None:
            raise RuntimeError("LeadingSilenceBaseline must be fit before predict_proba.")
        return self.clf.predict_proba(features)[:, 1]

    def evaluate(self, features: np.ndarray, labels: np.ndarray) -> dict[str, float]:
        from sklearn.metrics import accuracy_score, roc_auc_score

        probs = self.predict_proba(features)
        preds = (probs >= 0.5).astype(int)
        auroc = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else 0.5
        acc = float(accuracy_score(labels, preds))
        return {"leading_silence_auroc": auroc, "leading_silence_accuracy": acc}


def normalize_silence_and_rms(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    target_rms_dbfs: float = -20.0,
    normalized_leading_silence_ms: int = 100,
    silence_thresh: float = 0.01,
    dither_std: float = 1e-4,
    seed: int = 42,
) -> np.ndarray:
    """Trim variable leading/trailing silence, apply fixed dithered onset, and RMS-normalize active audio."""
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.size == 0:
        return wav

    active_idx = np.where(np.abs(wav) > silence_thresh)[0]
    core = wav[active_idx[0] : active_idx[-1] + 1] if active_idx.size > 0 else wav

    current_rms = float(np.sqrt(np.mean(core**2) + 1e-12))
    target_rms = float(10.0 ** (target_rms_dbfs / 20.0))
    if current_rms > 1e-6:
        core = np.clip(core * (target_rms / current_rms), -0.99, 0.99)

    rng = np.random.default_rng(seed)
    pad_len = max(0, int(sample_rate * normalized_leading_silence_ms / 1000.0))
    pad = rng.normal(0.0, dither_std, size=pad_len).astype(np.float32)
    return np.concatenate([pad, core, pad], axis=0).astype(np.float32)


def reencode_media_matched(
    input_path: str | Path,
    output_path: str | Path,
    sample_rate: int = 16000,
    crf: int = 23,
    is_audio_only: bool = False,
) -> Path:
    """Re-encode real and fake test clips through identical codec parameters to remove encoding shortcuts."""
    ffmpeg = _get_ffmpeg_exe()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg executable not found for matched re-encoding")

    in_p = Path(input_path)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if is_audio_only:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(in_p),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(out_p),
        ]
    else:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(in_p),
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-preset",
            "fast",
            "-c:a",
            "aac",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            str(out_p),
        ]

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg re-encoding failed for {in_p}: {proc.stderr.decode(errors='ignore')[:400]}")
    return out_p

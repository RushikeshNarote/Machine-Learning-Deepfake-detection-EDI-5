"""Typed configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ImageConfig:
    """Configuration for standalone image detectors."""

    input_size: int = 224
    backbone: str = "resnet50"
    clip_model_name: str = "openai/clip-vit-base-patch32"
    num_classes: int = 1


@dataclass
class SpeechConfig:
    """Configuration for standalone speech detectors."""

    sample_rate: int = 16000
    duration_sec: float = 4.0
    n_mels: int = 80
    n_fft: int = 512
    hop_length: int = 160
    win_length: int = 400


@dataclass
class VideoConfig:
    """Configuration for face-track video detectors."""

    num_frames: int = 16
    face_size: int = 224
    backbone: str = "efficientnet_b0"
    gru_hidden_dim: int = 128


@dataclass
class QualityConfig:
    """Thresholds governing stream usability and automatic clearance."""

    min_vad_ratio: float = 0.10
    min_audio_sec: float = 0.60
    min_face_ratio: float = 0.25
    min_quality_for_auto_clear: float = 0.35
    min_audio_quality_for_clear: float | None = None
    min_video_quality_for_clear: float | None = None


@dataclass
class FusionConfig:
    """Calibration, fixed-FPR, and deferral configuration."""

    target_fpr: float = 0.05
    missing_stream_strong_fpr: float = 0.01
    default_coverage_targets: list[float] = field(default_factory=lambda: [1.0, 0.9, 0.8, 0.7])
    calibration_method: str = "temperature"
    default_comparator: str = "max_fusion"


@dataclass
class PrototypeConfig:
    """Paths for trained checkpoints and frozen calibration states."""

    use_trained_checkpoints: bool = True
    checkpoint_dir: str = "artifacts/real_eval/lavdf_within_dataset/checkpoints"
    fusion_state_path: str = "artifacts/real_eval/lavdf_within_dataset/checkpoints/fusion_suite_frozen.json"
    standalone_speech_checkpoint_dir: str = "artifacts/real_eval/standalone_speech/checkpoints"
    standalone_speech_state_path: str = "artifacts/real_eval/standalone_speech/checkpoints/standalone_speech_state.json"
    standalone_image_checkpoint_dir: str = "artifacts/real_eval/standalone_image/checkpoints"
    standalone_image_state_path: str = "artifacts/real_eval/standalone_image/checkpoints/standalone_image_state.json"


@dataclass
class ShortcutControlConfig:
    """Parameters for leading-silence and re-encoding shortcut controls."""

    leading_silence_window_ms: int = 300
    target_rms_dbfs: float = -20.0
    normalized_leading_silence_ms: int = 100
    reencode_sample_rate: int = 16000
    reencode_crf: int = 23


@dataclass
class ProjectConfig:
    """Top-level configuration container."""

    seed: int = 42
    image: ImageConfig = field(default_factory=ImageConfig)
    speech: SpeechConfig = field(default_factory=SpeechConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    shortcut_controls: ShortcutControlConfig = field(default_factory=ShortcutControlConfig)
    prototype: PrototypeConfig = field(default_factory=PrototypeConfig)


def _merge_dataclass(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    valid = {f for f in cls.__dataclass_fields__}
    return cls(**{k: v for k, v in raw.items() if k in valid})


def load_config(path: str | Path | None = None) -> ProjectConfig:
    """Load YAML configuration from disk, falling back to defaults when omitted."""
    if path is None:
        return ProjectConfig()
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return ProjectConfig(
        seed=int(data.get("seed", 42)),
        image=_merge_dataclass(ImageConfig, data.get("image")),
        speech=_merge_dataclass(SpeechConfig, data.get("speech")),
        video=_merge_dataclass(VideoConfig, data.get("video")),
        quality=_merge_dataclass(QualityConfig, data.get("quality")),
        fusion=_merge_dataclass(FusionConfig, data.get("fusion")),
        shortcut_controls=_merge_dataclass(ShortcutControlConfig, data.get("shortcut_controls")),
        prototype=_merge_dataclass(PrototypeConfig, data.get("prototype")),
    )

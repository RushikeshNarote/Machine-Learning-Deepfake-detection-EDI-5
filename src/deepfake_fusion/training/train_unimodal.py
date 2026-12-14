"""Config-driven training, checkpoint provenance auditing, and per-sample score export."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from deepfake_fusion.config import ProjectConfig
from deepfake_fusion.data.manifests import ManifestSample, resolve_sample_path
from deepfake_fusion.data.preprocessing import (
    compute_log_mel_spectrogram,
    extract_face_track,
    load_audio_waveform,
    load_image_tensor,
    pad_or_crop_waveform,
)
from deepfake_fusion.evaluation.metrics import compute_auroc, compute_eer, compute_pr_auc
from deepfake_fusion.models.image import FrozenCLIPProbeDetector, ResNet50ImageDetector
from deepfake_fusion.models.speech import AASISTSpeechDetector, LogMelCNNDetector
from deepfake_fusion.models.video import EfficientNetFrameAvgDetector, EfficientNetGRUDetector


@dataclass(frozen=True)
class CheckpointProvenance:
    """Audit record documenting checkpoint source, exposure risks, and training config."""

    model_name: str
    modality: str
    seed: int
    train_dataset: str
    train_split: str
    num_train_samples: int
    pretrained_backbone: bool
    backbone_source: str
    eval_exposure_audit: str
    preprocessing: dict[str, Any]
    created_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_provenance(
    model_name: str,
    modality: str,
    samples: list[ManifestSample],
    config: ProjectConfig,
    pretrained_backbone: bool,
) -> CheckpointProvenance:
    """Create a transparent provenance & pretraining-exposure audit record."""
    datasets = sorted({s.dataset for s in samples})
    splits = sorted({s.split for s in samples})
    if not pretrained_backbone:
        source = "randomly_initialized_scratch"
        exposure = "none (no external pretrained weights loaded)"
    elif model_name == "clip_probe":
        source = config.image.clip_model_name
        exposure = (
            "UNRESOLVED_WEB_EXPOSURE: CLIP ViT trained on broad web image-text pairs; "
            "report as zero-shot/frozen-representation benchmark rather than leak-free ImageNet baseline."
        )
    else:
        source = "torchvision_ImageNet1k"
        exposure = (
            "IMAGENET_OVERLAP_RISK: GenImage real images derive from ImageNet; "
            "monitor real-image false-positive calibration on held-out generators."
        )

    return CheckpointProvenance(
        model_name=model_name,
        modality=modality,
        seed=config.seed,
        train_dataset=",".join(datasets),
        train_split=",".join(splits),
        num_train_samples=len(samples),
        pretrained_backbone=pretrained_backbone,
        backbone_source=source,
        eval_exposure_audit=exposure,
        preprocessing={
            "image_size": config.image.input_size,
            "speech_sr": config.speech.sample_rate,
            "speech_duration_sec": config.speech.duration_sec,
            "video_frames": config.video.num_frames,
            "face_size": config.video.face_size,
        },
        created_utc=datetime.now(timezone.utc).isoformat(),
    )


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _prepare_image_tensors(
    samples: list[ManifestSample],
    config: ProjectConfig,
    root_dir: Path | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for s in samples:
        t, _ = load_image_tensor(resolve_sample_path(s, root_dir), size=config.image.input_size)
        xs.append(t.squeeze(0))
        ys.append(float(s.label))
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.float32)


def _prepare_speech_tensors(
    samples: list[ManifestSample],
    config: ProjectConfig,
    root_dir: Path | None,
    use_mel: bool,
    target_stream_label: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[bool]]:
    xs, ys, valid = [], [], []
    target_len = int(config.speech.sample_rate * config.speech.duration_sec)
    for s in samples:
        p = resolve_sample_path(s, root_dir)
        # Support sidecar .wav when paired video fixtures store audio separately
        if p.suffix.lower() in {".avi", ".mp4", ".mkv"} and p.with_suffix(".wav").exists():
            p = p.with_suffix(".wav")
        wav, _, has_audio = load_audio_waveform(
            p,
            target_sr=config.speech.sample_rate,
            max_duration_sec=config.speech.duration_sec,
        )
        valid.append(bool(has_audio and len(wav) > 0))
        fixed = pad_or_crop_waveform(wav, target_len)
        if use_mel:
            mel = compute_log_mel_spectrogram(
                fixed,
                sample_rate=config.speech.sample_rate,
                n_mels=config.speech.n_mels,
                n_fft=config.speech.n_fft,
                hop_length=config.speech.hop_length,
                win_length=config.speech.win_length,
            )
            xs.append(torch.from_numpy(mel).unsqueeze(0))
        else:
            xs.append(torch.from_numpy(fixed))
        lbl = s.audio_label if (target_stream_label and s.audio_label is not None) else s.label
        ys.append(float(lbl))
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.float32), valid


def _prepare_video_tensors(
    samples: list[ManifestSample],
    config: ProjectConfig,
    root_dir: Path | None,
    target_stream_label: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[bool]]:
    xs, masks, ys, usable = [], [], [], []
    for s in samples:
        ft = extract_face_track(
            resolve_sample_path(s, root_dir),
            num_frames=config.video.num_frames,
            face_size=config.video.face_size,
        )
        xs.append(ft.crops)
        masks.append(torch.from_numpy(ft.valid_mask))
        usable.append(bool(np.mean(ft.valid_mask) >= config.quality.min_face_ratio))
        lbl = s.visual_label if (target_stream_label and s.visual_label is not None) else s.label
        ys.append(float(lbl))
    return (
        torch.stack(xs, dim=0),
        torch.stack(masks, dim=0),
        torch.tensor(ys, dtype=torch.float32),
        usable,
    )


def build_detector(
    model_name: Literal["resnet50", "clip_probe", "logmel_cnn", "aasist", "frame_avg", "efficientnet_gru"],
    config: ProjectConfig,
    pretrained_backbone: bool = False,
) -> nn.Module:
    """Instantiate a detector branch by config name."""
    if model_name == "resnet50":
        return ResNet50ImageDetector(pretrained=pretrained_backbone)
    if model_name == "clip_probe":
        return FrozenCLIPProbeDetector(
            model_name=config.image.clip_model_name,
            use_pretrained_clip=pretrained_backbone,
        )
    if model_name == "logmel_cnn":
        return LogMelCNNDetector()
    if model_name == "aasist":
        return AASISTSpeechDetector(sample_rate=config.speech.sample_rate)
    if model_name == "frame_avg":
        return EfficientNetFrameAvgDetector(pretrained=pretrained_backbone)
    if model_name == "efficientnet_gru":
        return EfficientNetGRUDetector(
            pretrained=pretrained_backbone,
            gru_hidden_dim=config.video.gru_hidden_dim,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def train_and_evaluate_branch(
    model_name: Literal["resnet50", "clip_probe", "logmel_cnn", "aasist", "frame_avg", "efficientnet_gru"],
    train_samples: list[ManifestSample],
    eval_samples: list[ManifestSample],
    config: ProjectConfig,
    root_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    epochs: int = 3,
    batch_size: int = 4,
    lr: float = 1e-3,
    pretrained_backbone: bool = False,
    target_stream_label: bool = False,
) -> dict[str, Any]:
    """Train a detector on train_samples, export eval predictions CSV, and save provenance."""
    _set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdir = Path(root_dir) if root_dir is not None else None
    model = build_detector(model_name, config, pretrained_backbone=pretrained_backbone).to(device)

    modality = (
        "image"
        if model_name in {"resnet50", "clip_probe"}
        else ("speech" if model_name in {"logmel_cnn", "aasist"} else "video")
    )

    if modality == "image":
        x_tr, y_tr = _prepare_image_tensors(train_samples, config, rdir)
        x_ev, y_ev = _prepare_image_tensors(eval_samples, config, rdir)
        tr_ds = TensorDataset(x_tr, y_tr)
        ev_valid = [True] * len(eval_samples)
        m_tr = m_ev = None
    elif modality == "speech":
        use_mel = model_name == "logmel_cnn"
        x_tr, y_tr, _ = _prepare_speech_tensors(train_samples, config, rdir, use_mel=use_mel, target_stream_label=target_stream_label)
        x_ev, y_ev, ev_valid = _prepare_speech_tensors(eval_samples, config, rdir, use_mel=use_mel, target_stream_label=target_stream_label)
        tr_ds = TensorDataset(x_tr, y_tr)
        m_tr = m_ev = None
    else:
        x_tr, m_tr, y_tr, _ = _prepare_video_tensors(train_samples, config, rdir, target_stream_label=target_stream_label)
        x_ev, m_ev, y_ev, ev_valid = _prepare_video_tensors(eval_samples, config, rdir, target_stream_label=target_stream_label)
        tr_ds = TensorDataset(x_tr, m_tr, y_tr)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if pretrained_backbone and hasattr(model, "frame_encoder"):
        backbone_params = [p for p in model.frame_encoder.parameters() if p.requires_grad]
        backbone_ids = {id(p) for p in backbone_params}
        head_params = [p for p in trainable if id(p) not in backbone_ids]
        optimizer = torch.optim.AdamW(
            [{"params": backbone_params, "lr": lr * 0.1}, {"params": head_params, "lr": lr}],
            weight_decay=1e-4,
        )
    elif pretrained_backbone and hasattr(model, "backbone"):
        backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
        backbone_ids = {id(p) for p in backbone_params}
        head_params = [p for p in trainable if id(p) not in backbone_ids]
        optimizer = torch.optim.AdamW(
            [{"params": backbone_params, "lr": lr * 0.1}, {"params": head_params, "lr": lr}],
            weight_decay=1e-4,
        )
    else:
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    model.train()
    final_loss = 0.0
    for _ in range(max(1, epochs)):
        epoch_losses = []
        for batch in loader:
            optimizer.zero_grad()
            if modality == "video":
                xb, mb, yb = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                logits = model(xb, valid_mask=mb)
            else:
                xb, yb = batch[0].to(device), batch[1].to(device)
                logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=5.0)
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        final_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0

    model.eval()
    with torch.no_grad():
        if modality == "video":
            logits_ev = model(x_ev.to(device), valid_mask=m_ev.to(device)).cpu().numpy()
        else:
            logits_ev = model(x_ev.to(device)).cpu().numpy()
    probs_ev = 1.0 / (1.0 + np.exp(-np.clip(logits_ev, -30.0, 30.0)))
    y_np = y_ev.numpy().astype(int)

    auroc = compute_auroc(probs_ev, y_np)
    pr_auc, n_pos, n_neg = compute_pr_auc(probs_ev, y_np)
    eer = compute_eer(probs_ev, y_np)

    provenance = build_provenance(model_name, modality, train_samples, config, pretrained_backbone)

    pred_rows = []
    for s, prob, logit, lbl, is_ok in zip(eval_samples, probs_ev, logits_ev, y_np, ev_valid):
        pred_rows.append(
            {
                "sample_id": s.sample_id,
                "dataset": s.dataset,
                "split": s.split,
                "modality": s.modality,
                "manipulation_type": s.manipulation_type,
                "target_label": int(lbl),
                "raw_logit": float(logit),
                "pred_score": float(prob),
                "stream_usable": bool(is_ok),
                "model_name": model_name,
            }
        )

    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out_p / f"{model_name}.pt")
        (out_p / f"{model_name}_provenance.json").write_text(
            json.dumps(provenance.to_dict(), indent=2),
            encoding="utf-8",
        )
        pd.DataFrame(pred_rows).to_csv(out_p / f"{model_name}_predictions.csv", index=False)

    return {
        "model_name": model_name,
        "modality": modality,
        "train_samples": len(train_samples),
        "eval_samples": len(eval_samples),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "final_train_loss": final_loss,
        "auroc": auroc,
        "pr_auc": pr_auc,
        "eer": eer,
        "provenance": provenance.to_dict(),
        "predictions": pred_rows,
    }

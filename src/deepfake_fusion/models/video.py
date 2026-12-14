"""Video visual branch: frame-averaging baseline and EfficientNet-B0 + GRU temporal model."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class EfficientNetFrameAvgDetector(nn.Module):
    """Frame-averaging visual baseline using EfficientNet-B0 face-crop scoring."""

    def __init__(self, pretrained: bool = False, dropout: float = 0.2) -> None:
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        feat_dim = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
        self.frame_encoder = backbone
        self.frame_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 1),
        )

    def forward_with_frames(
        self,
        face_track: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (clip_logits (B,), frame_logits (B, T)) via masked temporal averaging."""
        bsz, num_frames, c, h, w = face_track.shape
        flat = face_track.view(bsz * num_frames, c, h, w)
        feats = self.frame_encoder(flat)
        frame_logits = self.frame_head(feats).view(bsz, num_frames)
        if valid_mask is not None and valid_mask.any():
            weights = valid_mask.float()
            clip_logits = (frame_logits * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        else:
            clip_logits = frame_logits.mean(dim=1)
        return clip_logits, frame_logits

    def forward(self, face_track: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        clip_logits, _ = self.forward_with_frames(face_track, valid_mask=valid_mask)
        return clip_logits


class EfficientNetGRUDetector(nn.Module):
    """Face-track video detector combining EfficientNet-B0 per-frame encoding and a GRU."""

    def __init__(
        self,
        pretrained: bool = False,
        gru_hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        feat_dim = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
        self.frame_encoder = backbone
        self.gru = nn.GRU(
            input_size=feat_dim,
            hidden_size=gru_hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.frame_head = nn.Linear(gru_hidden_dim * 2, 1)
        self.clip_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(gru_hidden_dim * 2, 1),
        )

    def forward_with_frames(
        self,
        face_track: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (clip_logits (B,), frame_logits (B, T)) for face_track of shape (B, T, 3, H, W)."""
        bsz, num_frames, c, h, w = face_track.shape
        flat = face_track.view(bsz * num_frames, c, h, w)
        frame_feats = self.frame_encoder(flat).view(bsz, num_frames, -1)
        seq_out, _ = self.gru(frame_feats)
        frame_logits = self.frame_head(seq_out).squeeze(-1)

        if valid_mask is not None and valid_mask.any():
            weights = valid_mask.float().unsqueeze(-1)
            denom = weights.sum(dim=1).clamp(min=1.0)
            pooled = (seq_out * weights).sum(dim=1) / denom
        else:
            pooled = seq_out.mean(dim=1)

        clip_logits = self.clip_head(pooled).squeeze(-1)
        return clip_logits, frame_logits

    def forward(self, face_track: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return clip-level manipulation logits of shape (B,)."""
        clip_logits, _ = self.forward_with_frames(face_track, valid_mask=valid_mask)
        return clip_logits

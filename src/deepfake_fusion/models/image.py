"""Standalone image deepfake detectors: ResNet-50 baseline and frozen CLIP ViT probe."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class ResNet50ImageDetector(nn.Module):
    """ResNet-50 binary forgery detector supporting feature extraction and Grad-CAM hooks."""

    def __init__(self, pretrained: bool = False, dropout: float = 0.2) -> None:
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 1),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract global pooled ResNet-50 embedding."""
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw manipulation logits of shape (B,)."""
        feats = self.forward_features(x)
        return self.head(feats).squeeze(-1)


class _PatchViTStub(nn.Module):
    """Lightweight offline ViT-like patch encoder matching frozen-embedding probe interface."""

    def __init__(self, embed_dim: int = 512) -> None:
        super().__init__()
        self.patch_proj = nn.Conv2d(3, embed_dim, kernel_size=16, stride=16)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=embed_dim * 2,
            dropout=0.0,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        patches = self.patch_proj(pixel_values)  # (B, D, H/16, W/16)
        tokens = patches.flatten(2).transpose(1, 2)  # (B, N, D)
        encoded = self.encoder(tokens)
        return self.norm(encoded.mean(dim=1))


class FrozenCLIPProbeDetector(nn.Module):
    """Lightweight MLP/linear probe trained on frozen CLIP ViT visual embeddings."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        use_pretrained_clip: bool = False,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.use_pretrained_clip = use_pretrained_clip
        if use_pretrained_clip:
            from transformers import CLIPVisionModel

            self.vision_encoder = CLIPVisionModel.from_pretrained(model_name)
            embed_dim = int(self.vision_encoder.config.hidden_size)
        else:
            embed_dim = 512
            self.vision_encoder = _PatchViTStub(embed_dim=embed_dim)

        for param in self.vision_encoder.parameters():
            param.requires_grad = False

        self.probe = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    @torch.no_grad()
    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        """Compute frozen visual embeddings without tracking gradients through the ViT."""
        self.vision_encoder.eval()
        if self.use_pretrained_clip:
            out = self.vision_encoder(pixel_values=x)
            emb = out.pooler_output
        else:
            emb = self.vision_encoder(x)
        return emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return manipulation logits of shape (B,) from frozen CLIP embeddings."""
        emb = self.encode_image(x)
        return self.probe(emb).squeeze(-1)

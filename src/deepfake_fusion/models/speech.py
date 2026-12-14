"""Standalone speech deepfake detectors: Log-mel CNN baseline and AASIST-style comparator."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LogMelCNNDetector(nn.Module):
    """Compact 2D CNN operating on log-mel spectrograms of shape (B, 1, n_mels, T)."""

    def __init__(self, in_channels: int = 1, base_channels: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(base_channels * 4, 1),
        )

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        """Accept (B, n_mels, T) or (B, 1, n_mels, T) and return logits of shape (B,)."""
        if log_mel.ndim == 3:
            log_mel = log_mel.unsqueeze(1)
        feat = self.features(log_mel)
        return self.head(feat).squeeze(-1)


class SincFrontEnd(nn.Module):
    """Learnable parameterized sinc-bandpass front-end inspired by RawNet2/AASIST."""

    def __init__(self, out_channels: int = 32, kernel_size: int = 129, sample_rate: int = 16000) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.sample_rate = sample_rate

        low_hz = 30.0
        high_hz = sample_rate / 2.0 - 200.0
        mel = torch.linspace(
            2595.0 * math.log10(1.0 + low_hz / 700.0),
            2595.0 * math.log10(1.0 + high_hz / 700.0),
            out_channels + 1,
        )
        hz = 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
        self.low_hz = nn.Parameter(hz[:-1].view(-1, 1))
        self.band_hz = nn.Parameter(torch.clamp(hz[1:] - hz[:-1], min=50.0).view(-1, 1))

        n = (kernel_size - 1) // 2
        t = torch.arange(1, n + 1, dtype=torch.float32) / sample_rate
        self.register_buffer("t_right", t.view(1, -1))
        window = 0.54 - 0.46 * torch.cos(2.0 * math.pi * torch.arange(kernel_size, dtype=torch.float32) / (kernel_size - 1))
        self.register_buffer("window", window.view(1, -1))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Accept (B, L) or (B, 1, L) raw audio and return (B, C, T') time-frequency map."""
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(1)
        low = 50.0 + torch.abs(self.low_hz)
        high = torch.clamp(low + 50.0 + torch.abs(self.band_hz), max=self.sample_rate / 2.0 - 50.0)
        f1 = low * self.t_right
        f2 = high * self.t_right
        right = (torch.sin(2.0 * math.pi * f2) - torch.sin(2.0 * math.pi * f1)) / (math.pi * self.t_right)
        center = 2.0 * (high - low)
        left = torch.flip(right, dims=[1])
        filters = torch.cat([left, center, right], dim=1) * self.window
        filters = filters / (filters.abs().max(dim=1, keepdim=True)[0] + 1e-6)
        return F.conv1d(waveform, filters.unsqueeze(1), stride=4, padding=self.kernel_size // 2)


class GraphAttentionLayer(nn.Module):
    """Single-head graph attention block over spectral or temporal nodes."""

    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(nodes)
        k = self.k_proj(nodes)
        v = self.v_proj(nodes)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(nodes.size(-1))
        attn = self.dropout(torch.softmax(attn, dim=-1))
        out = torch.matmul(attn, v)
        return self.norm(nodes + out)


class AASISTSpeechDetector(nn.Module):
    """AASIST-inspired raw-waveform spectro-temporal graph attention anti-spoofing model."""

    def __init__(self, sample_rate: int = 16000, node_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.sinc = SincFrontEnd(out_channels=32, kernel_size=129, sample_rate=sample_rate)
        self.encoder = nn.Sequential(
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(32, node_dim, kernel_size=5, stride=4, padding=2),
            nn.BatchNorm1d(node_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool1d(4),
            nn.Conv1d(node_dim, node_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(node_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.spec_proj = nn.Linear(node_dim, node_dim)
        self.temp_gat = GraphAttentionLayer(node_dim, dropout=dropout)
        self.spec_gat = GraphAttentionLayer(node_dim, dropout=dropout)
        self.hetero_gat = GraphAttentionLayer(node_dim, dropout=dropout)
        self.readout = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(node_dim * 2, node_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(node_dim, 1),
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Accept raw waveform (B, L) and return spoofing logits of shape (B,)."""
        x = torch.abs(self.sinc(waveform))
        h = self.encoder(x)  # (B, D, T_nodes)
        # Temporal nodes: (B, T_nodes, D)
        temp_nodes = self.temp_gat(h.transpose(1, 2))
        # Spectral summary nodes via pooling across temporal chunks: (B, 8, D)
        spec_chunks = F.adaptive_avg_pool1d(h, 8).transpose(1, 2)
        spec_nodes = self.spec_gat(self.spec_proj(spec_chunks))
        # Heterogeneous graph fusion
        joint = self.hetero_gat(torch.cat([temp_nodes, spec_nodes], dim=1))
        pooled = torch.cat([joint.mean(dim=1), joint.max(dim=1)[0]], dim=-1)
        return self.readout(pooled).squeeze(-1)

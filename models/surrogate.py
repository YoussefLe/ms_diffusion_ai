"""Surrogate architectures: MLP and topology-aware CNN (1D / 2D).

Both models take a batch of binary patterns encoded as +/-1 floats of shape
(B, num_cells) and predict, simultaneously:

* ``rcsr``      : normalized max RCS reduction (scalar),
* ``uniformity``: normalized angular uniformity index (scalar),
* ``pattern``   : normalized downsampled radiation-power profile (vector).

Input encoding: cell with bit 0 (phase 0) -> +1, bit 1 (phase pi) -> -1,
i.e. ``x = 1 - 2*b``, matching the physical reflection coefficients.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from config import Config


# ---------------------------------------------------------------------------
# Shared prediction head
# ---------------------------------------------------------------------------
class MultiTaskHead(nn.Module):
    """Three regression heads (rcsr, uniformity, pattern) on a shared trunk."""

    def __init__(self, in_dim: int, pattern_dim: int, hidden: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.rcsr = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.uniformity = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.pattern = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, pattern_dim),
        )

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.rcsr(features).squeeze(-1),
            self.uniformity(features).squeeze(-1),
            self.pattern(features),
        )


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------
class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(torch.nn.functional.gelu(self.bn1(self.fc1(x))))
        h = self.bn2(self.fc2(h))
        return x + self.drop(torch.nn.functional.gelu(h))


class SurrogateMLP(nn.Module):
    """Dense surrogate with BatchNorm + GELU + Dropout and residual blocks."""

    def __init__(self, in_dim: int, pattern_dim: int, hidden: int = 256,
                 n_blocks: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([ResidualMLPBlock(hidden, dropout) for _ in range(n_blocks)])
        self.head = MultiTaskHead(hidden, pattern_dim, hidden, dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        for block in self.blocks:
            h = block(h)
        return self.head(h)


# ---------------------------------------------------------------------------
# CNN
# ---------------------------------------------------------------------------
class ResidualConv1d(nn.Module):
    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(torch.nn.functional.gelu(self.bn1(self.conv1(x))))
        h = self.bn2(self.conv2(h))
        return x + self.drop(torch.nn.functional.gelu(h))


class ResidualConv2d(nn.Module):
    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(torch.nn.functional.gelu(self.bn1(self.conv1(x))))
        h = self.bn2(self.conv2(h))
        return x + self.drop(torch.nn.functional.gelu(h))


class SurrogateCNN(nn.Module):
    """Convolutional surrogate exploiting the spatial topology of the surface.

    1D mode uses Conv1d blocks on (B, 1, N); 2D mode uses Conv2d blocks on
    (B, 1, M, N). An adaptive pooling layer collapses the spatial map so the
    model works for any surface size, followed by the multi-task head.
    """

    def __init__(self, mode: str, pattern_dim: int, channels: int = 64,
                 hidden: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        if mode not in ("1D", "2D"):
            raise ValueError(f"mode must be '1D' or '2D', got {mode!r}")
        self.mode = mode
        if mode == "1D":
            self.stem = nn.Sequential(
                nn.Conv1d(1, channels, 5, padding=2),
                nn.BatchNorm1d(channels),
                nn.GELU(),
            )
            self.block1 = ResidualConv1d(channels, dropout)
            self.down1 = nn.Conv1d(channels, channels * 2, 3, stride=2, padding=1)
            self.block2 = ResidualConv1d(channels * 2, dropout)
            self.pool = nn.AdaptiveAvgPool1d(8)
            feat_dim = channels * 2 * 8
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(1, channels, 5, padding=2),
                nn.BatchNorm2d(channels),
                nn.GELU(),
            )
            self.block1 = ResidualConv2d(channels, dropout)
            self.down1 = nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1)
            self.block2 = ResidualConv2d(channels * 2, dropout)
            self.pool = nn.AdaptiveAvgPool2d((4, 4))
            feat_dim = channels * 2 * 16
        self.trunk = nn.Sequential(nn.Linear(feat_dim, hidden), nn.BatchNorm1d(hidden), nn.GELU())
        self.head = MultiTaskHead(hidden, pattern_dim, hidden, dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B, num_cells) with +/-1 values.
        if self.mode == "1D":
            h = self.stem(x[:, None, :])
            h = self.block1(h)
            h = torch.nn.functional.gelu(self.down1(h))
            h = self.block2(h)
            h = self.pool(h)
        else:
            b = x.shape[0]
            side = int(round(x.shape[1] ** 0.5))
            h = self.stem(x[:, None].reshape(b, 1, side, side))
            h = self.block1(h)
            h = torch.nn.functional.gelu(self.down1(h))
            h = self.block2(h)
            h = self.pool(h)
        h = h.flatten(1)
        return self.head(self.trunk(h))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_model(cfg: Config, model_name: str | None = None) -> nn.Module:
    """Instantiate the surrogate model selected by name ('mlp' or 'cnn')."""
    name = model_name or cfg.train.model_name
    if name == "mlp":
        return SurrogateMLP(
            in_dim=cfg.num_cells,
            pattern_dim=cfg.pattern_dim,
            hidden=cfg.train.hidden_dim,
            n_blocks=3,
            dropout=cfg.train.dropout,
        )
    if name == "cnn":
        return SurrogateCNN(
            mode=cfg.mode,
            pattern_dim=cfg.pattern_dim,
            hidden=cfg.train.hidden_dim,
            dropout=cfg.train.dropout,
        )
    raise ValueError(f"unknown model name {name!r}")

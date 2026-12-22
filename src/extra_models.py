"""Two additional interpretable CNN models for the MoA project.

They are intentionally self-contained: existing models in ``src/models.py`` are
not modified.  Both models consume a single flat tensor built by the training
driver:

    [standardized g- (772), standardized c- (100), encoded condition (4)]

The fold-specific ordering (model A) or pixel aggregation matrix (model B) is
stored as a model buffer, so the exact preprocessing fitted on ``fit`` rows is
saved together with the best weights.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class ClusteredBranch1DCNN(nn.Module):
    """Correlation-cluster-ordered, two-branch 1D-CNN for g- and c- features."""

    def __init__(
        self,
        n_g: int = 772,
        n_c: int = 100,
        n_cond: int = 4,
        n_out: int = 206,
        g_channels: tuple[int, ...] = (32, 64, 128),
        c_channels: tuple[int, ...] = (16, 32),
        kernel_size: int = 5,
        dropout: float = 0.2,
        head_hidden: int = 256,
        g_order: np.ndarray | None = None,
        c_order: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.n_g = int(n_g)
        self.n_c = int(n_c)
        self.n_cond = int(n_cond)
        if g_order is None:
            g_order = np.arange(self.n_g)
        if c_order is None:
            c_order = np.arange(self.n_c)
        self.register_buffer("g_order", torch.as_tensor(np.asarray(g_order), dtype=torch.long))
        self.register_buffer("c_order", torch.as_tensor(np.asarray(c_order), dtype=torch.long))

        self.g_branch = self._make_branch(tuple(g_channels), kernel_size, dropout)
        self.c_branch = self._make_branch(tuple(c_channels), kernel_size, dropout)
        g_feat = int(g_channels[-1])
        c_feat = int(c_channels[-1])
        self.head = nn.Sequential(
            nn.Linear(g_feat + c_feat + self.n_cond, head_hidden),
            nn.BatchNorm1d(head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, n_out),
        )

    @staticmethod
    def _make_branch(channels: tuple[int, ...], kernel_size: int, dropout: float) -> nn.Sequential:
        layers: list[nn.Module] = []
        in_ch = 1
        n = len(channels)
        for i, out_ch in enumerate(channels):
            layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2, bias=False),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            if i < n - 1:
                layers.append(nn.MaxPool1d(2))
            in_ch = out_ch
        layers.append(nn.AdaptiveAvgPool1d(1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = x[:, : self.n_g][:, self.g_order].unsqueeze(1)  # (B, 1, 772)
        c = x[:, self.n_g : self.n_g + self.n_c][:, self.c_order].unsqueeze(1)  # (B, 1, 100)
        cond = x[:, self.n_g + self.n_c :]
        g_feat = self.g_branch(g).flatten(1)
        c_feat = self.c_branch(c).flatten(1)
        return self.head(torch.cat([g_feat, c_feat, cond], dim=1))


class DeepInsight2DCNN(nn.Module):
    """DeepInsight-style 2D image CNN for tabular MoA features."""

    def __init__(
        self,
        n_features: int = 872,
        n_cond: int = 4,
        n_out: int = 206,
        img_size: int = 32,
        channels: tuple[int, ...] = (32, 64, 128, 128),
        kernel_size: int = 3,
        dropout: float = 0.2,
        head_hidden: int = 256,
        pixel_agg: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.n_cond = int(n_cond)
        self.img_size = int(img_size)
        if pixel_agg is None:
            pixel_agg = np.zeros((self.img_size * self.img_size, self.n_features), dtype=np.float32)
        pixel_agg = np.asarray(pixel_agg, dtype=np.float32)
        if pixel_agg.shape != (self.img_size * self.img_size, self.n_features):
            raise ValueError(
                f"pixel_agg shape {pixel_agg.shape} does not match "
                f"({self.img_size * self.img_size}, {self.n_features})"
            )
        self.register_buffer("pixel_agg", torch.as_tensor(pixel_agg, dtype=torch.float32))

        blocks: list[nn.Module] = []
        in_ch = 1
        n = len(channels)
        for i, out_ch in enumerate(channels):
            blocks += [
                nn.Conv2d(in_ch, out_ch, kernel_size, padding=kernel_size // 2, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
            if i < n - 1:
                blocks += [nn.MaxPool2d(2), nn.Dropout2d(dropout)]
            in_ch = out_ch
        self.backbone = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(
            nn.Linear(int(channels[-1]) + self.n_cond, head_hidden),
            nn.BatchNorm1d(head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, n_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_feat = x[:, : self.n_features]
        cond = x[:, self.n_features :]
        # Batch-level tensor aggregation: average features that share a pixel.
        img = torch.matmul(x_feat, self.pixel_agg.t()).view(
            -1, 1, self.img_size, self.img_size
        )
        h = self.backbone(img).flatten(1)
        return self.head(torch.cat([h, cond], dim=1))


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))

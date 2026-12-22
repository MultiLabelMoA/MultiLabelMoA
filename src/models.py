"""PyTorch model zoo for the MoA experiments.

Five architectures share the same constructor contract so the training driver can
stay architecture-agnostic:

    build_model(name, n_in, n_out, cfg) -> nn.Module

``lr``            single linear map (logistic regression baseline)
``mlp``           plain 3-layer MLP: BatchNorm + SiLU + Dropout + WeightNorm
``res_mlp``       residual table network with skip connections
``proj_1dcnn``    dense projection into a multi-channel sequence, then Conv1d
``direct_1dcnn``  raw feature vector reshaped to a 1-D sequence, then Conv1d
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm

MODEL_NAMES = ("lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn")


def _weight_normed_linear(n_in: int, n_out: int) -> nn.Linear:
    """带 WeightNorm 的线性层 (torch>=2.x 使用 parametrizations 版本)。"""
    return weight_norm(nn.Linear(n_in, n_out))


class LinearModel(nn.Module):
    """逻辑回归: 单层线性映射, L2 由优化器的 weight_decay 提供。"""

    def __init__(self, n_in: int, n_out: int) -> None:
        super().__init__()
        self.fc = nn.Linear(n_in, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class MLP(nn.Module):
    """普通多层感知机。"""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        hidden: int = 1024,
        n_layers: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        prev = n_in
        for _ in range(max(1, n_layers)):
            blocks.append(_weight_normed_linear(prev, hidden))
            blocks.append(nn.BatchNorm1d(hidden))
            blocks.append(nn.SiLU())
            blocks.append(nn.Dropout(dropout))
            prev = hidden
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(prev, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


class ResidualBlock(nn.Module):
    """预激活残差块: x + BN(W2(act(BN(W1 x))))."""

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = _weight_normed_linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = _weight_normed_linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.fc1(x)))
        h = self.drop(h)
        h = self.bn2(self.fc2(h))
        return self.act(x + h)


class ResMLP(nn.Module):
    """表格残差网络: 输入投影 + 若干残差块。"""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        hidden: int = 1024,
        n_blocks: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            _weight_normed_linear(n_in, hidden),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        return self.head(h)


class Proj1DCNN(nn.Module):
    """全连接投影到多通道序列 + 一维卷积。"""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        channels: int = 64,
        length: int = 16,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.length = length
        self.proj = nn.Linear(n_in, channels * length)
        self.bn0 = nn.BatchNorm1d(channels * length)
        self.conv = nn.Sequential(
            nn.Conv1d(channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.SiLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(128, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn0(self.proj(x))
        h = h.view(-1, self.channels, self.length)
        h = self.conv(h)
        h = self.pool(h).squeeze(-1)
        return self.head(self.drop(h))


class Direct1DCNN(nn.Module):
    """把原始特征按列顺序当作一维序列直接卷积 (结构对照, 无生物学邻接假设)。"""

    def __init__(self, n_in: int, n_out: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.SiLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(128, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(1)  # (B, 1, L)
        h = self.conv(h)
        h = self.pool(h).squeeze(-1)
        return self.head(self.drop(h))


def build_model(name: str, n_in: int, n_out: int, cfg) -> nn.Module:
    """按名称构造模型; ``cfg`` 为 ``common.TrainConfig``。"""
    name = name.lower()
    if name == "lr":
        return LinearModel(n_in, n_out)
    if name == "mlp":
        return MLP(n_in, n_out, hidden=cfg.hidden, n_layers=cfg.n_layers, dropout=cfg.dropout)
    if name == "res_mlp":
        return ResMLP(n_in, n_out, hidden=cfg.hidden, n_blocks=2, dropout=cfg.dropout)
    if name == "proj_1dcnn":
        return Proj1DCNN(
            n_in,
            n_out,
            channels=cfg.proj_channels,
            length=cfg.proj_length,
            dropout=cfg.dropout,
        )
    if name == "direct_1dcnn":
        return Direct1DCNN(n_in, n_out, dropout=cfg.dropout)
    raise ValueError(f"未知模型 {name}, 可选: {MODEL_NAMES}")

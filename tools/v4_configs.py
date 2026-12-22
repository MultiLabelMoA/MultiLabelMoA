#!/usr/bin/env python3
"""Helpers to generate v4 experiment configs (used by ad-hoc sweep scripts)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ALL_MODELS = [
    "lr",
    "mlp",
    "res_mlp",
    "proj_1dcnn",
    "direct_1dcnn",
    "clustered_branch_1dcnn",
    "deepinsight_2dcnn",
]

GENERIC_FEATURES = [
    "std_pca_stats",
    "raw_pca",
    "raw_pca_nostd",
    "raw_pca_stats",
    "std_pca",
    "rg_pca",
    "rg_pca_stats",
    "raw",
    "std",
    "rg",
    "raw_pca256_stats",
    "std_pca256_stats",
    "raw_pca_stats_extra",
    "raw_stats",
    "raw_stats_extra",
    "std_pca_stats_extra",
    "raw_pca_g100_c20",
    "raw_pca_g30_c10",
]

CNN_FEATURES = [
    "cnn_raw",
    "cnn_std",
    "cnn_rg",
    "cnn_953",
    "cnn_raw_pca_stats",
    "cnn_rg_pca_stats",
    "cnn_raw_stats",
    "cnn_raw_stats_extra",
    "cnn_std_pca_stats_extra",
]


def base_train(model: str) -> dict:
    d = dict(
        epochs=80,
        batch_size=512,
        lr=1e-3,
        weight_decay=1e-4,
        patience=10,
        scheduler="plateau",
        dropout=0.2,
        hidden=256,
        n_layers=3,
        proj_channels=64,
        proj_length=16,
    )
    if model == "lr":
        d.update(lr=0.03, weight_decay=0.01, epochs=150, patience=25)
    elif model == "res_mlp":
        d.update(lr=5e-4, hidden=1024)
    elif model == "direct_1dcnn":
        d.update(dropout=0.1)
    return d


def base_arch(model: str) -> dict:
    if model == "clustered_branch_1dcnn":
        return dict(g_channels=[32, 64, 128], c_channels=[16, 32], kernel_size=5, head_hidden=256)
    if model == "deepinsight_2dcnn":
        return dict(
            channels=[32, 64, 128, 128],
            kernel_size=5,
            head_hidden=256,
            img_size=32,
            pca_components=50,
            perplexity=30.0,
        )
    return {}


def base_muon(model: str) -> dict:
    lr_map = {
        "lr": 0.05,
        "mlp": 0.02,
        "res_mlp": 0.001,
        "proj_1dcnn": 0.05,
        "direct_1dcnn": 0.005,
        "clustered_branch_1dcnn": 0.01,
        "deepinsight_2dcnn": 0.02,
    }
    return dict(muon_lr=lr_map[model], adam_lr=1e-3, weight_decay=0.0)


def make_config(
    model: str,
    split: str,
    feature: str,
    *,
    optimizer: str = "adamw",
    seed: int = 42,
    rounds=(0, 1, 2, 3, 4),
    train: dict | None = None,
    arch: dict | None = None,
    muon: dict | None = None,
    smoothing: float = 0.001,
    ema: float = 0.0,
    aux: dict | None = None,
    clip: float = 0.0,
    tag: str | None = None,
    save_checkpoints: bool = False,
    save_test_folds: bool = False,
) -> dict:
    cfg = {
        "model": model,
        "split": split,
        "feature": feature,
        "optimizer": optimizer,
        "seed": int(seed),
        "rounds": list(rounds),
        "train": {**base_train(model), **(train or {})},
        "arch": {**base_arch(model), **(arch or {})},
        "smoothing": float(smoothing),
        "ema": {"decay": float(ema)},
        "aux": aux or {"mode": "none", "weight": 0.0},
        "clip": float(clip),
        "save_checkpoints": bool(save_checkpoints),
        "save_test_folds": bool(save_test_folds),
    }
    if optimizer == "muon":
        cfg["muon"] = {**base_muon(model), **(muon or {})}
    if tag:
        cfg["tag"] = tag
    return cfg


def write_configs(configs: list[dict], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(configs, ensure_ascii=False, indent=2), encoding="utf-8")
    return p

#!/usr/bin/env python3
"""v4 trainer: 7 MoA base models on the 4+1 protocol with new features/recipes.

This trainer is intentionally self-contained so the existing handoff pipeline is
not disturbed.  It consumes the fit-only feature caches produced by
``src/build_features_v4.py``::

    results/v4/features_{split}/{feature}/round_{k}.npz
        X, X_test, sig_id, test_sig_id, is_trt

and supports:

* both splits: ``drug_group`` and ``E`` (4+1: fit = outer_fold != k, val+test = k);
* all 7 models (lr, mlp, res_mlp, proj_1dcnn, direct_1dcnn,
  clustered_branch_1dcnn, deepinsight_2dcnn);
* AdamW and Muon (per-model Muon lr);
* label smoothing, prediction clipping (reported post-hoc);
* EMA weight averaging (evaluated alongside raw weights; best state kept);
* non-scored transfer: joint multi-task (206 + 402 outputs) and
  pretrain-on-608 -> swap head -> fine-tune on 206.

A run is driven by a JSON config (one dict, or a list of dicts)::

    python src/train_v4.py --configs configs.json --out-dir results/v4/runs

Outputs per run: ``metrics.json``, ``oof.npy``, ``test_mean.npy``,
``fold_metrics.csv``, ``history_fold_*.json``, ``config.json``, ``run.log``;
optional checkpoints when ``save_checkpoints`` is true.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import common  # noqa: E402
import extra_preprocessing as ep  # noqa: E402
import models  # noqa: E402
import train_split_sweep as base  # noqa: E402
from extra_models import ClusteredBranch1DCNN, DeepInsight2DCNN, count_parameters  # noqa: E402
from muon import build_muon_optimizer  # noqa: E402
from train_loss_experiments import WeightedSmoothedBCE  # noqa: E402

N_SCORED = common.N_SCORED
N_AUX = common.N_NONSCORED
ALL_MODELS = base.ALL_MODELS
EXISTING_MODELS = base.EXISTING_MODELS
SPLIT_FILES = {
    "drug_group": ROOT / "data" / "processed" / "folds_drug_group.csv",
    "E": ROOT / "MoA_CV_v1_seed42(1)" / "folds_E.csv",
}
SPLIT_LABELS = {"drug_group": "drug_group", "E": "E"}

# Default Muon learning rates (selected on E + 4+1 in the previous round).
DEFAULT_MUON_LR = {
    "lr": 0.05,
    "mlp": 0.02,
    "res_mlp": 0.001,
    "proj_1dcnn": 0.05,
    "direct_1dcnn": 0.005,
    "clustered_branch_1dcnn": 0.01,
    "deepinsight_2dcnn": 0.02,
}

_DATA_CACHE: dict[str, dict] = {}


def get_split_data(split: str) -> dict:
    """Cache the raw tables / labels per split (they are large to re-read)."""
    if split not in _DATA_CACHE:
        _DATA_CACHE[split] = ep.load_extra_data(folds_file=SPLIT_FILES[split])
    return _DATA_CACHE[split]


def default_train(model: str) -> dict:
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
    elif model == "mlp":
        d.update(hidden=256)
    elif model == "res_mlp":
        d.update(lr=5e-4, hidden=1024)
    elif model == "proj_1dcnn":
        d.update(proj_channels=64, proj_length=16)
    elif model == "direct_1dcnn":
        d.update(dropout=0.1)
    elif model == "clustered_branch_1dcnn":
        d.update(dropout=0.2)
    elif model == "deepinsight_2dcnn":
        d.update(dropout=0.2)
    return d


def default_arch(model: str) -> dict:
    if model == "clustered_branch_1dcnn":
        return dict(
            g_channels=[32, 64, 128],
            c_channels=[16, 32],
            kernel_size=5,
            head_hidden=256,
        )
    if model == "deepinsight_2dcnn":
        return dict(
            channels=[32, 64, 128, 128],
            kernel_size=5,
            head_hidden=256,
            img_size=32,
            pca_components=50,
            perplexity=30.0,
            mapping_rep=None,
        )
    return {}


def mapping_rep_for(feature: str, arch: dict) -> str:
    explicit = arch.get("mapping_rep")
    if explicit:
        return str(explicit)
    if feature.startswith("cnn_rg"):
        return "rg"
    if feature.startswith("cnn_raw"):
        return "raw"
    return "std"


def build_cfg(model: str, config: dict) -> common.TrainConfig:
    train = default_train(model)
    train.update(config.get("train", {}) or {})
    # only keep TrainConfig fields
    fields = set(common.TrainConfig.__dataclass_fields__.keys())
    train = {k: v for k, v in train.items() if k in fields}
    return common.TrainConfig(**train)


def build_arch(model: str, config: dict) -> dict:
    arch = default_arch(model)
    arch.update(config.get("arch", {}) or {})
    return arch


def build_muon_cfg(model: str, config: dict) -> dict:
    raw = dict(config.get("muon", {}) or {})
    return {
        "muon_lr": float(raw.get("muon_lr", DEFAULT_MUON_LR.get(model, 0.02))),
        "adam_lr": float(raw.get("adam_lr", 1e-3)),
        "weight_decay": float(raw.get("weight_decay", 0.0)),
        "momentum": float(raw.get("momentum", 0.95)),
        "nesterov": bool(raw.get("nesterov", True)),
        "ns_steps": int(raw.get("ns_steps", 5)),
        "scope": str(raw.get("scope", "all")),
    }


def run_id_for(config: dict) -> str:
    key = {
        k: config.get(k)
        for k in (
            "model",
            "split",
            "feature",
            "optimizer",
            "seed",
            "rounds",
            "train",
            "arch",
            "muon",
            "smoothing",
            "ema",
            "aux",
        )
    }
    digest = hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:8]
    parts = [
        str(config["split"]),
        str(config["model"]),
        str(config["feature"]),
        str(config.get("optimizer", "adamw")),
        f"s{config.get('seed', 42)}",
    ]
    rounds = config.get("rounds", [0, 1, 2, 3, 4])
    if list(rounds) != [0, 1, 2, 3, 4]:
        parts.append("r" + "".join(str(k) for k in rounds))
    if config.get("tag"):
        parts.append(str(config["tag"]))
    return "__".join(parts) + "__" + digest


# --------------------------------------------------------------------------- #
# Feature cache loading
# --------------------------------------------------------------------------- #
def load_feature_round(features_root: Path, split: str, feature: str, k: int) -> dict:
    path = features_root / f"features_{split}" / feature / f"round_{k}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing feature cache {path}")
    with np.load(path, allow_pickle=False) as data:
        out = {key: data[key] for key in data.files}
    return out


def check_align(data: dict, comps: dict) -> None:
    if "sig_id" in comps:
        got = np.asarray(comps["sig_id"], dtype=str)
        want = np.asarray(data["train_sig_id"], dtype=str)
        if got.shape != want.shape or not np.array_equal(got, want):
            raise ValueError("feature cache sig_id order differs from folds/targets")
    if "test_sig_id" in comps:
        got = np.asarray(comps["test_sig_id"], dtype=str)
        want = np.asarray(data["test_sig_id"], dtype=str)
        if got.shape != want.shape or not np.array_equal(got, want):
            raise ValueError("feature cache test_sig_id order differs from submission")


# --------------------------------------------------------------------------- #
# DeepInsight mapping cache
# --------------------------------------------------------------------------- #
def get_deepinsight_mapping(
    g_fit: np.ndarray,
    c_fit: np.ndarray,
    arch: dict,
    seed: int,
    split: str,
    fold: int,
    cache_dir: Path,
) -> dict:
    rep = mapping_rep_for(str(arch.get("_feature", "")), arch)
    pca_components = int(arch.get("pca_components", 50))
    perplexity = float(arch.get("perplexity", 30.0))
    img_size = int(arch.get("img_size", 32))
    key = f"{split}_fold{fold}_{rep}_pca{pca_components}_perp{perplexity:g}_img{img_size}_seed{seed}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            return {"agg": data["agg"]}
    mapping = ep.deepinsight_mapping(
        g_fit,
        c_fit,
        pca_components=pca_components,
        embed_method="tsne",
        tsne_metric="cosine",
        perplexity=perplexity,
        img_size=img_size,
        seed=seed,
    )
    agg = np.asarray(mapping["agg"], dtype=np.float32)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, agg=agg)
    tmp.replace(path)
    return {"agg": agg}


# --------------------------------------------------------------------------- #
# Model construction
# --------------------------------------------------------------------------- #
def build_model(
    model_name: str,
    X: np.ndarray,
    cfg: common.TrainConfig,
    arch: dict,
    n_out: int,
    fit_mask: np.ndarray,
    seed: int,
    split: str,
    fold: int,
    mapping_dir: Path,
    feature: str,
):
    n_features = int(X.shape[1])
    if model_name in EXISTING_MODELS:
        model = models.build_model(model_name, n_features, n_out, cfg)
        model_config = {"architecture": model_name, "n_features": n_features}
        return model, model_config

    if n_features < 876:
        raise ValueError(f"{model_name} requires g/c-first CNN feature spec, got {n_features} columns")
    if not feature.startswith("cnn_"):
        raise ValueError(f"{model_name} requires a cnn_* feature spec, got {feature}")

    g = X[:, :772]
    c = X[:, 772:872]
    n_cond = n_features - 872

    if model_name == "clustered_branch_1dcnn":
        _, _, g_order = ep.correlation_cluster_order(g[fit_mask])
        _, _, c_order = ep.correlation_cluster_order(c[fit_mask])
        g_channels = tuple(int(v) for v in arch.get("g_channels", [32, 64, 128]))
        c_channels = tuple(int(v) for v in arch.get("c_channels", [16, 32]))
        model = ClusteredBranch1DCNN(
            n_g=772,
            n_c=100,
            n_cond=n_cond,
            n_out=n_out,
            g_channels=g_channels,
            c_channels=c_channels,
            kernel_size=int(arch.get("kernel_size", 5)),
            dropout=cfg.dropout,
            head_hidden=int(arch.get("head_hidden", 256)),
            g_order=g_order,
            c_order=c_order,
        )
        model_config = {
            "architecture": model_name,
            "n_g": 772,
            "n_c": 100,
            "n_cond": n_cond,
            "g_channels": list(g_channels),
            "c_channels": list(c_channels),
            "kernel_size": int(arch.get("kernel_size", 5)),
            "dropout": cfg.dropout,
            "head_hidden": int(arch.get("head_hidden", 256)),
            "feature": feature,
        }
        return model, model_config

    if model_name == "deepinsight_2dcnn":
        arch2 = dict(arch)
        arch2["_feature"] = feature
        mapping = get_deepinsight_mapping(g[fit_mask], c[fit_mask], arch2, seed, split, fold, mapping_dir)
        channels = tuple(int(v) for v in arch.get("channels", [32, 64, 128, 128]))
        img_size = int(arch.get("img_size", 32))
        model = DeepInsight2DCNN(
            n_features=872,
            n_cond=n_cond,
            n_out=n_out,
            img_size=img_size,
            channels=channels,
            kernel_size=int(arch.get("kernel_size", 5)),
            dropout=cfg.dropout,
            head_hidden=int(arch.get("head_hidden", 256)),
            pixel_agg=mapping["agg"],
        )
        model_config = {
            "architecture": model_name,
            "n_features": 872,
            "n_cond": n_cond,
            "channels": list(channels),
            "kernel_size": int(arch.get("kernel_size", 5)),
            "dropout": cfg.dropout,
            "head_hidden": int(arch.get("head_hidden", 256)),
            "img_size": img_size,
            "pca_components": int(arch.get("pca_components", 50)),
            "perplexity": float(arch.get("perplexity", 30.0)),
            "mapping_rep": mapping_rep_for(feature, arch),
            "feature": feature,
        }
        return model, model_config

    raise ValueError(f"unknown model {model_name}")


# --------------------------------------------------------------------------- #
# EMA helpers
# --------------------------------------------------------------------------- #
@torch.no_grad()
def ema_update(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for (name_e, p_e), (name, p) in zip(ema_model.named_parameters(), model.named_parameters()):
        if name_e != name:
            raise RuntimeError(f"EMA parameter order mismatch: {name_e} != {name}")
        p_e.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
    for (name_e, b_e), (name, b) in zip(ema_model.named_buffers(), model.named_buffers()):
        if name_e != name:
            raise RuntimeError(f"EMA buffer order mismatch: {name_e} != {name}")
        if b_e.is_floating_point():
            b_e.mul_(decay).add_(b.detach(), alpha=1.0 - decay)
        else:
            b_e.copy_(b)


def clone_state(model: nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def truncate_state_head(state: dict, model: nn.Module, n_scored: int = N_SCORED) -> dict:
    """Return a copy of ``state`` whose output head is cut to ``n_scored`` rows.

    Used after pretrain -> fine-tune head swap: a state captured during the
    608-output pretrain phase has a 608-row head; the fine-tune model has a
    206-row head.  The first 206 rows are exactly the scored outputs.
    """
    out = {k: v for k, v in state.items()}
    target = None
    if hasattr(model, "head") and isinstance(model.head, nn.Linear):
        target = "head"
    elif hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        target = "fc"
    elif hasattr(model, "head") and isinstance(model.head, nn.Sequential):
        last_name = None
        for name, mod in model.head.named_modules():
            if isinstance(mod, nn.Linear):
                last_name = name
        target = f"head.{last_name}"
    else:
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                target = name
    if target is None:
        return out
    wk, bk = f"{target}.weight", f"{target}.bias"
    if wk in out and out[wk].shape[0] != n_scored:
        out[wk] = out[wk][:n_scored].clone()
    if bk in out and out[bk].shape[0] != n_scored:
        out[bk] = out[bk][:n_scored].clone()
    return out


# --------------------------------------------------------------------------- #
# Head swap for pretrain -> fine-tune
# --------------------------------------------------------------------------- #
def swap_head_to_scored(model: nn.Module, n_scored: int = N_SCORED) -> None:
    """Replace the final Linear head with a 206-output head, copying scored rows."""
    target_parent = None
    target_name = None
    target_module = None

    if hasattr(model, "head") and isinstance(model.head, nn.Linear):
        target_module = model.head
        target_parent = model
        target_name = "head"
    elif hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        target_module = model.fc
        target_parent = model
        target_name = "fc"
    elif hasattr(model, "head") and isinstance(model.head, nn.Sequential):
        last_name = None
        last_mod = None
        for name, mod in model.head.named_modules():
            if isinstance(mod, nn.Linear):
                last_name, last_mod = name, mod
        if last_mod is None:
            raise RuntimeError("could not find output Linear inside model.head")
        target_module = last_mod
        target_parent = model.head
        target_name = last_name
    else:
        last_name = None
        last_mod = None
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                last_name, last_mod = name, mod
        if last_mod is None:
            raise RuntimeError("could not find any Linear layer")
        target_module = last_mod
        parts = last_name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        target_parent = parent
        target_name = parts[-1]

    old = target_module
    if old.out_features == n_scored:
        return
    if old.out_features < n_scored:
        raise ValueError(f"old head has {old.out_features} outputs, cannot copy {n_scored}")
    new = nn.Linear(old.in_features, n_scored).to(old.weight.device)
    with torch.no_grad():
        new.weight.copy_(old.weight[:n_scored])
        new.bias.copy_(old.bias[:n_scored])
    if isinstance(target_parent, nn.Sequential):
        setattr(target_parent, str(int(target_name)), new)
    else:
        setattr(target_parent, target_name, new)


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #
def _make_scheduler(optimizer, cfg: common.TrainConfig, total_epochs: int):
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(total_epochs), 1))
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
    )


def _make_optimizer(model: nn.Module, cfg: common.TrainConfig, optimizer_name: str, muon_cfg: dict):
    if optimizer_name == "muon":
        return build_muon_optimizer(model, **muon_cfg)
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def _eval_loss(model: nn.Module, X: torch.Tensor, y: torch.Tensor, n_eval_cols: int = N_SCORED) -> float:
    model.eval()
    logits = common.predict_logits(model, X)
    loss = common.logloss_from_logits(logits, y, n_eval_cols)
    model.train()
    return float(loss)


def train_model_v4(
    model: nn.Module,
    X_fit: np.ndarray,
    y_fit_scored: np.ndarray,
    y_fit_aux: np.ndarray | None,
    X_val: np.ndarray,
    y_val_scored: np.ndarray,
    y_val_aux: np.ndarray | None,
    cfg: common.TrainConfig,
    optimizer_name: str,
    muon_cfg: dict,
    device: torch.device,
    seed: int,
    smoothing: float,
    aux_mode: str,
    aux_weight: float,
    pretrain_epochs: int,
    finetune_lr_scale: float,
    ema_decay: float,
):
    """Train one fold.  Returns (best_model, history, best_loss, best_epoch, epochs_run, best_kind)."""
    common.set_seed(seed)
    model = model.to(device)
    Xf = common._as_tensor(X_fit, device)
    Xv = common._as_tensor(X_val, device)
    yf_s = common._as_tensor(y_fit_scored, device)
    yv_s = common._as_tensor(y_val_scored, device)
    yf_a = common._as_tensor(y_fit_aux, device) if y_fit_aux is not None else None
    yv_a = common._as_tensor(y_val_aux, device) if y_val_aux is not None else None

    use_aux = aux_mode in ("joint", "pretrain") and yf_a is not None
    joint = use_aux and aux_mode == "joint"
    pretrain = use_aux and aux_mode == "pretrain" and pretrain_epochs > 0
    scored_criterion = WeightedSmoothedBCE(pos_weight=None, smoothing=smoothing).to(device)
    aux_criterion = nn.BCEWithLogitsLoss()

    def make_opt(m):
        return _make_optimizer(m, cfg, optimizer_name, muon_cfg)

    def run_epochs(
        m,
        opt,
        sched,
        n_epochs: int,
        phase: str,
        start_epoch: int,
        best_loss: float,
        best_state: dict,
        best_kind: str,
        best_epoch: int,
        bad_epochs: int,
        history: dict,
        ema_model,
        global_epoch_offset: int,
        patience: int,
    ):
        n_train = Xf.shape[0]
        drop_last = n_train > cfg.batch_size
        for local_ep in range(n_epochs):
            m.train()
            perm = torch.randperm(n_train, device=device)
            running, seen = 0.0, 0
            for start in range(0, n_train, cfg.batch_size):
                idx = perm[start : start + cfg.batch_size]
                if drop_last and idx.numel() < 2:
                    continue
                opt.zero_grad(set_to_none=True)
                logits = m(Xf[idx])
                if phase == "joint" or phase == "pretrain":
                    loss = scored_criterion(logits[:, :N_SCORED], yf_s[idx])
                    if aux_weight > 0:
                        loss = loss + aux_weight * aux_criterion(logits[:, N_SCORED:], yf_a[idx])
                else:
                    loss = scored_criterion(logits[:, :N_SCORED], yf_s[idx])
                loss.backward()
                clip_grad_norm_(m.parameters(), 5.0)
                opt.step()
                if ema_model is not None:
                    ema_update(ema_model, m, ema_decay)
                running += float(loss.item()) * idx.numel()
                seen += int(idx.numel())
            train_loss = running / max(seen, 1)

            raw_loss = _eval_loss(m, Xv, yv_s, N_SCORED)
            ema_loss = None
            if ema_model is not None:
                ema_loss = _eval_loss(ema_model, Xv, yv_s, N_SCORED)
            history["train"].append(train_loss)
            history["internal"].append(raw_loss)
            if ema_loss is not None:
                history["internal_ema"].append(ema_loss)

            if ema_loss is not None and ema_loss < raw_loss:
                cand_loss, cand_kind, cand_model = ema_loss, "ema", ema_model
            else:
                cand_loss, cand_kind, cand_model = raw_loss, "raw", m

            if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                sched.step(raw_loss)
            else:
                sched.step()

            if cand_loss < best_loss - 1e-6:
                best_loss = cand_loss
                best_state = clone_state(cand_model)
                best_kind = cand_kind
                best_epoch = global_epoch_offset + local_ep + 1
                bad_epochs = 0
            else:
                bad_epochs += 1

            if patience > 0 and bad_epochs >= patience:
                return m, opt, sched, best_loss, best_state, best_kind, best_epoch, bad_epochs, history, ema_model, global_epoch_offset + local_ep + 1, True
        return m, opt, sched, best_loss, best_state, best_kind, best_epoch, bad_epochs, history, ema_model, global_epoch_offset + n_epochs, False

    history: dict[str, list[float]] = {"train": [], "internal": [], "internal_ema": []}
    best_loss = float("inf")
    best_state = clone_state(model)
    best_kind = "raw"
    best_epoch = 0
    bad_epochs = 0
    epochs_run = 0

    ema_model = copy.deepcopy(model) if ema_decay and ema_decay > 0 else None
    if ema_model is not None:
        ema_model.eval()

    optimizer = make_opt(model)
    total_epochs = int(cfg.epochs)

    if pretrain:
        p_epochs = min(int(pretrain_epochs), total_epochs)
        scheduler = _make_scheduler(optimizer, cfg, p_epochs)
        model, optimizer, scheduler, best_loss, best_state, best_kind, best_epoch, bad_epochs, history, ema_model, epochs_run, _ = run_epochs(
            model,
            optimizer,
            scheduler,
            p_epochs,
            "pretrain",
            0,
            best_loss,
            best_state,
            best_kind,
            best_epoch,
            bad_epochs,
            history,
            ema_model,
            0,
            patience=0,
        )
        # Swap the 608-output head for a 206-output head, copying the scored rows.
        swap_head_to_scored(model, N_SCORED)
        model = model.to(device)
        # A best state captured in the pretrain phase still has a 608-row head;
        # cut it to the 206 scored rows so it stays loadable after fine-tuning.
        best_state = truncate_state_head(best_state, model, N_SCORED)
        if ema_model is not None:
            ema_model = copy.deepcopy(model)
            ema_model.eval()
        if cfg.lr is not None:
            cfg = copy.copy(cfg)
            cfg.lr = float(cfg.lr) * float(finetune_lr_scale)
        if optimizer_name == "muon":
            muon_cfg = dict(muon_cfg)
            muon_cfg["muon_lr"] = float(muon_cfg["muon_lr"]) * float(finetune_lr_scale)
            muon_cfg["adam_lr"] = float(muon_cfg["adam_lr"]) * float(finetune_lr_scale)
        optimizer = make_opt(model)
        remaining = max(0, total_epochs - p_epochs)
        scheduler = _make_scheduler(optimizer, cfg, max(remaining, 1))
        model, optimizer, scheduler, best_loss, best_state, best_kind, best_epoch, bad_epochs, history, ema_model, epochs_run, _ = run_epochs(
            model,
            optimizer,
            scheduler,
            remaining,
            "finetune",
            p_epochs,
            best_loss,
            best_state,
            best_kind,
            best_epoch,
            bad_epochs,
            history,
            ema_model,
            p_epochs,
            patience=int(cfg.patience),
        )
    else:
        phase = "joint" if joint else "plain"
        scheduler = _make_scheduler(optimizer, cfg, total_epochs)
        model, optimizer, scheduler, best_loss, best_state, best_kind, best_epoch, bad_epochs, history, ema_model, epochs_run, _ = run_epochs(
            model,
            optimizer,
            scheduler,
            total_epochs,
            phase,
            0,
            best_loss,
            best_state,
            best_kind,
            best_epoch,
            bad_epochs,
            history,
            ema_model,
            0,
            patience=int(cfg.patience),
        )

    model.load_state_dict(best_state)
    model.eval()
    del Xf, Xv, yf_s, yv_s, yf_a, yv_a
    if ema_model is not None:
        del ema_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, history, float(best_loss), int(best_epoch), int(epochs_run), str(best_kind)


# --------------------------------------------------------------------------- #
# One run (all folds)
# --------------------------------------------------------------------------- #
def run_config(config: dict, out_root: Path, features_root: Path, mapping_root: Path, force: bool = False) -> dict:
    model_name = str(config["model"])
    split = str(config["split"])
    feature = str(config["feature"])
    optimizer_name = str(config.get("optimizer", "adamw"))
    seed = int(config.get("seed", 42))
    rounds = sorted(set(int(k) for k in config.get("rounds", [0, 1, 2, 3, 4])))
    if model_name not in ALL_MODELS:
        raise ValueError(f"unknown model {model_name}")
    if split not in SPLIT_FILES:
        raise ValueError(f"unknown split {split}")
    if optimizer_name not in ("adamw", "muon"):
        raise ValueError(f"unknown optimizer {optimizer_name}")

    cfg = build_cfg(model_name, config)
    arch = build_arch(model_name, config)
    muon_cfg = build_muon_cfg(model_name, config)
    smoothing = float(config.get("smoothing", 0.001))
    ema_cfg = dict(config.get("ema", {}) or {})
    ema_decay = float(ema_cfg.get("decay", 0.0))
    aux_cfg = dict(config.get("aux", {}) or {})
    aux_mode = str(aux_cfg.get("mode", "none"))
    aux_weight = float(aux_cfg.get("weight", 0.0))
    pretrain_epochs = int(aux_cfg.get("pretrain_epochs", 0))
    if aux_mode == "pretrain" and pretrain_epochs <= 0:
        aux_mode = "joint" if aux_weight > 0 else "none"
    finetune_lr_scale = float(aux_cfg.get("finetune_lr_scale", 1.0))
    clip = float(config.get("clip", 0.0))
    save_ckpt = bool(config.get("save_checkpoints", False))
    save_test_folds = bool(config.get("save_test_folds", False))
    tag = config.get("tag")

    run_id = str(config.get("run_id") or run_id_for(config))
    run_dir = out_root / run_id
    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file() and not force:
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    config_full = dict(config)
    config_full["run_id"] = run_id
    (run_dir / "config.json").write_text(json.dumps(config_full, ensure_ascii=False, indent=2), encoding="utf-8")

    data = get_split_data(split)
    folds = data["folds"]
    y = data["y"]
    y_aux = data["y_aux"]
    y_keep = base.dominant_keep_mask(folds, y)
    n_trt = len(y)
    n_test = len(data["test_sig_id"])
    device = base.get_device()

    log(
        f"run={run_id} model={model_name} split={split} feature={feature} opt={optimizer_name} "
        f"seed={seed} rounds={rounds} smoothing={smoothing} ema={ema_decay} aux={aux_mode}/{aux_weight} "
        f"cfg={asdict(cfg)}"
    )

    oof = np.full((n_trt, N_SCORED), np.nan, dtype=np.float32)
    oof_mask = np.zeros(n_trt, dtype=bool)
    test_folds: dict[int, np.ndarray] = {}
    fold_rows: list[dict] = []
    histories: dict[int, dict] = {}
    n_params: int | None = None
    n_features: int | None = None
    total_train = total_infer = 0.0
    t0 = time.time()

    for k in rounds:
        fit_mask = folds["outer_fold"].to_numpy() != k
        val_mask = ~fit_mask
        if not (fit_mask.any() and val_mask.any()):
            raise ValueError(f"{split} fold {k} has empty fit/val")

        comps = load_feature_round(features_root, split, feature, k)
        check_align(data, comps)
        X_all = np.asarray(comps["X"], dtype=np.float32)
        X_test = np.asarray(comps["X_test"], dtype=np.float32)
        n_features = int(X_all.shape[1])
        if X_all.shape[0] != n_trt or X_test.shape[0] != n_test:
            raise ValueError(f"unexpected feature shape {X_all.shape}/{X_test.shape}")
        if not np.isfinite(X_all).all() or not np.isfinite(X_test).all():
            raise ValueError("non-finite feature values")

        n_out = N_SCORED + (N_AUX if aux_mode in ("joint", "pretrain") else 0)
        common.set_seed(seed)
        model, model_config = build_model(
            model_name,
            X_all,
            cfg,
            arch,
            n_out,
            fit_mask,
            seed,
            split,
            k,
            mapping_root / split,
            feature,
        )
        model = model.to(device)
        n_params = count_parameters(model)

        y_fit_aux = y_aux[fit_mask] if aux_mode in ("joint", "pretrain") else None
        y_val_aux = y_aux[val_mask] if aux_mode in ("joint", "pretrain") else None

        t_train = time.time()
        model, hist, best_val, best_epoch, epochs_run, best_kind = train_model_v4(
            model,
            X_all[fit_mask],
            y[fit_mask],
            y_fit_aux,
            X_all[val_mask],
            y[val_mask],
            y_val_aux,
            cfg,
            optimizer_name,
            muon_cfg,
            device,
            seed,
            smoothing,
            aux_mode,
            aux_weight,
            pretrain_epochs,
            finetune_lr_scale,
            ema_decay,
        )
        train_sec = time.time() - t_train
        total_train += train_sec

        t_infer = time.time()
        val_logits = common.predict_logits(model, common._as_tensor(X_all[val_mask], device))
        val_prob = torch.sigmoid(val_logits[:, :N_SCORED]).cpu().numpy().astype(np.float32)
        test_logits = common.predict_logits(model, common._as_tensor(X_test, device))
        test_prob = torch.sigmoid(test_logits[:, :N_SCORED]).cpu().numpy().astype(np.float32)
        test_prob[~data["test_is_trt"]] = 0.0
        infer_sec = time.time() - t_infer
        total_infer += infer_sec
        if not np.isfinite(val_prob).all() or not np.isfinite(test_prob).all():
            raise ValueError(f"{model_name} fold {k}: NaN/inf prediction")

        val_ll = common.columnwise_logloss(y[val_mask], val_prob)
        oof[val_mask] = val_prob
        oof_mask[val_mask] = True
        test_folds[k] = test_prob
        if save_test_folds:
            np.save(run_dir / f"test_fold_{k}.npy", test_prob)

        if save_ckpt:
            torch.save(
                {
                    "model": model_name,
                    "split": split,
                    "feature": feature,
                    "optimizer": optimizer_name,
                    "round": k,
                    "seed": seed,
                    "state_dict": model.state_dict(),
                    "model_config": model_config,
                    "train_config": asdict(cfg),
                    "muon": muon_cfg if optimizer_name == "muon" else None,
                    "smoothing": smoothing,
                    "ema_decay": ema_decay,
                    "aux": aux_cfg,
                    "best_epoch": best_epoch,
                    "best_kind": best_kind,
                },
                run_dir / f"fold_{k}_best.pt",
            )

        histories[k] = {
            "train": hist["train"],
            "internal": hist["internal"],
            "internal_ema": hist.get("internal_ema", []),
            "best_epoch": best_epoch,
            "best_eval": float(best_val),
            "best_kind": best_kind,
            "epochs_run": int(epochs_run),
        }
        (run_dir / f"history_fold_{k}.json").write_text(
            json.dumps(histories[k], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        fold_rows.append(
            {
                "round": k,
                "val_logloss": float(val_ll),
                "internal_logloss": float(best_val),
                "best_epoch": int(best_epoch),
                "best_kind": best_kind,
                "epochs_run": int(epochs_run),
                "train_seconds": round(train_sec, 2),
                "infer_seconds": round(infer_sec, 2),
                "n_fit": int(fit_mask.sum()),
                "n_val": int(val_mask.sum()),
                "n_params": int(n_params),
            }
        )
        log(
            f"fold_{k}: val={val_ll:.6f} internal={best_val:.6f} best_epoch={best_epoch} "
            f"kind={best_kind} epochs={epochs_run} train={train_sec:.1f}s infer={infer_sec:.1f}s"
        )
        del model, X_all, X_test, val_logits, test_logits
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    pd.DataFrame(fold_rows).to_csv(run_dir / "fold_metrics.csv", index=False)

    full = rounds == [0, 1, 2, 3, 4] and oof_mask.all()
    if not full:
        metrics = {
            "run_id": run_id,
            "model": model_name,
            "split": split,
            "feature": feature,
            "optimizer": optimizer_name,
            "seed": seed,
            "partial": True,
            "rounds": rounds,
            "n_params": int(n_params or 0),
            "total_seconds": round(time.time() - t0, 2),
            "fold_metrics": fold_rows,
            "config": config_full,
        }
        (run_dir / "partial_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"PARTIAL {run_id}")
        return metrics

    oof206 = float(common.columnwise_logloss(y, oof))
    oof203 = float(common.columnwise_logloss(y[:, y_keep], oof[:, y_keep]))
    test_mean = np.mean([test_folds[k] for k in range(5)], axis=0).astype(np.float32)
    test_mean[~data["test_is_trt"]] = 0.0
    if not np.isfinite(oof).all() or not np.isfinite(test_mean).all():
        raise ValueError("final OOF/test contains NaN/inf")
    if not (test_mean[~data["test_is_trt"]] == 0).all():
        raise ValueError("test ctl_vehicle rows are not zero")
    np.save(run_dir / "oof.npy", oof)
    np.save(run_dir / "oof_sig_id.npy", np.asarray(data["train_sig_id"], dtype=str))
    np.save(run_dir / "test_mean.npy", test_mean)
    np.save(run_dir / "test_sig_id.npy", np.asarray(data["test_sig_id"], dtype=str))
    np.save(run_dir / "test_is_trt.npy", data["test_is_trt"])
    pd.DataFrame({"label": data["label_names"], "oof_logloss": base.per_label_logloss(y, oof)}).to_csv(
        run_dir / "label_metrics.csv", index=False
    )

    clipped = None
    if clip > 0:
        oof_c = np.clip(oof, clip, 1.0 - clip)
        clipped = {
            "clip": clip,
            "oof_logloss_206": float(common.columnwise_logloss(y, oof_c)),
            "oof_logloss_203_excl_dominant": float(common.columnwise_logloss(y[:, y_keep], oof_c[:, y_keep])),
        }

    fold_losses = [r["val_logloss"] for r in fold_rows]
    metrics = {
        "run_id": run_id,
        "model": model_name,
        "display_name": base.MODEL_DISPLAY.get(model_name, model_name),
        "protocol": "valtest_4train_1val_test",
        "split": split,
        "feature": feature,
        "optimizer": optimizer_name,
        "seed": seed,
        "rounds": rounds,
        "smoothing": smoothing,
        "ema_decay": ema_decay,
        "aux": aux_cfg,
        "clip": clip,
        "n_features": n_features,
        "n_params": int(n_params or 0),
        "oof_logloss_206": oof206,
        "oof_logloss_203_excl_dominant": oof203,
        "clipped": clipped,
        "fold_mean": float(np.mean(fold_losses)),
        "fold_std": float(np.std(fold_losses)),
        "fold_logloss": fold_losses,
        "total_train_seconds": round(total_train, 2),
        "total_infer_seconds": round(total_infer, 2),
        "total_seconds": round(time.time() - t0, 2),
        "model_config": model_config,
        "train_config": asdict(cfg),
        "muon": muon_cfg if optimizer_name == "muon" else None,
        "n_fit_per_fold": [r["n_fit"] for r in fold_rows],
        "n_val_per_fold": [r["n_val"] for r in fold_rows],
        "best_kinds": [r["best_kind"] for r in fold_rows],
        "config": config_full,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    log(
        f"DONE {run_id}: OOF={oof206:.6f} OOF203={oof203:.6f} "
        f"fold={np.mean(fold_losses):.6f}±{np.std(fold_losses):.6f} total={time.time()-t0:.1f}s"
    )
    return metrics


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def load_configs(path: str | Path) -> list[dict]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        raise ValueError("configs JSON must be a dict or a list of dicts")
    return raw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="v4 trainer")
    parser.add_argument("--configs", required=True, help="JSON file with one config dict or a list")
    parser.add_argument("--out-dir", default="results/v4/runs")
    parser.add_argument("--features-root", default="results/v4")
    parser.add_argument("--mapping-root", default="results/v4/mappings")
    parser.add_argument("--shard", default=None, help="i/n shard of the config list")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args(argv)

    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    features_root = Path(args.features_root)
    if not features_root.is_absolute():
        features_root = ROOT / features_root
    mapping_root = Path(args.mapping_root)
    if not mapping_root.is_absolute():
        mapping_root = ROOT / mapping_root
    out_root.mkdir(parents=True, exist_ok=True)

    configs = load_configs(args.configs)
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        configs = configs[i::n]

    if args.summary_only:
        from summarize_v4 import write_summary

        write_summary(out_root)
        return 0

    failures = 0
    for idx, config in enumerate(configs):
        t0 = time.time()
        try:
            run_config(config, out_root, features_root, mapping_root, force=args.force)
        except Exception as exc:  # keep sweeping; log the failure
            failures += 1
            print(f"[ERROR] config #{idx} {config.get('tag', '')}: {type(exc).__name__}: {exc}", flush=True)
            import traceback

            traceback.print_exc()
            err_dir = out_root / "_errors"
            err_dir.mkdir(parents=True, exist_ok=True)
            with (err_dir / "errors.log").open("a", encoding="utf-8") as fh:
                fh.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} config #{idx} ===\n")
                fh.write(json.dumps(config, ensure_ascii=False, default=str) + "\n")
                traceback.print_exc(file=fh)
        print(f"[sweep] {idx + 1}/{len(configs)} done in {time.time() - t0:.1f}s (failures={failures})", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    try:
        from summarize_v4 import write_summary

        write_summary(out_root)
    except Exception as exc:
        print(f"[warn] summary failed: {exc}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

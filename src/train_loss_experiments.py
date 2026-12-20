#!/usr/bin/env python3
"""Loss-function comparison on the current best model (proj_1dcnn).

Variants
--------
* bce              : ordinary BCEWithLogitsLoss (baseline)
* label_smoothing  : BCE with soft targets y' = y*(1-eps) + eps/2, eps=0.1
* class_weight     : BCE with per-label pos_weight = clip((neg/pos)^power, 1, cap)
                     computed on each fold's fit rows only (default power=0.5, cap=150)
* both             : label smoothing + class weighting

For every variant, early stopping and the reported OOF loss remain the
unweighted 206-column column-wise BCE (official metric); only the training
criterion changes. Runs are 5-fold on drug_group / D+ / E and seeds 42/43/44.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import common
import extra_preprocessing as ep
import models
import train_split_sweep as base

ROOT = Path(__file__).resolve().parents[1]
N_SCORED = common.N_SCORED
SPLIT_FILES = {
    "drug_group": ROOT / "data" / "processed" / "folds_drug_group.csv",
    "Dplus": ROOT / "MoA_CV_v1_seed42(1)" / "folds_Dplus.csv",
    "E": ROOT / "MoA_CV_v1_seed42(1)" / "folds_E.csv",
}
SPLIT_ORDER = ["drug_group", "Dplus", "E"]
LOSS_ORDER = ["bce", "label_smoothing", "class_weight", "both"]


class WeightedSmoothedBCE(nn.Module):
    """BCE with optional label smoothing and per-label positive weights.

    The weight is applied to the positive-target term using the original
    binary target; the target itself may be smoothed. This keeps the meaning
    of ``both`` explicit: smoothing changes the target, class weighting changes
    the relative cost of the positive term.
    """

    def __init__(self, pos_weight: np.ndarray | None = None, smoothing: float = 0.0):
        super().__init__()
        self.smoothing = float(smoothing)
        if pos_weight is None:
            self.register_buffer("pos_weight", None)
        else:
            self.register_buffer("pos_weight", torch.as_tensor(pos_weight, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.smoothing > 0:
            target_s = target * (1.0 - self.smoothing) + 0.5 * self.smoothing
        else:
            target_s = target
        loss = F.binary_cross_entropy_with_logits(logits, target_s, reduction="none")
        if self.pos_weight is not None:
            weight = 1.0 + (self.pos_weight - 1.0) * target
            loss = loss * weight
        return loss.mean()


def make_loss(loss_name: str, pos_weight: np.ndarray | None, smoothing: float, device: torch.device):
    if loss_name == "bce":
        return None
    if loss_name == "label_smoothing":
        return WeightedSmoothedBCE(pos_weight=None, smoothing=smoothing).to(device)
    if loss_name == "class_weight":
        return WeightedSmoothedBCE(pos_weight=pos_weight, smoothing=0.0).to(device)
    if loss_name == "both":
        return WeightedSmoothedBCE(pos_weight=pos_weight, smoothing=smoothing).to(device)
    raise ValueError(loss_name)


def class_pos_weight(y_fit: np.ndarray, power: float, cap: float) -> np.ndarray:
    pos = y_fit.sum(axis=0).astype(np.float64)
    n = y_fit.shape[0]
    neg = n - pos
    w = np.ones_like(pos)
    mask = pos > 0
    w[mask] = np.clip((neg[mask] / pos[mask]) ** power, 1.0, cap)
    return w.astype(np.float32)


def run_one(
    model_name: str,
    loss_name: str,
    split: str,
    seed: int,
    data: dict,
    device: torch.device,
    out_base: Path,
    rounds: list[int],
    epochs_override: int | None,
    patience_override: int | None,
    smoothing: float,
    weight_power: float,
    weight_cap: float,
) -> dict:
    folds = data["folds"]
    y = data["y"]
    y_keep = base.dominant_keep_mask(folds, y)
    n_trt = len(y)
    cfg = base.existing_config(model_name, epochs_override, patience_override)
    out_dir = out_base / split / loss_name / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = base.Logger(out_dir / "run.log")
    log(f"model={model_name} loss={loss_name} split={split} seed={seed} rounds={rounds}")

    oof = np.full((n_trt, N_SCORED), np.nan, dtype=np.float32)
    oof_mask = np.zeros(n_trt, dtype=bool)
    fold_rows: list[dict] = []
    n_params: int | None = None
    total_train = 0.0
    t0 = time.time()

    for k in rounds:
        role = folds[f"round_{k}"].to_numpy()
        fit_mask = role == "fit"
        int_mask = role == "internal_val"
        out_mask = role == "outer_val"
        if not (fit_mask.any() and int_mask.any() and out_mask.any()):
            raise ValueError(f"{split} round_{k} has empty role")

        g_std, c_std, _g_test, _c_test = ep.standardize_fold(
            data["g_train"], data["c_train"], data["g_test"], data["c_test"], fit_mask
        )
        X_all = np.hstack([g_std, c_std, data["cond_train"]]).astype(np.float32)

        pos_w = None
        if loss_name in ("class_weight", "both"):
            pos_w = class_pos_weight(y[fit_mask], weight_power, weight_cap)
        loss_fn = make_loss(loss_name, pos_w, smoothing, device)

        common.set_seed(seed)
        model = models.build_model(model_name, X_all.shape[1], N_SCORED, cfg)
        model = model.to(device)
        if n_params is None:
            n_params = int(sum(p.numel() for p in model.parameters()))

        t_train = time.time()
        model, hist, best_int, epochs_run = common.train_model(
            model,
            X_all[fit_mask], y[fit_mask],
            X_all[int_mask], y[int_mask],
            cfg, device, n_eval_cols=N_SCORED, seed=seed, loss_fn=loss_fn,
        )
        train_sec = time.time() - t_train
        total_train += train_sec
        best_epoch = int(np.argmin(hist["internal"])) + 1

        out_logits = common.predict_logits(model, torch.as_tensor(X_all[out_mask], device=device))
        out_prob = torch.sigmoid(out_logits[:, :N_SCORED]).cpu().numpy().astype(np.float32)
        if not np.isfinite(out_prob).all():
            raise ValueError("non-finite OOF probabilities")
        outer_ll = common.columnwise_logloss(y[out_mask], out_prob)
        oof[out_mask] = out_prob
        oof_mask[out_mask] = True
        fold_rows.append(
            {
                "round": k,
                "outer_logloss": float(outer_ll),
                "internal_logloss": float(best_int),
                "best_epoch": best_epoch,
                "epochs_run": int(epochs_run),
                "train_seconds": round(train_sec, 2),
                "n_fit": int(fit_mask.sum()),
                "n_outer": int(out_mask.sum()),
                "n_params": int(n_params),
            }
        )
        log(
            f"round_{k}: outer={outer_ll:.6f} internal={best_int:.6f} "
            f"best_epoch={best_epoch} epochs={epochs_run} train={train_sec:.1f}s"
        )
        del model, X_all
        if device.type == "cuda":
            torch.cuda.empty_cache()

    full = rounds == [0, 1, 2, 3, 4] and oof_mask.all()
    if full:
        oof206 = float(common.columnwise_logloss(y, oof))
        oof203 = float(common.columnwise_logloss(y[:, y_keep], oof[:, y_keep]))
    else:
        oof206 = float(common.columnwise_logloss(y[oof_mask], oof[oof_mask]))
        oof203 = float(common.columnwise_logloss(y[oof_mask][:, y_keep], oof[oof_mask][:, y_keep]))
    fold_losses = [r["outer_logloss"] for r in fold_rows]
    total_sec = time.time() - t0
    pd.DataFrame(fold_rows).to_csv(out_dir / "fold_metrics.csv", index=False)
    np.save(out_dir / "oof.npy", oof)
    np.save(out_dir / "oof_sig_id.npy", np.asarray(data["train_sig_id"], dtype=str))
    metrics = {
        "model": model_name,
        "loss": loss_name,
        "split": split,
        "seed": seed,
        "rounds": rounds,
        "n_params": int(n_params or 0),
        "oof_logloss": oof206,
        "oof_logloss_excl_dominant": oof203,
        "fold_mean": float(np.mean(fold_losses)),
        "fold_std": float(np.std(fold_losses)),
        "fold_logloss": fold_losses,
        "total_train_seconds": round(total_train, 2),
        "total_seconds": round(total_sec, 2),
        "smoothing": smoothing if loss_name in ("label_smoothing", "both") else 0.0,
        "weight_power": weight_power if loss_name in ("class_weight", "both") else 0.0,
        "weight_cap": weight_cap if loss_name in ("class_weight", "both") else 0.0,
        "train_config": {
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "dropout": cfg.dropout,
            "proj_channels": cfg.proj_channels,
            "proj_length": cfg.proj_length,
            "epochs": cfg.epochs,
            "patience": cfg.patience,
            "batch_size": cfg.batch_size,
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"DONE loss={loss_name} split={split} seed={seed} OOF={oof206:.6f} OOF203={oof203:.6f}")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Loss-function comparison on proj_1dcnn")
    parser.add_argument("--model", default="proj_1dcnn")
    parser.add_argument("--losses", default="bce,label_smoothing,class_weight,both")
    parser.add_argument("--splits", default="drug_group,Dplus,E")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--rounds", default="0,1,2,3,4")
    parser.add_argument("--out-dir", default="results/loss_experiments")
    parser.add_argument("--smoothing", type=float, default=0.1)
    parser.add_argument("--weight-power", type=float, default=0.5)
    parser.add_argument("--weight-cap", type=float, default=150.0)
    parser.add_argument("--epochs-override", type=int, default=None)
    parser.add_argument("--patience-override", type=int, default=None)
    args = parser.parse_args(argv)

    args.rounds = sorted(set(int(x.strip()) for x in args.rounds.split(",") if x.strip()))
    losses = [x.strip() for x in args.losses.split(",") if x.strip()]
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if any(x not in LOSS_ORDER for x in losses):
        raise ValueError(f"unknown losses: {losses}")
    if any(x not in SPLIT_FILES for x in splits):
        raise ValueError(f"unknown splits: {splits}")
    if args.model not in ("lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn"):
        raise ValueError("model must be one of lr/mlp/res_mlp/proj_1dcnn/direct_1dcnn")

    out_base = Path(args.out_dir)
    if not out_base.is_absolute():
        out_base = ROOT / out_base
    out_base.mkdir(parents=True, exist_ok=True)
    device = base.get_device()

    rows: list[dict] = []
    for split in splits:
        data = ep.load_extra_data(folds_file=SPLIT_FILES[split])
        for loss_name in losses:
            for seed in seeds:
                metrics = run_one(
                    args.model, loss_name, split, seed, data, device, out_base,
                    args.rounds, args.epochs_override, args.patience_override,
                    args.smoothing, args.weight_power, args.weight_cap,
                )
                rows.append(
                    {
                        "model": args.model,
                        "loss": loss_name,
                        "split": split,
                        "seed": seed,
                        "oof_logloss_206": metrics["oof_logloss"],
                        "oof_logloss_203_excl_dominant": metrics["oof_logloss_excl_dominant"],
                        "fold_mean": metrics["fold_mean"],
                        "fold_std": metrics["fold_std"],
                        "n_params": metrics["n_params"],
                        "total_seconds": metrics["total_seconds"],
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(out_base / "summary.csv", index=False)

    full = args.rounds == [0, 1, 2, 3, 4]
    if full and len(seeds) > 1:
        agg = (
            df.groupby(["split", "loss"])
            .agg(
                oof206_mean=("oof_logloss_206", "mean"),
                oof206_std=("oof_logloss_206", "std"),
                oof203_mean=("oof_logloss_203_excl_dominant", "mean"),
                oof203_std=("oof_logloss_203_excl_dominant", "std"),
                n=("seed", "nunique"),
            )
            .reset_index()
        )
        agg.to_csv(out_base / "summary_mean.csv", index=False)
        for split in splits:
            sub = agg[agg["split"] == split].copy()
            base_val = float(sub.loc[sub["loss"] == "bce", "oof206_mean"].iloc[0])
            sub["delta_vs_bce_206"] = sub["oof206_mean"] - base_val
            sub = sub.sort_values("oof206_mean")
            print(f"\n=== {split}（{len(seeds)} seeds，206 列均值） ===")
            print(sub.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    else:
        print(df.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

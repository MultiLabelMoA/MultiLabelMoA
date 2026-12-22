#!/usr/bin/env python3
"""Final base-model handoff version.

Combines the three ingredients requested for the final handoff version:

1. HPO best / recommended hyper-parameters for every model;
2. the best feature configuration from the ablation study: ``base_pca_stats``
   (953 dimensions = g- 772 + c- 100 + cond 4 + PCA 50+15 + row stats 12);
3. label smoothing ``eps = 0.001`` in the training criterion (early stopping,
   OOF and test metrics still use the unweighted hard-label 206-column BCE).

All runs use the original three-role protocol on ``folds_drug_group``:
fit 3 folds / internal_val 1 fold (early stop) / outer_val 1 fold (score).

For the two specialized CNNs the 953 columns are re-ordered as
``[g, c, pca_g, pca_c, stats, cond]`` so the g/c branches still receive the
raw standardized features and the extra 81 columns (PCA + stats + cond) are
concatenated at the classification head.  The 5 existing models receive the
standard ``base_pca_stats`` order ``[g, c, cond, pca_g, pca_c, stats]``.

Outputs
-------
results/final_handoff/<model>/...
results/final_handoff/summary.csv, pivot_206.csv, pivot_203.csv
handoff/base_models/  (OOF/test arrays, manifest, README, summary)

Examples
--------
Full run (all 7 models, drug_group, best configs, smoothing=0.001):
    python src/train_final_handoff.py --models all --smoothing 0.001 \
        --out-dir results/final_handoff --handoff-dir handoff/base_models

Smoke test:
    python src/train_final_handoff.py --models proj_1dcnn --rounds 0 \
        --epochs-override 2 --patience-override 1 \
        --out-dir results/final_handoff_quick
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common
import extra_preprocessing as ep
import models
import train_split_sweep as base
from extra_models import ClusteredBranch1DCNN, DeepInsight2DCNN, count_parameters
from muon import build_muon_optimizer
from train_loss_experiments import WeightedSmoothedBCE

ROOT = Path(__file__).resolve().parents[1]
N_SCORED = common.N_SCORED
FEATURE_CONFIG = "base_pca_stats"
N_FEATURES = 953
ALL_MODELS = base.ALL_MODELS
EXISTING_MODELS = base.EXISTING_MODELS
SPLIT_LABELS = {"drug_group": "drug_group"}

# HPO best configs (drug_group).  "recommended" keeps res_mlp at its baseline
# because the lr=1e-4 gain did not transfer to D+/E; "best" uses lr=1e-4.
# Architecture-only overrides (not fields of TrainConfig) are kept separately.
CONFIG_SETS = {
    "best": {
        "lr": {"lr": 0.03},
        "mlp": {"hidden": 256},
        "res_mlp": {"lr": 1e-4},
        "proj_1dcnn": {},
        "direct_1dcnn": {"dropout": 0.1},
        "clustered_branch_1dcnn": {"dropout": 0.1},
        "deepinsight_2dcnn": {},
    },
    "recommended": {
        "lr": {"lr": 0.03},
        "mlp": {"hidden": 256},
        "res_mlp": {},
        "proj_1dcnn": {},
        "direct_1dcnn": {"dropout": 0.1},
        "clustered_branch_1dcnn": {"dropout": 0.1},
        "deepinsight_2dcnn": {},
    },
    "baseline": {
        "lr": {},
        "mlp": {},
        "res_mlp": {},
        "proj_1dcnn": {},
        "direct_1dcnn": {},
        "clustered_branch_1dcnn": {},
        "deepinsight_2dcnn": {},
    },
    # Final selection: HPO best for lr/mlp/direct/deep; baseline for
    # res_mlp/clustered (verified better under 953d + smoothing=0.001);
    # proj_1dcnn baseline (already HPO best).
    "final": {
        "lr": {"lr": 0.03},
        "mlp": {"hidden": 256},
        "res_mlp": {},
        "proj_1dcnn": {},
        "direct_1dcnn": {"dropout": 0.1},
        "clustered_branch_1dcnn": {},
        "deepinsight_2dcnn": {},
    },
}
ARCH_OVERRIDES = {
    "best": {"clustered_branch_1dcnn": {"kernel_size": 5}, "deepinsight_2dcnn": {"kernel_size": 5}},
    "recommended": {"clustered_branch_1dcnn": {"kernel_size": 5}, "deepinsight_2dcnn": {"kernel_size": 5}},
    "baseline": {"clustered_branch_1dcnn": {"kernel_size": 5}, "deepinsight_2dcnn": {"kernel_size": 3}},
    "final": {"clustered_branch_1dcnn": {"kernel_size": 5}, "deepinsight_2dcnn": {"kernel_size": 5}},
}


def build_cfg(model: str, config_set: str, epochs_override=None, patience_override=None) -> common.TrainConfig:
    """Build TrainConfig from the locked baseline + HPO overrides."""
    overrides = dict(CONFIG_SETS[config_set][model])
    params: dict = {"batch_size": 512, "scheduler": "plateau", "weight_decay": 1e-4}
    if model == "lr":
        params.update(lr=1e-2, weight_decay=1e-2, epochs=150, patience=25)
    elif model == "mlp":
        params.update(lr=1e-3, dropout=0.2, hidden=512, epochs=80, patience=10)
    elif model == "res_mlp":
        params.update(lr=5e-4, dropout=0.2, hidden=1024, epochs=80, patience=10)
    elif model == "proj_1dcnn":
        params.update(lr=1e-3, dropout=0.2, proj_channels=64, proj_length=16, epochs=80, patience=10)
    elif model == "direct_1dcnn":
        params.update(lr=1e-3, dropout=0.3, epochs=80, patience=10)
    elif model == "clustered_branch_1dcnn":
        params.update(lr=1e-3, dropout=0.2, epochs=80, patience=10)
    elif model == "deepinsight_2dcnn":
        params.update(lr=1e-3, dropout=0.2, epochs=80, patience=10)
    else:
        raise ValueError(model)
    params.update(overrides)
    if epochs_override is not None:
        params["epochs"] = int(epochs_override)
    if patience_override is not None:
        params["patience"] = int(patience_override)
    return common.TrainConfig(**params)


def load_components(features_dir: Path, round_id: int, split: str) -> dict[str, np.ndarray]:
    """Read cached feature components for one round from a custom directory."""
    path = Path(features_dir) / f"round_{round_id}_{split}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing feature cache {path}")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def build_feature_matrices(comps: dict, model: str) -> np.ndarray:
    """Return the 953-dim feature matrix for one fold and one model.

    Existing models use the standard base_pca_stats order
    [g, c, cond, pca_g, pca_c, stats].  The two specialized CNNs use
    [g, c, pca_g, pca_c, stats, cond] so their branches see g/c first and the
    remaining 81 columns go to the head.
    """
    if model in EXISTING_MODELS:
        return common.assemble(comps, FEATURE_CONFIG)
    parts = [comps["g"], comps["c"], comps["pca_g"], comps["pca_c"], comps["stats"], comps["cond"]]
    return np.concatenate(parts, axis=1).astype(np.float32, copy=False)


def _sha256_16(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def run_model(
    model_name: str,
    data: dict,
    out_base: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    folds = data["folds"]
    y = data["y"]
    y_keep = base.dominant_keep_mask(folds, y)
    n_trt = len(y)
    n_test = len(data["test_sig_id"])
    model_out = out_base / model_name
    model_out.mkdir(parents=True, exist_ok=True)
    log = base.Logger(model_out / "run.log")
    cfg = build_cfg(model_name, args.config_set, args.epochs_override, args.patience_override)
    if getattr(args, "weight_decay", None) is not None:
        cfg.weight_decay = float(args.weight_decay)
    muon_lr = float(args.muon_lr_map.get(model_name, args.muon_lr)) if getattr(args, "muon_lr_map", None) else args.muon_lr
    log(
        f"final-handoff model={model_name} protocol={args.protocol} optimizer={args.optimizer} "
        f"config_set={args.config_set} feature_config={FEATURE_CONFIG} "
        f"n_features={N_FEATURES} smoothing={args.smoothing} seed={args.seed} "
        f"lr={cfg.lr} wd={cfg.weight_decay} dropout={cfg.dropout} epochs={cfg.epochs} patience={cfg.patience}"
        + (f" muon_lr={muon_lr} adam_lr={args.adam_lr}" if args.optimizer == "muon" else "")
    )

    oof = np.full((n_trt, N_SCORED), np.nan, dtype=np.float32)
    oof_mask = np.zeros(n_trt, dtype=bool)
    test_folds: dict[int, np.ndarray] = {}
    fold_rows: list[dict] = []
    histories: dict[int, dict] = {}
    n_params: int | None = None
    total_train = total_infer = 0.0
    t0 = time.time()

    for k in args.rounds:
        role = folds[f"round_{k}"].to_numpy()
        if args.protocol == "three":
            fit_mask = role == "fit"
            int_mask = role == "internal_val"
            out_mask = role == "outer_val"
        else:
            # 4+1: the held-out fold is used for both early stopping and scoring.
            out_mask = folds["outer_fold"].to_numpy() == k
            fit_mask = ~out_mask
            int_mask = out_mask
        if not (fit_mask.any() and int_mask.any() and out_mask.any()):
            raise ValueError(f"round_{k} has empty role")

        tr_comps = load_components(args.features_dir, k, "trt")
        te_comps = load_components(args.features_dir, k, "test")
        X_all = build_feature_matrices(tr_comps, model_name)
        X_test = build_feature_matrices(te_comps, model_name)
        if X_all.shape != (n_trt, N_FEATURES) or X_test.shape != (n_test, N_FEATURES):
            raise ValueError(f"unexpected feature shape: {X_all.shape} / {X_test.shape}")

        # Specialized CNNs still fit their fold-specific preprocessing on fit rows.
        if model_name == "clustered_branch_1dcnn":
            _, _, g_order = ep.correlation_cluster_order(tr_comps["g"][fit_mask])
            _, _, c_order = ep.correlation_cluster_order(tr_comps["c"][fit_mask])
            model_kwargs = dict(
                n_g=772, n_c=100, n_cond=81, n_out=N_SCORED,
                g_channels=(32, 64, 128), c_channels=(16, 32),
                kernel_size=5, dropout=cfg.dropout, head_hidden=256,
                g_order=g_order, c_order=c_order,
            )
            model_config = {
                "architecture": model_name, "n_g": 772, "n_c": 100, "n_cond": 81,
                "g_channels": [32, 64, 128], "c_channels": [16, 32],
                "kernel_size": 5, "dropout": cfg.dropout, "head_hidden": 256,
                "extra_81": "pca_g(50)+pca_c(15)+stats(12)+cond(4)",
            }
            common.set_seed(args.seed)
            model = ClusteredBranch1DCNN(**model_kwargs)
        elif model_name == "deepinsight_2dcnn":
            mapping = ep.deepinsight_mapping(
                tr_comps["g"][fit_mask], tr_comps["c"][fit_mask],
                pca_components=50, embed_method="tsne", tsne_metric="cosine",
                perplexity=30.0, img_size=32, seed=args.seed,
            )
            deep_kernel = int(ARCH_OVERRIDES[args.config_set]["deepinsight_2dcnn"]["kernel_size"])
            model_kwargs = dict(
                n_features=872, n_cond=81, n_out=N_SCORED, img_size=32,
                channels=(32, 64, 128, 128),
                kernel_size=deep_kernel,
                dropout=cfg.dropout, head_hidden=256, pixel_agg=mapping["agg"],
            )
            model_config = {
                "architecture": model_name, "n_features": 872, "n_cond": 81,
                "channels": [32, 64, 128, 128],
                "kernel_size": deep_kernel,
                "dropout": cfg.dropout, "head_hidden": 256, "img_size": 32,
                "pca_components": 50, "embed_method": "tsne",
                "tsne_metric": "cosine", "perplexity": 30.0,
                "extra_81": "pca_g(50)+pca_c(15)+stats(12)+cond(4)",
            }
            common.set_seed(args.seed)
            model = DeepInsight2DCNN(**model_kwargs)
        else:
            model_config = {"architecture": model_name, "n_features": N_FEATURES}
            common.set_seed(args.seed)
            model = models.build_model(model_name, N_FEATURES, N_SCORED, cfg)
        model = model.to(device)
        n_params = count_parameters(model)

        loss_fn = WeightedSmoothedBCE(pos_weight=None, smoothing=args.smoothing).to(device)
        optimizer = None
        if args.optimizer == "muon":
            optimizer = build_muon_optimizer(
                model,
                muon_lr=muon_lr,
                adam_lr=args.adam_lr,
                weight_decay=cfg.weight_decay,
                momentum=args.momentum,
                nesterov=args.nesterov,
                ns_steps=args.ns_steps,
                scope=args.muon_scope,
            )
        t_train = time.time()
        model, hist, best_int, epochs_run = common.train_model(
            model,
            X_all[fit_mask], y[fit_mask],
            X_all[int_mask], y[int_mask],
            cfg, device, n_eval_cols=N_SCORED, seed=args.seed,
            loss_fn=loss_fn, optimizer=optimizer,
        )
        train_sec = time.time() - t_train
        total_train += train_sec
        best_epoch = int(np.argmin(hist["internal"])) + 1

        t_infer = time.time()
        out_logits = common.predict_logits(model, torch.as_tensor(X_all[out_mask], device=device))
        out_prob = torch.sigmoid(out_logits[:, :N_SCORED]).cpu().numpy().astype(np.float32)
        test_logits = common.predict_logits(model, torch.as_tensor(X_test, device=device))
        test_prob = torch.sigmoid(test_logits[:, :N_SCORED]).cpu().numpy().astype(np.float32)
        test_prob[~data["test_is_trt"]] = 0.0
        infer_sec = time.time() - t_infer
        total_infer += infer_sec
        if not np.isfinite(out_prob).all() or not np.isfinite(test_prob).all():
            raise ValueError(f"{model_name} round {k}: NaN/inf prediction")

        out_ll = common.columnwise_logloss(y[out_mask], out_prob)
        oof[out_mask] = out_prob
        oof_mask[out_mask] = True
        test_folds[k] = test_prob
        np.save(model_out / f"test_fold_{k}.npy", test_prob)
        torch.save(
            {
                "model": model_name,
                "protocol": args.protocol,
                "optimizer": args.optimizer,
                "feature_config": FEATURE_CONFIG,
                "n_features": N_FEATURES,
                "smoothing": args.smoothing,
                "config_set": args.config_set,
                "round": k,
                "seed": args.seed,
                "state_dict": model.state_dict(),
                "model_config": model_config,
                "train_config": asdict(cfg),
                "muon": {
                    "muon_lr": muon_lr, "adam_lr": args.adam_lr,
                    "momentum": args.momentum, "nesterov": args.nesterov,
                    "ns_steps": args.ns_steps, "scope": args.muon_scope,
                } if args.optimizer == "muon" else None,
            },
            model_out / f"fold_{k}_best.pt",
        )
        histories[k] = {
            "train": hist["train"],
            "internal": hist["internal"],
            "best_epoch": best_epoch,
            "best_eval": float(best_int),
            "epochs_run": int(epochs_run),
        }
        (model_out / f"history_fold_{k}.json").write_text(
            json.dumps(histories[k], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        fold_rows.append(
            {
                "round": k,
                "val_logloss": float(out_ll),
                "internal_logloss": float(best_int),
                "best_epoch": best_epoch,
                "epochs_run": int(epochs_run),
                "train_seconds": round(train_sec, 2),
                "infer_seconds": round(infer_sec, 2),
                "n_fit": int(fit_mask.sum()),
                "n_internal": int(int_mask.sum()),
                "n_outer": int(out_mask.sum()),
                "n_params": int(n_params),
            }
        )
        log(
            f"round_{k}: val={out_ll:.6f} internal={best_int:.6f} "
            f"best_epoch={best_epoch} epochs={epochs_run} "
            f"train={train_sec:.1f}s infer={infer_sec:.1f}s"
        )
        del model, X_all, X_test, loss_fn
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pd.DataFrame(fold_rows).to_csv(model_out / "fold_metrics.csv", index=False)

    full = args.rounds == [0, 1, 2, 3, 4]
    if not (full and oof_mask.all()):
        metrics = {
            "model": model_name,
            "protocol": args.protocol,
            "optimizer": args.optimizer,
            "feature_config": FEATURE_CONFIG,
            "n_features": N_FEATURES,
            "smoothing": args.smoothing,
            "config_set": args.config_set,
            "seed": args.seed,
            "partial": True,
            "rounds": args.rounds,
            "n_params": int(n_params or 0),
            "total_seconds": round(time.time() - t0, 2),
            "fold_metrics": fold_rows,
        }
        (model_out / "partial_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log(f"PARTIAL {model_name}: rounds={args.rounds}")
        return metrics

    oof206 = float(common.columnwise_logloss(y, oof))
    oof203 = float(common.columnwise_logloss(y[:, y_keep], oof[:, y_keep]))
    test_mean = np.mean([test_folds[k] for k in range(5)], axis=0).astype(np.float32)
    test_mean[~data["test_is_trt"]] = 0.0
    if not np.isfinite(oof).all() or not np.isfinite(test_mean).all():
        raise ValueError("final OOF/test contains NaN/inf")
    if not (test_mean[~data["test_is_trt"]] == 0).all():
        raise ValueError("test ctl_vehicle rows are not zero")
    np.save(model_out / "oof.npy", oof)
    np.save(model_out / "oof_sig_id.npy", np.asarray(data["train_sig_id"], dtype=str))
    np.save(model_out / "test_mean.npy", test_mean)
    np.save(model_out / "test_sig_id.npy", np.asarray(data["test_sig_id"], dtype=str))
    np.save(model_out / "test_is_trt.npy", data["test_is_trt"])
    pd.DataFrame(
        {"label": data["label_names"], "oof_logloss": base.per_label_logloss(y, oof)}
    ).to_csv(model_out / "label_metrics.csv", index=False)
    fold_losses = [r["val_logloss"] for r in fold_rows]
    metrics = {
        "model": model_name,
        "protocol": args.protocol,
        "optimizer": args.optimizer,
        "feature_config": FEATURE_CONFIG,
        "n_features": N_FEATURES,
        "smoothing": args.smoothing,
        "config_set": args.config_set,
        "seed": args.seed,
        "rounds": args.rounds,
        "n_params": int(n_params or 0),
        "oof_logloss": oof206,
        "oof_logloss_excl_dominant": oof203,
        "fold_mean": float(np.mean(fold_losses)),
        "fold_std": float(np.std(fold_losses)),
        "fold_logloss": fold_losses,
        "total_train_seconds": round(total_train, 2),
        "total_infer_seconds": round(total_infer, 2),
        "total_seconds": round(time.time() - t0, 2),
        "model_config": model_config,
        "train_config": asdict(cfg),
        "muon": {
            "muon_lr": muon_lr, "adam_lr": args.adam_lr,
            "momentum": args.momentum, "nesterov": args.nesterov,
            "ns_steps": args.ns_steps, "scope": args.muon_scope,
        } if args.optimizer == "muon" else None,
        "n_fit_per_fold": [r["n_fit"] for r in fold_rows],
        "n_outer_per_fold": [r["n_outer"] for r in fold_rows],
    }
    (model_out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    base.plot_histories(
        model_out / "training_curves.png", histories,
        f"{model_name} · final handoff · {args.protocol} · {args.optimizer} · 953d · smoothing={args.smoothing}",
    )
    log(
        f"DONE {model_name}: OOF={oof206:.6f} OOF203={oof203:.6f} "
        f"fold={np.mean(fold_losses):.6f}±{np.std(fold_losses):.6f} "
        f"n_params={n_params:,} total={time.time() - t0:.1f}s"
    )
    return metrics


def write_summary(out_base: Path, models: list[str], data: dict, eval_split: str = "drug_group") -> pd.DataFrame | None:
    y = data["y"]
    keep = base.dominant_keep_mask(data["folds"], y)
    rows = []
    for m in models:
        d = out_base / m
        if not (d / "metrics.json").is_file():
            continue
        metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        oof = np.load(d / "oof.npy")
        rows.append(
            {
                "model": m,
                "display_name": base.MODEL_DISPLAY[m],
                "protocol": metrics.get("protocol", "three"),
                "optimizer": metrics.get("optimizer", "adamw"),
                "feature_config": FEATURE_CONFIG,
                "n_features": N_FEATURES,
                "smoothing": metrics["smoothing"],
                "config_set": metrics["config_set"],
                "oof_logloss_206": float(common.columnwise_logloss(y, oof)),
                "oof_logloss_203_excl_dominant": float(common.columnwise_logloss(y[:, keep], oof[:, keep])),
                "fold_mean": metrics["fold_mean"],
                "fold_std": metrics["fold_std"],
                "n_params": metrics["n_params"],
                "total_seconds": metrics["total_seconds"],
            }
        )
    if len(rows) != len(models):
        print(f"[info] summary not written: {len(rows)}/{len(models)} models complete")
        return None
    df = pd.DataFrame(rows)
    df.to_csv(out_base / "summary.csv", index=False)

    # Compare against the matching AdamW baseline (3-role or 4+1).
    protocol = str(df["protocol"].iloc[0])
    if protocol == "valtest":
        old = pd.read_csv(ROOT / "results" / "valtest_sweep" / "oof_losses_valtest.csv")
        old = old[["model", "split", "oof_logloss_206", "oof_logloss_203_excl_dominant"]]
        old = old[old["split"] == eval_split]
    else:
        old = pd.read_csv(ROOT / "results" / "split_sweep" / "oof_losses_21.csv")
        old = old[old["split"] == eval_split][["model", "oof_logloss_206", "oof_logloss_203_excl_dominant"]]
    old = old.rename(columns={"oof_logloss_206": "base_oof206", "oof_logloss_203_excl_dominant": "base_oof203"})
    merged = df.merge(old, on="model", how="left")
    merged["delta_vs_base_206"] = merged["oof_logloss_206"] - merged["base_oof206"]
    merged["delta_vs_base_203"] = merged["oof_logloss_203_excl_dominant"] - merged["base_oof203"]
    merged.to_csv(out_base / "final_vs_base.csv", index=False)

    for col, tag in (("oof_logloss_206", "206"), ("oof_logloss_203_excl_dominant", "203")):
        pivot = df.pivot(index="model", columns="feature_config", values=col)
        pivot.to_csv(out_base / f"pivot_{tag}.csv")

    print(f"\n=== final handoff ({protocol}, {eval_split}) vs matching AdamW baseline ===")
    print(
        merged[
            ["model", "base_oof206", "oof_logloss_206", "delta_vs_base_206",
             "base_oof203", "oof_logloss_203_excl_dominant", "delta_vs_base_203"]
        ].sort_values("oof_logloss_206").to_string(index=False, float_format=lambda v: f"{v:.6f}")
    )
    print(
        "\nmean: base %.6f -> final %.6f (Δ %+.6f); 203: base %.6f -> final %.6f (Δ %+.6f)"
        % (
            merged["base_oof206"].mean(), merged["oof_logloss_206"].mean(),
            merged["delta_vs_base_206"].mean(),
            merged["base_oof203"].mean(), merged["oof_logloss_203_excl_dominant"].mean(),
            merged["delta_vs_base_203"].mean(),
        )
    )
    return merged


def export_handoff(out_base: Path, handoff_dir: Path, models: list[str], merged: pd.DataFrame, data: dict) -> None:
    handoff_dir.mkdir(parents=True, exist_ok=True)
    oofs = []
    tests = []
    for m in models:
        d = out_base / m
        oof = np.load(d / "oof.npy")
        test = np.load(d / "test_mean.npy")
        oofs.append(oof)
        tests.append(test)
        np.save(handoff_dir / f"oof_{m}.npy", oof)
        np.save(handoff_dir / f"test_{m}.npy", test)
        # copy per-model metrics/fold metrics for traceability
        (handoff_dir / f"metrics_{m}.json").write_text(
            (d / "metrics.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
    np.save(handoff_dir / "oof_stack.npy", np.stack(oofs, axis=0).astype(np.float32))
    np.save(handoff_dir / "test_stack.npy", np.stack(tests, axis=0).astype(np.float32))
    np.save(handoff_dir / "oof_sig_id.npy", np.asarray(data["train_sig_id"], dtype=str))
    np.save(handoff_dir / "test_sig_id.npy", np.asarray(data["test_sig_id"], dtype=str))
    np.save(handoff_dir / "test_is_trt.npy", data["test_is_trt"])
    pd.concat(
        [pd.read_csv(out_base / m / "fold_metrics.csv").assign(model=m) for m in models],
        ignore_index=True,
    ).to_csv(handoff_dir / "fold_metrics.csv", index=False)
    merged.to_csv(handoff_dir / "summary.csv", index=False)

    configs = {}
    for m in models:
        metrics = json.loads((out_base / m / "metrics.json").read_text(encoding="utf-8"))
        configs[m] = {
            "protocol": metrics.get("protocol", "three"),
            "optimizer": metrics.get("optimizer", "adamw"),
            "train_config": metrics["train_config"],
            "model_config": metrics["model_config"],
            "n_features": N_FEATURES,
            "feature_config": FEATURE_CONFIG,
            "smoothing": metrics["smoothing"],
            "config_set": metrics["config_set"],
            "muon": metrics.get("muon"),
        }
    (handoff_dir / "configs.json").write_text(
        json.dumps(configs, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- weights + feature transformers + feature manifest ----
    for m in models:
        wdst = handoff_dir / "weights" / m
        wdst.mkdir(parents=True, exist_ok=True)
        for p in sorted((out_base / m).glob("fold_*_best.pt")):
            shutil.copy2(p, wdst / p.name)
    tsrc = ROOT / "results" / "transformers"
    if tsrc.is_dir():
        tdst = handoff_dir / "transformers"
        tdst.mkdir(parents=True, exist_ok=True)
        for p in sorted(tsrc.glob("fold_*_transformers.pkl")):
            shutil.copy2(p, tdst / p.name)
    fcfg = ROOT / "results" / "feature_configs.json"
    if fcfg.is_file():
        shutil.copy2(fcfg, handoff_dir / "feature_configs.json")

    # ---- best_config.json: selected config + selection evidence ----
    cfg_check = None
    cfg_check_path = out_base / "config_check.csv"
    if cfg_check_path.is_file():
        cfg_check = pd.read_csv(cfg_check_path).set_index("model")
    protocol = str(merged["protocol"].iloc[0]) if "protocol" in merged.columns else "three"
    protocol_label = (
        "valtest_4train_1val_test (fit 4 folds / val+test 1 fold)"
        if protocol == "valtest"
        else "three_role (fit 3 / internal_val 1 / outer_val 1)"
    )
    best_config: dict = {
        "version": "final-base-handoff-v1",
        "protocol": protocol_label,
        "folds": "data/processed/folds_drug_group.csv",
        "feature_config": FEATURE_CONFIG,
        "n_features": N_FEATURES,
        "feature_order": {
            "existing_models": ["g", "c", "cond", "pca_g", "pca_c", "stats"],
            "specialized_cnns": ["g", "c", "pca_g", "pca_c", "stats", "cond"],
        },
        "label_smoothing": float(merged["smoothing"].iloc[0]),
        "seed": 42,
        "selection_rule": "under 953d + smoothing=0.001, run baseline vs HPO best 5-fold; choose lower 206 OOF (mlp keeps HPO hidden=256 because 206 gap 2.2e-5 is noise and 203 is better)",
        "models": {},
    }
    for m in models:
        entry = {
            "selected": "final",
            "config_set": configs[m].get("config_set", "final"),
            "optimizer": configs[m].get("optimizer", "adamw"),
            "train_config": configs[m]["train_config"],
            "model_config": configs[m]["model_config"],
            "muon": configs[m].get("muon"),
            "weights": f"weights/{m}/fold_{{0..4}}_best.pt",
            "transformers": "transformers/fold_{0..4}_transformers.pkl",
        }
        if cfg_check is not None and m in cfg_check.index:
            r = cfg_check.loc[m]
            entry.update(
                {
                    "selected": "baseline" if str(r["selected"]) == "baseline" else "hpo_best",
                    "baseline_206": float(r["baseline_206"]),
                    "baseline_203": float(r["baseline_203"]),
                    "hpo_best_206": float(r["hpo_best_206"]),
                    "hpo_best_203": float(r["hpo_best_203"]),
                    "selected_206": float(r["selected_206"]),
                    "selected_203": float(r["selected_203"]),
                }
            )
        best_config["models"][m] = entry
    (handoff_dir / "best_config.json").write_text(
        json.dumps(best_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- recursive manifest (includes weights/transformers) ----
    files = {}
    for p in sorted(handoff_dir.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        rel = p.relative_to(handoff_dir).as_posix()
        if rel.startswith("predictions/"):
            continue  # local inference outputs; not part of the committed package
        files[rel] = {"bytes": p.stat().st_size, "sha256_16": _sha256_16(p)}
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": "final-base-handoff-v1",
        "protocol": protocol_label,
        "folds": "data/processed/folds_drug_group.csv",
        "feature_config": FEATURE_CONFIG,
        "n_features": N_FEATURES,
        "label_smoothing": float(merged["smoothing"].iloc[0]),
        "config_set": str(merged["config_set"].iloc[0]),
        "n_trt": int(len(data["train_sig_id"])),
        "n_test": int(len(data["test_sig_id"])),
        "n_test_trt": int(data["test_is_trt"].sum()),
        "n_labels": N_SCORED,
        "models": models,
        "stack_order": models,
        "oof_stack_shape": [len(models), int(len(data["train_sig_id"])), N_SCORED],
        "test_stack_shape": [len(models), int(len(data["test_sig_id"])), N_SCORED],
        "n_weights": len(models) * 5,
        "n_transformers": 5,
        "files": files,
        "note": "test_*.npy 的 ctl_vehicle 行已置 0；OOF 行序 = folds_drug_group.csv；test 行序 = sample_submission.csv。权重为 7 模型 × 5 折；transformers 为每折 fit-only 的 StandardScaler/PCA/行统计标准化器。",
    }
    (handoff_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[handoff] exported to {handoff_dir} ({len(files)} files, manifest written)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Final base-model handoff version")
    parser.add_argument("--models", default="all")
    parser.add_argument("--rounds", default="0,1,2,3,4")
    parser.add_argument("--protocol", default="three", choices=("three", "valtest"))
    parser.add_argument("--optimizer", default="adamw", choices=("adamw", "muon"))
    parser.add_argument("--config-set", default="best", choices=sorted(CONFIG_SETS))
    parser.add_argument("--smoothing", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=None, help="Optional weight-decay override (e.g. 0 for Muon)")
    parser.add_argument("--out-dir", default="results/final_handoff")
    parser.add_argument("--handoff-dir", default="handoff/base_models")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs-override", type=int, default=None)
    parser.add_argument("--patience-override", type=int, default=None)
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--muon-lr-map", default=None)
    parser.add_argument("--adam-lr", type=float, default=1e-3)
    parser.add_argument("--momentum", type=float, default=0.95)
    parser.add_argument("--nesterov", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ns-steps", type=int, default=5)
    parser.add_argument("--muon-scope", default="all", choices=("all", "hidden"))
    parser.add_argument("--skip-handoff", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--folds-file", default="data/processed/folds_drug_group.csv")
    parser.add_argument("--features-dir", default="results/features")
    parser.add_argument("--eval-split", default="drug_group", help="Baseline split for summary comparison: drug_group / Dplus / E")
    args = parser.parse_args(argv)

    args.rounds = sorted(set(int(x.strip()) for x in args.rounds.split(",") if x.strip()))
    if any(k < 0 or k > 4 for k in args.rounds):
        raise ValueError("rounds must be in 0..4")
    raw_lr_map = args.muon_lr_map
    args.muon_lr_map = {}
    if raw_lr_map:
        for item in raw_lr_map.split(","):
            item = item.strip()
            if not item:
                continue
            key, value = item.split(":", 1)
            args.muon_lr_map[key.strip()] = float(value)
    if args.models == "all":
        model_names = ALL_MODELS
    else:
        model_names = [x.strip() for x in args.models.split(",") if x.strip()]
        unknown = set(model_names) - set(ALL_MODELS)
        if unknown:
            raise ValueError(f"unknown models: {sorted(unknown)}")
    out_base = Path(args.out_dir)
    if not out_base.is_absolute():
        out_base = ROOT / out_base
    out_base.mkdir(parents=True, exist_ok=True)
    handoff_dir = Path(args.handoff_dir)
    if not handoff_dir.is_absolute():
        handoff_dir = ROOT / handoff_dir
    folds_file = Path(args.folds_file)
    if not folds_file.is_absolute():
        folds_file = ROOT / folds_file
    features_dir = Path(args.features_dir)
    if not features_dir.is_absolute():
        features_dir = ROOT / features_dir
    args.features_dir = features_dir
    args.folds_file = folds_file

    data = ep.load_extra_data(folds_file=folds_file)
    if args.summarize_only:
        merged = write_summary(out_base, model_names, data, eval_split=args.eval_split)
        if merged is not None and not args.skip_handoff:
            export_handoff(out_base, handoff_dir, model_names, merged, data)
        return 0
    device = base.get_device()
    log = base.Logger(out_base / "sweep.log")
    log(
        f"final-handoff models={model_names} protocol={args.protocol} optimizer={args.optimizer} "
        f"config_set={args.config_set} feature_config={FEATURE_CONFIG} n_features={N_FEATURES} "
        f"smoothing={args.smoothing} rounds={args.rounds} seed={args.seed} "
        f"folds={folds_file} features={features_dir} out={out_base}"
    )
    for model_name in model_names:
        t0 = time.time()
        run_model(model_name, data, out_base, device, args)
        log(f"finished {model_name} in {time.time() - t0:.1f}s")

    merged = write_summary(out_base, model_names, data, eval_split=args.eval_split)
    if merged is not None and not args.skip_handoff and args.rounds == [0, 1, 2, 3, 4]:
        export_handoff(out_base, handoff_dir, model_names, merged, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

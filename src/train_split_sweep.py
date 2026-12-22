#!/usr/bin/env python3
"""Train all 7 models on the D+ and E splits, then report 21 OOF Log Loss values.

The 7 models are:
    lr, mlp, res_mlp, proj_1dcnn, direct_1dcnn (the "cnn"),
    clustered_branch_1dcnn, deepinsight_2dcnn.

The original ``folds_drug_group`` results already exist and are read from
``results/preds/`` and ``results/extra_models/``.  This script trains the same
7 models on ``folds_Dplus.csv`` and ``folds_E.csv`` with fold-specific
preprocessing (scaler / cluster order / DeepInsight mapping fitted on each
round's ``fit`` rows only), then writes a 7 x 3 = 21 OOF summary.

Examples
--------
Smoke test (round_0, 2 epochs, all 7 models x 2 splits):
    python src/train_split_sweep.py --splits Dplus,E --models all --rounds 0 \
        --epochs-override 2 --patience-override 1 --out-dir results/split_sweep_quick

Full run:
    python src/train_split_sweep.py --splits Dplus,E --models all \
        --out-dir results/split_sweep
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import common
import extra_preprocessing as ep
import models
from extra_models import ClusteredBranch1DCNN, DeepInsight2DCNN, count_parameters

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "MoA_CV_v1_seed42(1)"
N_SCORED = common.N_SCORED

EXISTING_MODELS = ["lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn"]
NEW_MODELS = ["clustered_branch_1dcnn", "deepinsight_2dcnn"]
ALL_MODELS = EXISTING_MODELS + NEW_MODELS
MODEL_DISPLAY = {
    "lr": "LR",
    "mlp": "MLP",
    "res_mlp": "ResMLP",
    "proj_1dcnn": "proj_1dcnn",
    "direct_1dcnn": "cnn (direct_1dcnn)",
    "clustered_branch_1dcnn": "clustered_branch_1dcnn",
    "deepinsight_2dcnn": "deepinsight_2dcnn",
}
SPLIT_FILES = {
    "Dplus": PKG / "folds_Dplus.csv",
    "E": PKG / "folds_E.csv",
}
SPLIT_LABELS = {"drug_group": "drug_group", "Dplus": "D+", "E": "E"}


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"[device] CUDA: {torch.cuda.get_device_name(0)}", flush=True)
    else:
        print("[device] CPU", flush=True)
    return device


class Logger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def existing_config(model: str, epochs_override: int | None = None, patience_override: int | None = None) -> common.TrainConfig:
    """Locked configurations from results/tables/main_models_comparison.csv.

    lr uses epochs=150/patience=25; the other four use epochs=80/patience=10.
    The batch size, scheduler, weight decay and model-specific hyperparameters
    match src/train_main.py.
    """
    base: dict = {"batch_size": 512, "scheduler": "plateau", "weight_decay": 1e-4}
    if model == "lr":
        base.update(lr=1e-2, weight_decay=1e-2, epochs=150, patience=25)
    elif model == "mlp":
        base.update(lr=1e-3, dropout=0.2, hidden=512, epochs=80, patience=10)
    elif model == "res_mlp":
        base.update(lr=5e-4, dropout=0.2, hidden=1024, epochs=80, patience=10)
    elif model == "proj_1dcnn":
        base.update(lr=1e-3, dropout=0.2, proj_channels=64, proj_length=16, epochs=80, patience=10)
    elif model == "direct_1dcnn":
        base.update(lr=1e-3, dropout=0.3, epochs=80, patience=10)
    else:
        raise ValueError(model)
    if epochs_override is not None:
        base["epochs"] = int(epochs_override)
    if patience_override is not None:
        base["patience"] = int(patience_override)
    return common.TrainConfig(**base)


def extra_config(epochs_override: int | None = None, patience_override: int | None = None) -> common.TrainConfig:
    return common.TrainConfig(
        epochs=int(epochs_override) if epochs_override is not None else 80,
        batch_size=512,
        lr=1e-3,
        weight_decay=1e-4,
        patience=int(patience_override) if patience_override is not None else 10,
        scheduler="plateau",
        dropout=0.2,
        hidden=256,
    )


def per_label_logloss(y: np.ndarray, prob: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    p = np.clip(prob.astype(np.float64), eps, 1.0 - eps)
    yy = y.astype(np.float64)
    return -(yy * np.log(p) + (1.0 - yy) * np.log(1.0 - p)).mean(axis=0)


def plot_histories(out_path: Path, histories: dict[int, dict], title: str) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for k, hist in sorted(histories.items()):
        axes[0].plot(hist["train"], alpha=0.65, lw=1.1, label=f"fold {k}")
        axes[1].plot(hist["internal"], alpha=0.65, lw=1.1, label=f"fold {k}")
    axes[0].set_title("训练损失（BCE）")
    axes[1].set_title("internal_val Log Loss（206 列）")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def dominant_keep_mask(folds: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    pos = y.sum(axis=0)
    drug = folds["drug_id"].to_numpy()
    shares = np.array(
        [
            pd.Series(y[:, j]).groupby(drug).sum().max() / max(pos[j], 1)
            for j in range(y.shape[1])
        ]
    )
    return ~((pos >= 200) & (shares >= 0.8))


def train_one_model(
    split: str,
    model_name: str,
    data: dict,
    out_base: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    folds = data["folds"]
    y = data["y"]
    n_trt = len(y)
    n_test = len(data["test_sig_id"])
    model_out = out_base / split / model_name
    fig_dir = model_out / "figures"
    prep_dir = model_out / "preprocessing" / (
        "cluster" if model_name == "clustered_branch_1dcnn" else "deepinsight"
    )
    model_out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    if model_name in NEW_MODELS:
        prep_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(model_out / "run.log")
    log(f"split={split} model={model_name} rounds={args.rounds} device={device}")

    oof = np.full((n_trt, N_SCORED), np.nan, dtype=np.float32)
    oof_mask = np.zeros(n_trt, dtype=bool)
    test_folds: dict[int, np.ndarray] = {}
    fold_rows: list[dict] = []
    histories: dict[int, dict] = {}
    n_params: int | None = None
    total_preprocess = 0.0
    total_train = 0.0
    total_infer = 0.0
    run_t0 = time.time()

    for k in args.rounds:
        role = folds[f"round_{k}"].to_numpy()
        fit_mask = role == "fit"
        int_mask = role == "internal_val"
        out_mask = role == "outer_val"
        if not (fit_mask.any() and int_mask.any() and out_mask.any()):
            raise ValueError(f"{split} round_{k} has an empty role")
        n_fit, n_int, n_out = int(fit_mask.sum()), int(int_mask.sum()), int(out_mask.sum())

        t_prep = time.time()
        g_std, c_std, g_test_std, c_test_std = ep.standardize_fold(
            data["g_train"], data["c_train"], data["g_test"], data["c_test"], fit_mask
        )
        X_all = np.hstack([g_std, c_std, data["cond_train"]]).astype(np.float32)
        X_test = np.hstack([g_test_std, c_test_std, data["cond_test"]]).astype(np.float32)

        if model_name in EXISTING_MODELS:
            cfg = existing_config(model_name, args.epochs_override, args.patience_override)
            common.set_seed(args.seed)
            model = models.build_model(model_name, X_all.shape[1], N_SCORED, cfg)
            model_config = {"architecture": model_name, "n_features": int(X_all.shape[1])}
            model_meta_extra = {}
        else:
            if model_name == "clustered_branch_1dcnn":
                g_corr, _g_dist, g_order = ep.correlation_cluster_order(g_std[fit_mask])
                c_corr, _c_dist, c_order = ep.correlation_cluster_order(c_std[fit_mask])
                ep.save_cluster_orders(prep_dir, k, g_order, c_order)
                if k == 0:
                    ep.save_cluster_heatmap(fig_dir, k, g_corr, g_order, c_corr, c_order)
                model_kwargs = dict(
                    n_g=772, n_c=100, n_cond=4, n_out=N_SCORED,
                    g_channels=(32, 64, 128), c_channels=(16, 32),
                    kernel_size=5, dropout=0.2, head_hidden=256,
                    g_order=g_order, c_order=c_order,
                )
                model_config = {
                    "architecture": model_name, "g_channels": [32, 64, 128],
                    "c_channels": [16, 32], "kernel_size": 5, "dropout": 0.2,
                    "head_hidden": 256,
                }
                model_meta_extra = {"g_order": g_order, "c_order": c_order}
            else:
                mapping = ep.deepinsight_mapping(
                    g_std[fit_mask], c_std[fit_mask],
                    pca_components=50, embed_method="tsne", tsne_metric="cosine",
                    perplexity=30.0, img_size=32, seed=args.seed,
                )
                ep.save_deepinsight_artifacts(prep_dir, k, mapping)
                if k == 0:
                    first_out = int(np.flatnonzero(out_mask)[0])
                    ep.save_deepinsight_examples(
                        fig_dir, mapping, X_all[first_out, :872],
                        str(data["train_sig_id"][first_out]), k,
                    )
                model_kwargs = dict(
                    n_features=872, n_cond=4, n_out=N_SCORED, img_size=32,
                    channels=(32, 64, 128, 128), kernel_size=3, dropout=0.2,
                    head_hidden=256, pixel_agg=mapping["agg"],
                )
                model_config = {
                    "architecture": model_name, "channels": [32, 64, 128, 128],
                    "kernel_size": 3, "dropout": 0.2, "head_hidden": 256,
                    "img_size": 32, "pca_components": 50, "embed_method": "tsne",
                    "tsne_metric": "cosine", "perplexity": 30.0,
                }
                model_meta_extra = {"pixel_agg": mapping["agg"]}
            cfg = extra_config(args.epochs_override, args.patience_override)
            common.set_seed(args.seed)
            model_cls = ClusteredBranch1DCNN if model_name == "clustered_branch_1dcnn" else DeepInsight2DCNN
            model = model_cls(**model_kwargs)

        model = model.to(device)
        n_params = count_parameters(model)
        prep_sec = time.time() - t_prep
        total_preprocess += prep_sec

        t_train = time.time()
        model, hist, best_int, epochs_run = common.train_model(
            model,
            X_all[fit_mask], y[fit_mask],
            X_all[int_mask], y[int_mask],
            cfg, device, n_eval_cols=N_SCORED, seed=args.seed,
        )
        train_sec = time.time() - t_train
        total_train += train_sec
        best_epoch = int(np.argmin(hist["internal"])) + 1
        best_internal = float(hist["internal"][best_epoch - 1])

        t_infer = time.time()
        out_logits = common.predict_logits(model, torch.as_tensor(X_all[out_mask], device=device))
        out_prob = torch.sigmoid(out_logits).cpu().numpy().astype(np.float32)
        test_logits = common.predict_logits(model, torch.as_tensor(X_test, device=device))
        test_prob = torch.sigmoid(test_logits).cpu().numpy().astype(np.float32)
        test_prob[~data["test_is_trt"]] = 0.0
        infer_sec = time.time() - t_infer
        total_infer += infer_sec

        if not np.isfinite(out_prob).all() or not np.isfinite(test_prob).all():
            raise ValueError(f"{split}/{model_name} round_{k} produced NaN/inf")
        if out_prob.shape != (n_out, N_SCORED) or test_prob.shape != (n_test, N_SCORED):
            raise ValueError("unexpected prediction shapes")
        outer_ll = common.columnwise_logloss(y[out_mask], out_prob)

        oof[out_mask] = out_prob
        oof_mask[out_mask] = True
        test_folds[k] = test_prob
        np.save(model_out / f"test_fold_{k}.npy", test_prob)
        torch.save(
            {
                "model": model_name,
                "split": split,
                "round": k,
                "state_dict": model.state_dict(),
                "model_config": model_config,
                "train_config": asdict(cfg),
            },
            model_out / f"fold_{k}_best.pt",
        )
        histories[k] = {
            "train": hist["train"],
            "internal": hist["internal"],
            "best_epoch": best_epoch,
            "best_internal": best_internal,
            "epochs_run": int(epochs_run),
        }
        (model_out / f"history_fold_{k}.json").write_text(
            json.dumps(histories[k], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        fold_rows.append(
            {
                "round": k,
                "outer_logloss": float(outer_ll),
                "internal_logloss": best_internal,
                "best_epoch": best_epoch,
                "epochs_run": int(epochs_run),
                "preprocess_seconds": round(prep_sec, 2),
                "train_seconds": round(train_sec, 2),
                "infer_seconds": round(infer_sec, 2),
                "n_fit": n_fit,
                "n_internal": n_int,
                "n_outer": n_out,
                "n_test": n_test,
                "n_params": int(n_params),
            }
        )
        pd.DataFrame(fold_rows).to_csv(model_out / "fold_metrics.csv", index=False)
        log(
            f"round_{k}: outer={outer_ll:.6f} internal={best_internal:.6f} "
            f"best_epoch={best_epoch} epochs={epochs_run} "
            f"prep={prep_sec:.1f}s train={train_sec:.1f}s infer={infer_sec:.1f}s"
        )
        del model, X_all, X_test
        if device.type == "cuda":
            torch.cuda.empty_cache()

    run_seconds = time.time() - run_t0
    pd.DataFrame(fold_rows).to_csv(model_out / "fold_metrics.csv", index=False)
    config_payload = {
        "model": model_name,
        "split": split,
        "rounds": args.rounds,
        "seed": args.seed,
        "epochs_override": args.epochs_override,
        "patience_override": args.patience_override,
        "model_config": model_config,
    }
    (model_out / "run_config.json").write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    full_rounds = args.rounds == [0, 1, 2, 3, 4]
    if full_rounds:
        if not oof_mask.all():
            raise ValueError(f"{split}/{model_name}: incomplete OOF coverage")
        oof_ll = common.columnwise_logloss(y, oof)
        fold_losses = [r["outer_logloss"] for r in fold_rows]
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
            {"label": data["label_names"], "oof_logloss": per_label_logloss(y, oof)}
        ).to_csv(model_out / "label_metrics.csv", index=False)
        metrics = {
            "model": model_name,
            "split": split,
            "n_params": int(n_params or 0),
            "rounds": args.rounds,
            "n_trt": n_trt,
            "n_test": n_test,
            "n_test_trt": int(data["test_is_trt"].sum()),
            "oof_logloss": float(oof_ll),
            "fold_mean": float(np.mean(fold_losses)),
            "fold_std": float(np.std(fold_losses)),
            "fold_logloss": fold_losses,
            "total_preprocess_seconds": round(total_preprocess, 2),
            "total_train_seconds": round(total_train, 2),
            "total_infer_seconds": round(total_infer, 2),
            "total_seconds": round(run_seconds, 2),
            "model_config": model_config,
            "config": config_payload,
            "fold_metrics": fold_rows,
        }
        (model_out / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        plot_histories(
            model_out / "training_curves.png", histories,
            f"{model_name} · {SPLIT_LABELS[split]} · 训练曲线",
        )
        log(
            f"DONE {split}/{model_name}: OOF={oof_ll:.6f} fold_mean={np.mean(fold_losses):.6f} "
            f"±{np.std(fold_losses):.6f} n_params={n_params:,} total={run_seconds:.1f}s"
        )
    else:
        metrics = {
            "model": model_name,
            "split": split,
            "partial": True,
            "rounds": args.rounds,
            "n_params": int(n_params or 0),
            "total_preprocess_seconds": round(total_preprocess, 2),
            "total_train_seconds": round(total_train, 2),
            "total_infer_seconds": round(total_infer, 2),
            "total_seconds": round(run_seconds, 2),
            "fold_metrics": fold_rows,
        }
        (model_out / "partial_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log(f"PARTIAL {split}/{model_name}: rounds={args.rounds}")


def write_21_summary(out_base: Path, data_orig: dict) -> None:
    """Read the 3 splits x 7 models OOFs and write the 21-row summary."""
    y = data_orig["y"]
    keep = dominant_keep_mask(data_orig["folds"], y)
    main_table_path = ROOT / "results" / "tables" / "main_models_comparison.csv"
    main_table = pd.read_csv(main_table_path) if main_table_path.is_file() else pd.DataFrame()

    rows: list[dict] = []
    missing: list[str] = []

    def add(model: str, split: str, oof_path: Path, n_params: float, total_seconds: float, source: str) -> None:
        if not oof_path.is_file():
            missing.append(str(oof_path))
            return
        oof = np.load(oof_path)
        if oof.shape != y.shape:
            missing.append(f"{oof_path} shape {oof.shape}")
            return
        rows.append(
            {
                "model": model,
                "display_name": MODEL_DISPLAY[model],
                "split": split,
                "oof_logloss_206": float(common.columnwise_logloss(y, oof)),
                "oof_logloss_203_excl_dominant": float(common.columnwise_logloss(y[:, keep], oof[:, keep])),
                "n_params": int(n_params) if pd.notna(n_params) else np.nan,
                "total_seconds": float(total_seconds) if pd.notna(total_seconds) else np.nan,
                "source": source,
            }
        )

    for model in ALL_MODELS:
        # Original drug_group split: existing results/preds, new results/extra_models.
        if model in EXISTING_MODELS:
            row = main_table[main_table["model"] == model] if len(main_table) else pd.DataFrame()
            n_params = float(row["n_params"].iloc[0]) if len(row) and "n_params" in row else np.nan
            total_seconds = float(row["total_seconds"].iloc[0]) if len(row) and "total_seconds" in row else np.nan
            oof_path = ROOT / "results" / "preds" / f"{model}_oof.npy"
        else:
            metrics_path = ROOT / "results" / "extra_models" / model / "metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
            n_params = float(metrics.get("n_params", np.nan))
            total_seconds = float(metrics.get("total_seconds", np.nan))
            oof_path = ROOT / "results" / "extra_models" / model / "oof.npy"
        add(model, "drug_group", oof_path, n_params, total_seconds, str(oof_path.relative_to(ROOT)))

        for split in ("Dplus", "E"):
            metrics_path = out_base / split / model / "metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
            oof_path = out_base / split / model / "oof.npy"
            add(
                model, split, oof_path,
                float(metrics.get("n_params", np.nan)),
                float(metrics.get("total_seconds", np.nan)),
                str(oof_path.relative_to(ROOT)),
            )

    if missing:
        print(f"[warn] summary missing {len(missing)} OOFs: {missing[:5]} ...", flush=True)
        return

    df = pd.DataFrame(rows)
    df["split"] = pd.Categorical(df["split"], categories=["drug_group", "Dplus", "E"], ordered=True)
    df = df.sort_values(["model", "split"]).reset_index(drop=True)
    if len(df) != 21:
        raise ValueError(f"expected 21 OOF rows, got {len(df)}")
    if not df.groupby(["model", "split"]).size().eq(1).all():
        raise ValueError("duplicate model/split rows")
    df.to_csv(out_base / "oof_losses_21.csv", index=False)

    pivot206 = df.pivot(index="model", columns="split", values="oof_logloss_206").reindex(ALL_MODELS)
    pivot206 = pivot206[["drug_group", "Dplus", "E"]]
    pivot206.insert(0, "display_name", [MODEL_DISPLAY[m] for m in pivot206.index])
    pivot206.to_csv(out_base / "oof_losses_pivot_206.csv")

    pivot203 = df.pivot(index="model", columns="split", values="oof_logloss_203_excl_dominant").reindex(ALL_MODELS)
    pivot203 = pivot203[["drug_group", "Dplus", "E"]]
    pivot203.insert(0, "display_name", [MODEL_DISPLAY[m] for m in pivot203.index])
    pivot203.to_csv(out_base / "oof_losses_pivot_203.csv")

    print("\n=== 21 个 OOF Log Loss（206 列，越低越好） ===", flush=True)
    print(pivot206.to_string(float_format=lambda v: f"{v:.6f}"), flush=True)
    print("\n=== 203 列诊断口径（剔除 3 个单药物主导标签） ===", flush=True)
    print(pivot203.to_string(float_format=lambda v: f"{v:.6f}"), flush=True)
    print("\n=== 21 行长表 ===", flush=True)
    print(
        df[["model", "split", "oof_logloss_206", "oof_logloss_203_excl_dominant", "n_params", "total_seconds"]]
        .to_string(index=False, float_format=lambda v: f"{v:.6f}"),
        flush=True,
    )
    print(f"\n[saved] {out_base / 'oof_losses_21.csv'}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train 7 models on D+ and E, report 21 OOFs")
    parser.add_argument("--splits", default="Dplus,E", help="comma separated: Dplus,E")
    parser.add_argument("--models", default="all", help="all or comma separated model names")
    parser.add_argument("--rounds", default="0,1,2,3,4")
    parser.add_argument("--out-dir", default="results/split_sweep")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs-override", type=int, default=None)
    parser.add_argument("--patience-override", type=int, default=None)
    args = parser.parse_args(argv)

    args.rounds = sorted(set(int(x.strip()) for x in args.rounds.split(",") if x.strip()))
    if any(k < 0 or k > 4 for k in args.rounds):
        raise ValueError("rounds must be in 0..4")
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    if not splits or any(s not in SPLIT_FILES for s in splits):
        raise ValueError("splits must be a subset of Dplus,E")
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
    sweep_log = Logger(out_base / "sweep.log")
    device = get_device()
    sweep_log(f"splits={splits} models={model_names} rounds={args.rounds} out={out_base}")

    for split in splits:
        data = ep.load_extra_data(folds_file=SPLIT_FILES[split])
        sweep_log(f"=== split {split}: {len(data['y'])} rows, folds={SPLIT_FILES[split].name} ===")
        for model_name in model_names:
            t0 = time.time()
            train_one_model(split, model_name, data, out_base, device, args)
            sweep_log(f"finished {split}/{model_name} in {time.time() - t0:.1f}s")

    if args.rounds == [0, 1, 2, 3, 4] and splits == ["Dplus", "E"] and model_names == ALL_MODELS:
        data_orig = ep.load_extra_data()
        write_21_summary(out_base, data_orig)
    else:
        sweep_log("partial run: skipping 21-row summary")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

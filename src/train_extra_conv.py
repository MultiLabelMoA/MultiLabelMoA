#!/usr/bin/env python3
"""Train the two extra interpretable CNN models on the existing drug_id folds.

Examples
--------
Quick end-to-end check (round_0, 3 epochs):
    python src/train_extra_conv.py --models both --rounds 0 \
        --epochs 3 --patience 2 --out-dir results/extra_models_quick

Full 5-fold run:
    python src/train_extra_conv.py --models both \
        --out-dir results/extra_models

The driver reuses ``common.train_model`` (early stopping / best-weight restore),
``common.columnwise_logloss`` and ``common.TrainConfig``.  It does not write to
any existing model's output directory; all artifacts go under ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
import sys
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
from extra_models import ClusteredBranch1DCNN, DeepInsight2DCNN, count_parameters

ROOT = Path(__file__).resolve().parents[1]
N_SCORED = common.N_SCORED


def parse_channels(text: str) -> tuple[int, ...]:
    values = tuple(int(x.strip()) for x in text.split(",") if x.strip())
    if not values:
        raise ValueError("channel list is empty")
    return values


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
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def plot_histories(out_path: Path, histories: dict[int, dict]) -> None:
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
    fig.suptitle("新模型训练曲线（细线 = 各折）", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def per_label_logloss(y: np.ndarray, prob: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    p = np.clip(prob.astype(np.float64), eps, 1.0 - eps)
    yy = y.astype(np.float64)
    return -(yy * np.log(p) + (1.0 - yy) * np.log(1.0 - p)).mean(axis=0)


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


def write_comparison(out_base: Path, data: dict) -> pd.DataFrame:
    """Read existing OOFs and new model metrics, print/save a comparison table."""
    folds = data["folds"]
    y = data["y"]
    keep = dominant_keep_mask(folds, y)
    rows: list[dict] = []

    def add_row(model: str, oof_path: Path | None, source: str, n_params: int | None = None,
                fallback_206: float | None = None) -> None:
        if oof_path is not None and oof_path.is_file():
            oof = np.load(oof_path)
            if oof.shape != y.shape:
                return
            ll206 = common.columnwise_logloss(y, oof)
            ll203 = common.columnwise_logloss(y[:, keep], oof[:, keep])
            rows.append(
                {
                    "model": model,
                    "source": source,
                    "n_params": int(n_params) if n_params is not None else np.nan,
                    "oof_logloss_206": float(ll206),
                    "oof_logloss_203_excl_dominant": float(ll203),
                }
            )
        elif fallback_206 is not None:
            rows.append(
                {
                    "model": model,
                    "source": source,
                    "n_params": int(n_params) if n_params is not None else np.nan,
                    "oof_logloss_206": float(fallback_206),
                    "oof_logloss_203_excl_dominant": np.nan,
                }
            )

    main_table = ROOT / "results" / "tables" / "main_models_comparison.csv"
    if main_table.is_file():
        table = pd.read_csv(main_table)
        for _, r in table.iterrows():
            model = str(r["model"])
            add_row(
                model,
                ROOT / "results" / "preds" / f"{model}_oof.npy",
                "existing (overnight)",
                int(r["n_params"]) if "n_params" in r and pd.notna(r["n_params"]) else None,
                float(r["oof_logloss"]),
            )

    for model_dir in sorted(out_base.iterdir()):
        metrics_path = model_dir / "metrics.json"
        if not metrics_path.is_file():
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if "oof_logloss" not in metrics:
            continue
        oof_path = model_dir / "oof.npy"
        add_row(
            str(metrics.get("model", model_dir.name)),
            oof_path,
            "new",
            metrics.get("n_params"),
            float(metrics["oof_logloss"]),
        )

    table = pd.DataFrame(rows).sort_values("oof_logloss_206").reset_index(drop=True)
    table.to_csv(out_base / "comparison.csv", index=False)
    print("\n=== 对比汇总（OOF，越低越好） ===", flush=True)
    print(
        table.to_string(
            index=False,
            formatters={
                "n_params": lambda v: "" if pd.isna(v) else f"{int(v):,}",
                "oof_logloss_206": lambda v: f"{v:.6f}",
                "oof_logloss_203_excl_dominant": lambda v: "" if pd.isna(v) else f"{v:.6f}",
            },
        ),
        flush=True,
    )
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train clustered_branch_1dcnn / deepinsight_2dcnn")
    parser.add_argument("--models", default="both", help="both | clustered_branch_1dcnn | deepinsight_2dcnn")
    parser.add_argument("--rounds", default="0,1,2,3,4")
    parser.add_argument("--out-dir", default="results/extra_models")
    parser.add_argument("--lightgbm-e-run", type=Path, help="校验 E-V2.3 OOF 并单独输出其指标")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--head-hidden", type=int, default=256)
    # model A
    parser.add_argument("--g-channels", default="32,64,128")
    parser.add_argument("--c-channels", default="16,32")
    parser.add_argument("--kernel-size", type=int, default=5)
    # model B
    parser.add_argument("--channels", default="32,64,128,128")
    parser.add_argument("--deep-kernel-size", type=int, default=3)
    parser.add_argument("--img-size", type=int, default=32)
    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument("--embed-method", default="tsne", choices=("tsne", "kpca"))
    parser.add_argument("--tsne-metric", default="cosine", choices=("cosine", "euclidean"))
    parser.add_argument("--perplexity", type=float, default=30.0)
    args = parser.parse_args(argv)

    rounds = [int(x.strip()) for x in args.rounds.split(",") if x.strip()]
    if any(k < 0 or k > 4 for k in rounds):
        raise ValueError("rounds must be in 0..4")
    rounds = sorted(set(rounds))
    if args.models == "both":
        model_names = ["clustered_branch_1dcnn", "deepinsight_2dcnn"]
    elif args.models in ("clustered_branch_1dcnn", "deepinsight_2dcnn"):
        model_names = [args.models]
    else:
        raise ValueError("--models must be both, clustered_branch_1dcnn, or deepinsight_2dcnn")

    out_base = Path(args.out_dir)
    if not out_base.is_absolute():
        out_base = ROOT / out_base
    out_base.mkdir(parents=True, exist_ok=True)

    data = ep.load_extra_data()
    folds = data["folds"]
    y = data["y"]
    if args.lightgbm_e_run is not None:
        sys.path.insert(0, str(ROOT))
        from handoff.lightgbm.moa_lightgbm_e.oof_contract import evaluate_standalone

        scored = pd.read_csv(ROOT / "data" / "processed" / "trt_targets_scored.csv")
        result = evaluate_standalone(args.lightgbm_e_run, scored, folds)
        (out_base / "lightgbm_e_oof.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    n_trt = len(y)
    n_test = len(data["test_sig_id"])
    device = get_device()

    g_channels = parse_channels(args.g_channels)
    c_channels = parse_channels(args.c_channels)
    deep_channels = parse_channels(args.channels)
    full_rounds = rounds == [0, 1, 2, 3, 4]

    for model_name in model_names:
        model_out = out_base / model_name
        prep_dir = model_out / "preprocessing" / ("cluster" if model_name == "clustered_branch_1dcnn" else "deepinsight")
        fig_dir = model_out / "figures"
        prep_dir.mkdir(parents=True, exist_ok=True)
        fig_dir.mkdir(parents=True, exist_ok=True)
        log = Logger(model_out / "run.log")
        log(f"model={model_name} rounds={rounds} device={device} out={model_out}")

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

        for k in rounds:
            role = folds[f"round_{k}"].to_numpy()
            fit_mask = role == "fit"
            int_mask = role == "internal_val"
            out_mask = role == "outer_val"
            if not (fit_mask.any() and int_mask.any() and out_mask.any()):
                raise ValueError(f"round_{k} has an empty role")
            n_fit, n_int, n_out = int(fit_mask.sum()), int(int_mask.sum()), int(out_mask.sum())

            t_prep = time.time()
            g_std, c_std, g_test_std, c_test_std = ep.standardize_fold(
                data["g_train"], data["c_train"], data["g_test"], data["c_test"], fit_mask
            )
            X_all = np.hstack([g_std, c_std, data["cond_train"]]).astype(np.float32)
            X_test = np.hstack([g_test_std, c_test_std, data["cond_test"]]).astype(np.float32)
            if X_all.shape[1] != 876 or X_test.shape[1] != 876:
                raise ValueError(f"unexpected model input dims: {X_all.shape}, {X_test.shape}")

            if model_name == "clustered_branch_1dcnn":
                g_corr, _g_dist, g_order = ep.correlation_cluster_order(g_std[fit_mask])
                c_corr, _c_dist, c_order = ep.correlation_cluster_order(c_std[fit_mask])
                ep.save_cluster_orders(prep_dir, k, g_order, c_order)
                if k == 0:
                    ep.save_cluster_heatmap(fig_dir, k, g_corr, g_order, c_corr, c_order)
                model_cls = ClusteredBranch1DCNN
                model_kwargs = dict(
                    n_g=772, n_c=100, n_cond=4, n_out=N_SCORED,
                    g_channels=g_channels, c_channels=c_channels,
                    kernel_size=args.kernel_size, dropout=args.dropout,
                    head_hidden=args.head_hidden, g_order=g_order, c_order=c_order,
                )
                model_config = {
                    "g_channels": list(g_channels), "c_channels": list(c_channels),
                    "kernel_size": args.kernel_size, "dropout": args.dropout,
                    "head_hidden": args.head_hidden,
                }
            else:
                mapping = ep.deepinsight_mapping(
                    g_std[fit_mask], c_std[fit_mask],
                    pca_components=args.pca_components,
                    embed_method=args.embed_method,
                    tsne_metric=args.tsne_metric,
                    perplexity=args.perplexity,
                    img_size=args.img_size,
                    seed=args.seed,
                )
                ep.save_deepinsight_artifacts(prep_dir, k, mapping)
                if k == 0:
                    first_out = int(np.flatnonzero(out_mask)[0])
                    ep.save_deepinsight_examples(
                        fig_dir, mapping, X_all[first_out, :872],
                        str(data["train_sig_id"][first_out]), k,
                    )
                model_cls = DeepInsight2DCNN
                model_kwargs = dict(
                    n_features=872, n_cond=4, n_out=N_SCORED, img_size=args.img_size,
                    channels=deep_channels, kernel_size=args.deep_kernel_size,
                    dropout=args.dropout, head_hidden=args.head_hidden,
                    pixel_agg=mapping["agg"],
                )
                model_config = {
                    "channels": list(deep_channels), "kernel_size": args.deep_kernel_size,
                    "dropout": args.dropout, "head_hidden": args.head_hidden,
                    "img_size": args.img_size, "pca_components": args.pca_components,
                    "embed_method": args.embed_method, "tsne_metric": args.tsne_metric,
                    "perplexity": args.perplexity,
                }
            prep_sec = time.time() - t_prep
            total_preprocess += prep_sec

            common.set_seed(args.seed)
            model = model_cls(**model_kwargs).to(device)
            n_params = count_parameters(model)
            cfg = common.TrainConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                patience=args.patience,
                scheduler="plateau",
                dropout=args.dropout,
                hidden=args.head_hidden,
            )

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
                raise ValueError(f"{model_name} round_{k} produced NaN/inf predictions")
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
            row = {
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
            fold_rows.append(row)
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
            "rounds": rounds,
            "seed": args.seed,
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "head_hidden": args.head_hidden,
            "g_channels": list(g_channels),
            "c_channels": list(c_channels),
            "kernel_size": args.kernel_size,
            "channels": list(deep_channels),
            "deep_kernel_size": args.deep_kernel_size,
            "img_size": args.img_size,
            "pca_components": args.pca_components,
            "embed_method": args.embed_method,
            "tsne_metric": args.tsne_metric,
            "perplexity": args.perplexity,
        }
        (model_out / "run_config.json").write_text(
            json.dumps(config_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        if full_rounds:
            if not oof_mask.all():
                raise ValueError(f"{model_name}: OOF coverage incomplete ({int((~oof_mask).sum())} missing)")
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

            label_ll = per_label_logloss(y, oof)
            pd.DataFrame(
                {"label": data["label_names"], "oof_logloss": label_ll}
            ).to_csv(model_out / "label_metrics.csv", index=False)

            metrics = {
                "model": model_name,
                "n_params": int(n_params or 0),
                "rounds": rounds,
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
            plot_histories(model_out / "training_curves.png", histories)
            log(
                f"DONE {model_name}: OOF={oof_ll:.6f} fold_mean={np.mean(fold_losses):.6f} "
                f"±{np.std(fold_losses):.6f} n_params={n_params:,} "
                f"total={run_seconds:.1f}s (prep={total_preprocess:.1f}s train={total_train:.1f}s infer={total_infer:.1f}s)"
            )
        else:
            metrics = {
                "model": model_name,
                "partial": True,
                "rounds": rounds,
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
            log(f"PARTIAL {model_name}: rounds={rounds} (no full OOF/test_mean written)")

    write_comparison(out_base, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

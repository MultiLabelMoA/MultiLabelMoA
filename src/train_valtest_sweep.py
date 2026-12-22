#!/usr/bin/env python3
"""Alternative 5-fold protocol: 4 folds train, 1 fold validation + test.

In the original protocol each round uses three roles:
    fit (3 folds) / internal_val (1 fold) / outer_val (1 fold).
Here the same held-out fold is used both for early stopping and for scoring:
    fit (4 folds) / val+test (1 fold).

This is deliberately a *different* protocol and its OOF is optimistic: early
stopping sees the scoring fold.  It also trains on 80% of the data instead of
60%.  The script runs the same 7 models and 3 splits as the original 21-OOF
sweep so the two protocols can be compared side by side.

Examples
--------
Smoke test:
    python src/train_valtest_sweep.py --splits drug_group --models proj_1dcnn \
        --rounds 0 --epochs-override 2 --patience-override 1 \
        --out-dir results/valtest_sweep_quick

Full run:
    python src/train_valtest_sweep.py --splits drug_group,Dplus,E --models all \
        --out-dir results/valtest_sweep
"""

from __future__ import annotations

import argparse
import json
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

ROOT = Path(__file__).resolve().parents[1]
N_SCORED = common.N_SCORED
SPLIT_FILES = {
    "drug_group": ROOT / "data" / "processed" / "folds_drug_group.csv",
    "Dplus": ROOT / "MoA_CV_v1_seed42(1)" / "folds_Dplus.csv",
    "E": ROOT / "MoA_CV_v1_seed42(1)" / "folds_E.csv",
}
SPLIT_ORDER = ["drug_group", "Dplus", "E"]


def train_one_model(
    model_name: str,
    split: str,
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
    model_out = out_base / split / model_name
    model_out.mkdir(parents=True, exist_ok=True)
    log = base.Logger(model_out / "run.log")
    log(
        f"protocol=valtest model={model_name} split={split} seed={args.seed} "
        f"rounds={args.rounds} device={device}"
    )

    oof = np.full((n_trt, N_SCORED), np.nan, dtype=np.float32)
    oof_mask = np.zeros(n_trt, dtype=bool)
    test_folds: dict[int, np.ndarray] = {}
    fold_rows: list[dict] = []
    histories: dict[int, dict] = {}
    n_params: int | None = None
    total_prep = total_train = total_infer = 0.0
    t0 = time.time()

    for k in args.rounds:
        val_mask = (folds["outer_fold"].to_numpy() == k)
        fit_mask = ~val_mask
        if not fit_mask.any() or not val_mask.any():
            raise ValueError(f"{split} fold {k} has empty fit/val")
        n_fit, n_val = int(fit_mask.sum()), int(val_mask.sum())

        t_prep = time.time()
        g_std, c_std, g_test_std, c_test_std = ep.standardize_fold(
            data["g_train"], data["c_train"], data["g_test"], data["c_test"], fit_mask
        )
        X_all = np.hstack([g_std, c_std, data["cond_train"]]).astype(np.float32)
        X_test = np.hstack([g_test_std, c_test_std, data["cond_test"]]).astype(np.float32)

        if model_name in base.EXISTING_MODELS:
            cfg = base.existing_config(model_name, args.epochs_override, args.patience_override)
            common.set_seed(args.seed)
            model = models.build_model(model_name, X_all.shape[1], N_SCORED, cfg)
            model_config = {"architecture": model_name, "n_features": int(X_all.shape[1])}
        else:
            if model_name == "clustered_branch_1dcnn":
                _, _, g_order = ep.correlation_cluster_order(g_std[fit_mask])
                _, _, c_order = ep.correlation_cluster_order(c_std[fit_mask])
                model_kwargs = dict(
                    n_g=772, n_c=100, n_cond=4, n_out=N_SCORED,
                    g_channels=(32, 64, 128), c_channels=(16, 32),
                    kernel_size=5, dropout=0.2, head_hidden=256,
                    g_order=g_order, c_order=c_order,
                )
                model_config = {
                    "architecture": model_name, "g_channels": [32, 64, 128],
                    "c_channels": [16, 32], "kernel_size": 5,
                    "dropout": 0.2, "head_hidden": 256,
                }
            else:
                mapping = ep.deepinsight_mapping(
                    g_std[fit_mask], c_std[fit_mask],
                    pca_components=50, embed_method="tsne", tsne_metric="cosine",
                    perplexity=30.0, img_size=32, seed=args.seed,
                )
                model_kwargs = dict(
                    n_features=872, n_cond=4, n_out=N_SCORED, img_size=32,
                    channels=(32, 64, 128, 128), kernel_size=3, dropout=0.2,
                    head_hidden=256, pixel_agg=mapping["agg"],
                )
                model_config = {
                    "architecture": model_name, "channels": [32, 64, 128, 128],
                    "kernel_size": 3, "dropout": 0.2, "head_hidden": 256,
                    "img_size": 32, "pca_components": 50,
                    "embed_method": "tsne", "tsne_metric": "cosine", "perplexity": 30.0,
                }
            cfg = base.extra_config(args.epochs_override, args.patience_override)
            common.set_seed(args.seed)
            model_cls = ClusteredBranch1DCNN if model_name == "clustered_branch_1dcnn" else DeepInsight2DCNN
            model = model_cls(**model_kwargs)
        model = model.to(device)
        n_params = count_parameters(model)
        prep_sec = time.time() - t_prep
        total_prep += prep_sec

        # Early stopping and scoring use the same held-out fold (the protocol change).
        t_train = time.time()
        model, hist, best_val, epochs_run = common.train_model(
            model,
            X_all[fit_mask], y[fit_mask],
            X_all[val_mask], y[val_mask],
            cfg, device, n_eval_cols=N_SCORED, seed=args.seed,
        )
        train_sec = time.time() - t_train
        total_train += train_sec
        best_epoch = int(np.argmin(hist["internal"])) + 1

        t_infer = time.time()
        val_logits = common.predict_logits(model, torch.as_tensor(X_all[val_mask], device=device))
        val_prob = torch.sigmoid(val_logits[:, :N_SCORED]).cpu().numpy().astype(np.float32)
        test_logits = common.predict_logits(model, torch.as_tensor(X_test, device=device))
        test_prob = torch.sigmoid(test_logits[:, :N_SCORED]).cpu().numpy().astype(np.float32)
        test_prob[~data["test_is_trt"]] = 0.0
        infer_sec = time.time() - t_infer
        total_infer += infer_sec
        if not np.isfinite(val_prob).all() or not np.isfinite(test_prob).all():
            raise ValueError(f"{split}/{model_name} fold {k}: NaN/inf prediction")
        if val_prob.shape != (n_val, N_SCORED) or test_prob.shape != (n_test, N_SCORED):
            raise ValueError("unexpected prediction shape")

        outer_ll = common.columnwise_logloss(y[val_mask], val_prob)
        oof[val_mask] = val_prob
        oof_mask[val_mask] = True
        test_folds[k] = test_prob
        np.save(model_out / f"test_fold_{k}.npy", test_prob)
        torch.save(
            {
                "model": model_name,
                "protocol": "valtest",
                "split": split,
                "round": k,
                "seed": args.seed,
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
            "best_val": float(best_val),
            "epochs_run": int(epochs_run),
        }
        (model_out / f"history_fold_{k}.json").write_text(
            json.dumps(histories[k], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        fold_rows.append(
            {
                "round": k,
                "val_logloss": float(outer_ll),
                "internal_logloss": float(best_val),
                "best_epoch": best_epoch,
                "epochs_run": int(epochs_run),
                "preprocess_seconds": round(prep_sec, 2),
                "train_seconds": round(train_sec, 2),
                "infer_seconds": round(infer_sec, 2),
                "n_fit": n_fit,
                "n_val": n_val,
                "n_test": n_test,
                "n_params": int(n_params),
            }
        )
        log(
            f"fold_{k}: val={outer_ll:.6f} internal={best_val:.6f} "
            f"best_epoch={best_epoch} epochs={epochs_run} "
            f"prep={prep_sec:.1f}s train={train_sec:.1f}s infer={infer_sec:.1f}s"
        )
        del model, X_all, X_test
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pd.DataFrame(fold_rows).to_csv(model_out / "fold_metrics.csv", index=False)

    full = args.rounds == [0, 1, 2, 3, 4]
    if full and oof_mask.all():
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
            "protocol": "valtest_4train_1val_test",
            "split": split,
            "seed": args.seed,
            "rounds": args.rounds,
            "n_params": int(n_params or 0),
            "oof_logloss": oof206,
            "oof_logloss_excl_dominant": oof203,
            "fold_mean": float(np.mean(fold_losses)),
            "fold_std": float(np.std(fold_losses)),
            "fold_logloss": fold_losses,
            "total_preprocess_seconds": round(total_prep, 2),
            "total_train_seconds": round(total_train, 2),
            "total_infer_seconds": round(total_infer, 2),
            "total_seconds": round(time.time() - t0, 2),
            "n_fit_per_fold": [r["n_fit"] for r in fold_rows],
            "n_val_per_fold": [r["n_val"] for r in fold_rows],
            "model_config": model_config,
        }
        (model_out / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        base.plot_histories(
            model_out / "training_curves.png", histories,
            f"{model_name} · {base.SPLIT_LABELS[split]} · 4-train / 1-val+test",
        )
        log(
            f"DONE {split}/{model_name}: OOF={oof206:.6f} OOF203={oof203:.6f} "
            f"fold={np.mean(fold_losses):.6f}±{np.std(fold_losses):.6f} "
            f"n_params={n_params:,} total={time.time() - t0:.1f}s"
        )
    else:
        metrics = {
            "model": model_name,
            "protocol": "valtest_4train_1val_test",
            "split": split,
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
        log(f"PARTIAL {split}/{model_name}: rounds={args.rounds}")
    return metrics


def write_summary(out_base: Path, splits: list[str], model_names: list[str], data_orig: dict) -> None:
    y = data_orig["y"]
    keep = base.dominant_keep_mask(data_orig["folds"], y)
    rows = []
    missing = []
    for split in splits:
        for model in model_names:
            d = out_base / split / model
            oof_path = d / "oof.npy"
            metrics_path = d / "metrics.json"
            if not oof_path.is_file() or not metrics_path.is_file():
                missing.append(str(oof_path))
                continue
            oof = np.load(oof_path)
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "model": model,
                    "display_name": base.MODEL_DISPLAY[model],
                    "split": split,
                    "oof_logloss_206": float(common.columnwise_logloss(y, oof)),
                    "oof_logloss_203_excl_dominant": float(common.columnwise_logloss(y[:, keep], oof[:, keep])),
                    "fold_mean": float(m.get("fold_mean", float("nan"))),
                    "fold_std": float(m.get("fold_std", float("nan"))),
                    "n_params": int(m.get("n_params", 0)),
                    "total_seconds": float(m.get("total_seconds", float("nan"))),
                    "source": str(oof_path.relative_to(ROOT)),
                }
            )
    if missing:
        print(f"[warn] missing {len(missing)} OOFs, e.g. {missing[:3]}", flush=True)
    if len(rows) != len(splits) * len(model_names):
        print("[info] partial run: summary not written", flush=True)
        return
    df = pd.DataFrame(rows)
    df.to_csv(out_base / "oof_losses_valtest.csv", index=False)
    for col, tag in (("oof_logloss_206", "206"), ("oof_logloss_203_excl_dominant", "203")):
        pivot = df.pivot(index="model", columns="split", values=col).reindex(model_names)
        pivot = pivot[[s for s in SPLIT_ORDER if s in pivot.columns]]
        pivot.insert(0, "display_name", [base.MODEL_DISPLAY[m] for m in pivot.index])
        pivot.to_csv(out_base / f"oof_losses_pivot_valtest_{tag}.csv")

    # Compare with the original three-role protocol (21 OOF).
    old_path = ROOT / "results" / "split_sweep" / "oof_losses_21.csv"
    if old_path.is_file():
        old = pd.read_csv(old_path)[["model", "split", "oof_logloss_206", "oof_logloss_203_excl_dominant"]]
        old = old.rename(
            columns={
                "oof_logloss_206": "old_oof206",
                "oof_logloss_203_excl_dominant": "old_oof203",
            }
        )
        merged = df.merge(old, on=["model", "split"], how="left")
        merged["delta_206_valtest_minus_old"] = merged["oof_logloss_206"] - merged["old_oof206"]
        merged["delta_203_valtest_minus_old"] = (
            merged["oof_logloss_203_excl_dominant"] - merged["old_oof203"]
        )
        merged.to_csv(out_base / "valtest_vs_old_21.csv", index=False)
        print("\n=== 新协议（4 训练 / 1 验证+测试）vs 旧协议（3 训练 / 1 验证 / 1 测试）===", flush=True)
        view = merged[
            [
                "model", "split", "old_oof206", "oof_logloss_206",
                "delta_206_valtest_minus_old", "old_oof203", "oof_logloss_203_excl_dominant",
                "delta_203_valtest_minus_old",
            ]
        ].sort_values(["split", "model"])
        print(view.to_string(index=False, float_format=lambda v: f"{v:.6f}"), flush=True)
        print(
            "\n均值：旧 206 = %.6f，新 206 = %.6f，Δ = %+.6f（新协议更低 = 更乐观）"
            % (
                merged["old_oof206"].mean(),
                merged["oof_logloss_206"].mean(),
                merged["delta_206_valtest_minus_old"].mean(),
            ),
            flush=True,
        )
    print(f"\n[saved] {out_base / 'oof_losses_valtest.csv'}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="4-train / 1-val+test five-fold sweep")
    parser.add_argument("--splits", default="drug_group,Dplus,E")
    parser.add_argument("--models", default="all")
    parser.add_argument("--rounds", default="0,1,2,3,4")
    parser.add_argument("--out-dir", default="results/valtest_sweep")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs-override", type=int, default=None)
    parser.add_argument("--patience-override", type=int, default=None)
    args = parser.parse_args(argv)

    args.rounds = sorted(set(int(x.strip()) for x in args.rounds.split(",") if x.strip()))
    if any(k < 0 or k > 4 for k in args.rounds):
        raise ValueError("rounds must be in 0..4")
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    if any(s not in SPLIT_FILES for s in splits):
        raise ValueError(f"unknown splits: {splits}")
    if args.models == "all":
        model_names = base.ALL_MODELS
    else:
        model_names = [x.strip() for x in args.models.split(",") if x.strip()]
        unknown = set(model_names) - set(base.ALL_MODELS)
        if unknown:
            raise ValueError(f"unknown models: {sorted(unknown)}")
    out_base = Path(args.out_dir)
    if not out_base.is_absolute():
        out_base = ROOT / out_base
    out_base.mkdir(parents=True, exist_ok=True)
    device = base.get_device()
    data_orig = ep.load_extra_data(folds_file=SPLIT_FILES["drug_group"])

    for split in splits:
        data = ep.load_extra_data(folds_file=SPLIT_FILES[split])
        log = base.Logger(out_base / "sweep.log")
        log(f"protocol=valtest split={split} models={model_names} rounds={args.rounds} out={out_base}")
        for model_name in model_names:
            t0 = time.time()
            train_one_model(model_name, split, data, out_base, device, args)
            log(f"finished {split}/{model_name} in {time.time() - t0:.1f}s")

    write_summary(out_base, splits, model_names, data_orig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

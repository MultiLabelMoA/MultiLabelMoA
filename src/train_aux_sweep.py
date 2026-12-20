#!/usr/bin/env python3
"""Train all 7 models with 402 auxiliary labels, across 3 splits and 3 seeds.

Design
------
* 7 models: lr, mlp, res_mlp, proj_1dcnn, direct_1dcnn (cnn),
  clustered_branch_1dcnn, deepinsight_2dcnn.
* 3 splits: drug_group, Dplus, E.
* 3 seeds: 42, 43, 44 (configurable).
* Each model outputs 608 logits = 206 scored + 402 non-scored auxiliary labels.
  Training loss is BCE over all 608 columns; early stopping and OOF/test
  evaluation use only the first 206 columns (the official metric).

Outputs (under --out-dir, default results/aux_sweep):
    seed42/ seed43/ seed44/   per-seed 21 OOFs + per-model artifacts
    oof_losses_63.csv         all 63 OOFs (3 seeds x 21)
    oof_losses_42_seeds43_44.csv   the 42 OOFs from seeds 43/44
    oof_losses_21_seed42.csv       the 21 OOFs from seed 42
    oof_losses_pivot_206_seed{42,43,44}.csv
    oof_losses_pivot_206_all_seeds.csv
    oof_losses_pivot_206_mean.csv / _std.csv
    aux_vs_single_seed42.csv       auxiliary vs single-task delta at seed 42

For parallel execution, run one process per seed with --seeds <seed>, then run
a final process with --summary-only --seeds 42,43,44.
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

from aux_fusion import attach_fusion_head, fusion_loss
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


def seed_dir(out_base: Path, seed: int) -> Path:
    return out_base / f"seed{seed}"


def train_one_model_aux(
    seed: int,
    split: str,
    model_name: str,
    data: dict,
    out_base: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    folds = data["folds"]
    y = data["y"]
    y_aux = data["y_aux"]
    y_all = np.concatenate([y, y_aux], axis=1).astype(np.float32)
    if y_all.shape[1] != 608:
        raise ValueError(f"expected 608 outputs (206+402), got {y_all.shape}")
    fusion = args.fusion_alpha is not None
    task = "aux_fusion" if fusion else "multitask"
    n_trt = len(y)
    n_test = len(data["test_sig_id"])
    n_outputs = y_all.shape[1]

    model_out = seed_dir(out_base, seed) / split / model_name
    fig_dir = model_out / "figures"
    prep_dir = model_out / "preprocessing" / (
        "cluster" if model_name == "clustered_branch_1dcnn" else "deepinsight"
    )
    model_out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    if model_name in base.NEW_MODELS:
        prep_dir.mkdir(parents=True, exist_ok=True)
    log = base.Logger(model_out / "run.log")
    log(f"seed={seed} split={split} model={model_name} aux=402 rounds={args.rounds} device={device}")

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
        n_fit, n_int, n_outer = int(fit_mask.sum()), int(int_mask.sum()), int(out_mask.sum())

        t_prep = time.time()
        g_std, c_std, g_test_std, c_test_std = ep.standardize_fold(
            data["g_train"], data["c_train"], data["g_test"], data["c_test"], fit_mask
        )
        X_all = np.hstack([g_std, c_std, data["cond_train"]]).astype(np.float32)
        X_test = np.hstack([g_test_std, c_test_std, data["cond_test"]]).astype(np.float32)

        if model_name in base.EXISTING_MODELS:
            cfg = base.existing_config(model_name, args.epochs_override, args.patience_override)
            common.set_seed(seed)
            model = models.build_model(model_name, X_all.shape[1], n_outputs, cfg)
            model_config = {
                "architecture": model_name,
                "n_features": int(X_all.shape[1]),
                "n_outputs": int(n_outputs),
                "aux_labels": int(y_aux.shape[1]),
                "task": "multitask",
            }
        else:
            if model_name == "clustered_branch_1dcnn":
                g_corr, _g_dist, g_order = ep.correlation_cluster_order(g_std[fit_mask])
                c_corr, _c_dist, c_order = ep.correlation_cluster_order(c_std[fit_mask])
                ep.save_cluster_orders(prep_dir, k, g_order, c_order)
                if k == 0:
                    ep.save_cluster_heatmap(fig_dir, k, g_corr, g_order, c_corr, c_order)
                model_kwargs = dict(
                    n_g=772, n_c=100, n_cond=4, n_out=n_outputs,
                    g_channels=(32, 64, 128), c_channels=(16, 32),
                    kernel_size=5, dropout=0.2, head_hidden=256,
                    g_order=g_order, c_order=c_order,
                )
                model_config = {
                    "architecture": model_name,
                    "g_channels": [32, 64, 128],
                    "c_channels": [16, 32],
                    "kernel_size": 5,
                    "dropout": 0.2,
                    "head_hidden": 256,
                    "n_outputs": int(n_outputs),
                    "aux_labels": int(y_aux.shape[1]),
                    "task": "multitask",
                }
            else:
                mapping = ep.deepinsight_mapping(
                    g_std[fit_mask], c_std[fit_mask],
                    pca_components=50, embed_method="tsne", tsne_metric="cosine",
                    perplexity=30.0, img_size=32, seed=seed,
                )
                ep.save_deepinsight_artifacts(prep_dir, k, mapping)
                if k == 0:
                    first_out = int(np.flatnonzero(out_mask)[0])
                    ep.save_deepinsight_examples(
                        fig_dir, mapping, X_all[first_out, :872],
                        str(data["train_sig_id"][first_out]), k,
                    )
                model_kwargs = dict(
                    n_features=872, n_cond=4, n_out=n_outputs, img_size=32,
                    channels=(32, 64, 128, 128), kernel_size=3, dropout=0.2,
                    head_hidden=256, pixel_agg=mapping["agg"],
                )
                model_config = {
                    "architecture": model_name,
                    "channels": [32, 64, 128, 128],
                    "kernel_size": 3,
                    "dropout": 0.2,
                    "head_hidden": 256,
                    "img_size": 32,
                    "pca_components": 50,
                    "embed_method": "tsne",
                    "tsne_metric": "cosine",
                    "perplexity": 30.0,
                    "n_outputs": int(n_outputs),
                    "aux_labels": int(y_aux.shape[1]),
                    "task": "multitask",
                }
            cfg = base.extra_config(args.epochs_override, args.patience_override)
            common.set_seed(seed)
            model_cls = ClusteredBranch1DCNN if model_name == "clustered_branch_1dcnn" else DeepInsight2DCNN
            model = model_cls(**model_kwargs)

        if fusion:
            attach_fusion_head(model, args.fusion_alpha)
            model_config.update(
                task=task,
                n_outputs=3 * N_SCORED + y_aux.shape[1],
                fusion_alpha=args.fusion_alpha,
                relation="Linear(402, 206) on auxiliary probabilities",
                training_loss_weights={"fused": 1, "direct": 0.5, "indirect": 0.5, "auxiliary": 1},
            )

        model = model.to(device)
        n_params = count_parameters(model)
        prep_sec = time.time() - t_prep
        total_preprocess += prep_sec

        t_train = time.time()
        model, hist, best_int, epochs_run = common.train_model(
            model,
            X_all[fit_mask], y_all[fit_mask],
            X_all[int_mask], y_all[int_mask],
            cfg, device, n_eval_cols=N_SCORED, seed=seed,
            loss_fn=fusion_loss if fusion else None,
        )
        train_sec = time.time() - t_train
        total_train += train_sec
        best_epoch = int(np.argmin(hist["internal"])) + 1
        best_internal = float(hist["internal"][best_epoch - 1])

        t_infer = time.time()
        out_logits = common.predict_logits(model, torch.as_tensor(X_all[out_mask], device=device))
        out_prob = torch.sigmoid(out_logits[:, :N_SCORED]).cpu().numpy().astype(np.float32)
        test_logits = common.predict_logits(model, torch.as_tensor(X_test, device=device))
        test_prob = torch.sigmoid(test_logits[:, :N_SCORED]).cpu().numpy().astype(np.float32)
        test_prob[~data["test_is_trt"]] = 0.0
        infer_sec = time.time() - t_infer
        total_infer += infer_sec

        if not np.isfinite(out_prob).all() or not np.isfinite(test_prob).all():
            raise ValueError(f"{split}/{model_name} round_{k} produced NaN/inf")
        if out_prob.shape != (n_outer, N_SCORED) or test_prob.shape != (n_test, N_SCORED):
            raise ValueError("unexpected prediction shapes")
        outer_ll = common.columnwise_logloss(y[out_mask], out_prob)
        branch_metrics = {}
        if fusion:
            direct = out_logits[:, N_SCORED : 2 * N_SCORED].sigmoid().cpu().numpy()
            indirect = out_logits[:, 2 * N_SCORED : 3 * N_SCORED].sigmoid().cpu().numpy()
            branch_metrics = {
                "outer_direct_logloss": common.columnwise_logloss(y[out_mask], direct),
                "outer_indirect_logloss": common.columnwise_logloss(y[out_mask], indirect),
            }

        oof[out_mask] = out_prob
        oof_mask[out_mask] = True
        test_folds[k] = test_prob
        np.save(model_out / f"test_fold_{k}.npy", test_prob)
        torch.save(
            {
                "model": model_name,
                "seed": seed,
                "split": split,
                "round": k,
                "task": task,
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
                "n_outer": n_outer,
                "n_test": n_test,
                "n_params": int(n_params),
                **branch_metrics,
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
        "seed": seed,
        "split": split,
        "task": task,
        "aux_labels": int(y_aux.shape[1]),
        "n_outputs": model_config["n_outputs"],
        "rounds": args.rounds,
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
            {"label": data["label_names"], "oof_logloss": base.per_label_logloss(y, oof)}
        ).to_csv(model_out / "label_metrics.csv", index=False)
        metrics = {
            "model": model_name,
            "seed": seed,
            "split": split,
            "task": task,
            "n_outputs": model_config["n_outputs"],
            "aux_labels": int(y_aux.shape[1]),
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
        if fusion:
            weights = [row["n_outer"] for row in fold_rows]
            for branch in ("direct", "indirect"):
                losses = [row[f"outer_{branch}_logloss"] for row in fold_rows]
                metrics[f"oof_{branch}_logloss"] = float(np.average(losses, weights=weights))
            baseline_path = seed_dir(ROOT / "results" / "aux_sweep", seed) / split / model_name / "metrics.json"
            if baseline_path.is_file() and args.epochs_override is None and args.patience_override is None:
                baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["oof_logloss"]
                metrics["legacy_aux_oof_logloss"] = baseline
                metrics["delta_fused_minus_legacy_aux"] = float(oof_ll - baseline)
            submission = pd.DataFrame(test_mean, columns=data["label_names"])
            submission.insert(0, "sig_id", data["test_sig_id"])
            submission.to_csv(model_out / "submission.csv", index=False)
        (model_out / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        base.plot_histories(
            model_out / "training_curves.png", histories,
            f"{model_name} · seed {seed} · {base.SPLIT_LABELS[split]} · 多任务训练曲线",
        )
        log(
            f"DONE seed={seed} {split}/{model_name}: OOF={oof_ll:.6f} "
            f"fold_mean={np.mean(fold_losses):.6f} ±{np.std(fold_losses):.6f} "
            f"n_params={n_params:,} total={run_seconds:.1f}s"
        )
    else:
        metrics = {
            "model": model_name,
            "seed": seed,
            "split": split,
            "task": task,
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
        log(f"PARTIAL seed={seed} {split}/{model_name}: rounds={args.rounds}")


def collect_rows(out_base: Path, seeds: list[int], splits: list[str], model_names: list[str], data_orig: dict) -> pd.DataFrame:
    y = data_orig["y"]
    keep = base.dominant_keep_mask(data_orig["folds"], y)
    rows = []
    missing = []
    for seed in seeds:
        for split in splits:
            for model in model_names:
                model_out = seed_dir(out_base, seed) / split / model
                oof_path = model_out / "oof.npy"
                metrics_path = model_out / "metrics.json"
                if not oof_path.is_file() or not metrics_path.is_file():
                    missing.append(str(oof_path))
                    continue
                oof = np.load(oof_path)
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                rows.append(
                    {
                        "seed": seed,
                        "model": model,
                        "display_name": base.MODEL_DISPLAY[model],
                        "split": split,
                        "oof_logloss_206": float(common.columnwise_logloss(y, oof)),
                        "oof_logloss_203_excl_dominant": float(
                            common.columnwise_logloss(y[:, keep], oof[:, keep])
                        ),
                        "n_params": int(metrics.get("n_params", 0)),
                        "total_seconds": float(metrics.get("total_seconds", np.nan)),
                        "source": str(oof_path.relative_to(ROOT) if oof_path.is_relative_to(ROOT) else oof_path),
                        **{
                            key: metrics[key]
                            for key in ("oof_direct_logloss", "oof_indirect_logloss",
                                        "legacy_aux_oof_logloss", "delta_fused_minus_legacy_aux")
                            if key in metrics
                        },
                    }
                )
    if missing:
        print(f"[warn] missing {len(missing)} OOFs, e.g. {missing[:3]}", flush=True)
    return pd.DataFrame(rows)


def write_seed_summary(out_base: Path, seed: int, splits: list[str], model_names: list[str], data_orig: dict) -> pd.DataFrame:
    df = collect_rows(out_base, [seed], splits, model_names, data_orig)
    if len(df) != len(splits) * len(model_names):
        raise ValueError(f"seed {seed}: expected {len(splits) * len(model_names)} rows, got {len(df)}")
    seed_out = seed_dir(out_base, seed)
    df.to_csv(seed_out / "oof_losses_21.csv", index=False)
    for col, tag in (("oof_logloss_206", "206"), ("oof_logloss_203_excl_dominant", "203")):
        pivot = df.pivot(index="model", columns="split", values=col).reindex(model_names)
        pivot = pivot[[s for s in SPLIT_ORDER if s in pivot.columns]]
        pivot.insert(0, "display_name", [base.MODEL_DISPLAY[m] for m in pivot.index])
        pivot.to_csv(seed_out / f"oof_losses_pivot_{tag}.csv")
    print(f"\n=== seed {seed}：{len(df)} 个 OOF（206 列） ===", flush=True)
    pivot = df.pivot(index="model", columns="split", values="oof_logloss_206").reindex(model_names)
    pivot = pivot[[s for s in SPLIT_ORDER if s in pivot.columns]]
    print(pivot.to_string(float_format=lambda v: f"{v:.6f}"), flush=True)
    return df


def write_combined_summary(out_base: Path, seeds: list[int], splits: list[str], model_names: list[str], data_orig: dict) -> None:
    df = collect_rows(out_base, seeds, splits, model_names, data_orig)
    if len(df) != len(seeds) * len(splits) * len(model_names):
        raise ValueError(f"expected {len(seeds) * len(splits) * len(model_names)} rows, got {len(df)}")
    if not df.groupby(["seed", "model", "split"]).size().eq(1).all():
        raise ValueError("duplicate seed/model/split rows")
    df = df.sort_values(["seed", "model", "split"]).reset_index(drop=True)
    df.to_csv(out_base / f"oof_losses_{len(df)}.csv", index=False)

    if 42 in seeds:
        df[df.seed == 42].to_csv(out_base / "oof_losses_21_seed42.csv", index=False)
    if 43 in seeds and 44 in seeds:
        df[df.seed.isin([43, 44])].to_csv(out_base / "oof_losses_42_seeds43_44.csv", index=False)

    for seed in seeds:
        sub = df[df.seed == seed]
        pivot = sub.pivot(index="model", columns="split", values="oof_logloss_206").reindex(model_names)
        pivot = pivot[[s for s in SPLIT_ORDER if s in pivot.columns]]
        pivot.insert(0, "display_name", [base.MODEL_DISPLAY[m] for m in pivot.index])
        pivot.to_csv(out_base / f"oof_losses_pivot_206_seed{seed}.csv")

    # Wide table: model x (split, seed), 206-col.
    wide = df.pivot_table(index="model", columns=["split", "seed"], values="oof_logloss_206")
    cols = [(s, seed) for s in SPLIT_ORDER if s in splits for seed in sorted(seeds)]
    wide = wide.reindex(index=model_names, columns=pd.MultiIndex.from_tuples(cols))
    wide.insert(0, ("display", ""), [base.MODEL_DISPLAY[m] for m in wide.index])
    wide.to_csv(out_base / "oof_losses_pivot_206_all_seeds.csv")

    # Mean/std across seeds.
    mean = df.pivot_table(index="model", columns="split", values="oof_logloss_206", aggfunc="mean").reindex(model_names)
    mean = mean[[s for s in SPLIT_ORDER if s in mean.columns]]
    mean.insert(0, "display_name", [base.MODEL_DISPLAY[m] for m in mean.index])
    mean.to_csv(out_base / "oof_losses_pivot_206_mean.csv")
    std = df.pivot_table(index="model", columns="split", values="oof_logloss_206", aggfunc="std").reindex(model_names)
    std = std[[s for s in SPLIT_ORDER if s in std.columns]]
    std.insert(0, "display_name", [base.MODEL_DISPLAY[m] for m in std.index])
    std.to_csv(out_base / "oof_losses_pivot_206_std.csv")

    # Auxiliary vs single-task at seed 42.
    single_path = ROOT / "results" / "split_sweep" / "oof_losses_21.csv"
    if single_path.is_file() and 42 in seeds:
        single = pd.read_csv(single_path)
        aux42 = df[df.seed == 42]
        merged = aux42.merge(
            single[["model", "split", "oof_logloss_206"]],
            on=["model", "split"], suffixes=("_aux", "_single"),
        )
        merged["delta_aux_minus_single"] = merged["oof_logloss_206_aux"] - merged["oof_logloss_206_single"]
        merged.to_csv(out_base / "aux_vs_single_seed42.csv", index=False)
        print("\n=== seed 42：辅助标签 vs 单任务（负值 = 辅助标签更好） ===", flush=True)
        print(
            merged[["model", "split", "oof_logloss_206_single", "oof_logloss_206_aux", "delta_aux_minus_single"]]
            .sort_values(["split", "model"])
            .to_string(index=False, float_format=lambda v: f"{v:.6f}"),
            flush=True,
        )

    print(f"\n=== 全部 {len(df)} 个 OOF（206 列）长表 ===", flush=True)
    print(
        df[["seed", "model", "split", "oof_logloss_206", "oof_logloss_203_excl_dominant", "n_params", "total_seconds"]]
        .to_string(index=False, float_format=lambda v: f"{v:.6f}"),
        flush=True,
    )
    print(f"\n[saved] {out_base / f'oof_losses_{len(df)}.csv'}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Auxiliary-label multi-task sweep: 7 models x 3 splits x seeds")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--splits", default="drug_group,Dplus,E")
    parser.add_argument("--models", default="all")
    parser.add_argument("--rounds", default="0,1,2,3,4")
    parser.add_argument("--out-dir")
    parser.add_argument("--fusion-alpha", type=float, help="Enable auxiliary-label fusion with this direct-branch weight")
    parser.add_argument("--epochs-override", type=int, default=None)
    parser.add_argument("--patience-override", type=int, default=None)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args(argv)
    if args.fusion_alpha is not None and not 0 < args.fusion_alpha < 1:
        parser.error("--fusion-alpha must be strictly between 0 and 1")
    if args.out_dir is None:
        args.out_dir = "results/aux_fusion" if args.fusion_alpha is not None else "results/aux_sweep"

    args.rounds = sorted(set(int(x.strip()) for x in args.rounds.split(",") if x.strip()))
    if not args.rounds or any(k < 0 or k > 4 for k in args.rounds):
        raise ValueError("rounds must be in 0..4")
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    if not seeds or not splits or any(s not in SPLIT_FILES for s in splits):
        raise ValueError("invalid seeds/splits")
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
    data_orig = ep.load_extra_data(folds_file=SPLIT_FILES["drug_group"])

    if args.summary_only:
        write_combined_summary(out_base, seeds, splits, model_names, data_orig)
        return 0

    device = base.get_device()
    full_rounds = args.rounds == [0, 1, 2, 3, 4]
    for seed in seeds:
        seed_out = seed_dir(out_base, seed)
        seed_out.mkdir(parents=True, exist_ok=True)
        sweep_log = base.Logger(seed_out / "sweep.log")
        sweep_log(f"seed={seed} splits={splits} models={model_names} rounds={args.rounds} out={seed_out}")
        for split in splits:
            data = ep.load_extra_data(folds_file=SPLIT_FILES[split])
            sweep_log(f"=== seed {seed} split {split}: {len(data['y'])} rows, folds={SPLIT_FILES[split].name} ===")
            for model_name in model_names:
                t0 = time.time()
                train_one_model_aux(seed, split, model_name, data, out_base, device, args)
                sweep_log(f"finished seed={seed} {split}/{model_name} in {time.time() - t0:.1f}s")
        if full_rounds:
            write_seed_summary(out_base, seed, splits, model_names, data_orig)
        else:
            sweep_log("partial run: skipping seed summary")

    if full_rounds and len(seeds) > 1:
        write_combined_summary(out_base, seeds, splits, model_names, data_orig)
    elif full_rounds and len(seeds) == 1:
        print(f"[info] one seed completed; run --summary-only --seeds {','.join(map(str, seeds))} after all seeds", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Hyperparameter search for the seven MoA models on folds_drug_group.

Protocol
--------
* 5 folds, same `fit` / `internal_val` / `outer_val` roles as the main work.
* Existing 5 models: base 876 features with fold-wise StandardScaler; locked
  configs are used as config 0, then a small targeted search around them.
* New 2 models: their fold-specific preprocessing is reused where possible:
  - clustered_branch_1dcnn: cluster orders depend only on the fold, so they
    are cached once per fold and shared by all configs;
  - deepinsight_2dcnn: mappings are cached by (pca, perplexity, img_size,
    tsne_metric, embed_method, seed).
* Metric: 206-column column-wise mean BCE (official); 203-column diagnostic
  is also recorded.
* The baseline config is reproduced and compared with the existing OOF to
  catch accidental protocol drift.
* Outputs go under results/hpo/<model>/; existing results are not modified.

Examples
--------
    python src/tune_models.py --models lr --config-limit 1 --rounds 0 \
        --epochs-override 2 --patience-override 1 --out-dir results/hpo_quick
    python src/tune_models.py --models lr,mlp,res_mlp,proj_1dcnn \
        --out-dir results/hpo
    python src/tune_models.py --models direct_1dcnn --out-dir results/hpo
    python src/tune_models.py --models clustered_branch_1dcnn,deepinsight_2dcnn \
        --out-dir results/hpo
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
FOLDS_FILE = ROOT / "data" / "processed" / "folds_drug_group.csv"
N_SCORED = common.N_SCORED
MODEL_ORDER = [
    "lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn",
    "clustered_branch_1dcnn", "deepinsight_2dcnn",
]
EXISTING = {"lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn"}


def get_configs(model: str) -> list[dict]:
    """Targeted search around the locked/default configuration."""
    if model == "lr":
        # baseline: lr=1e-2, wd=1e-2, epochs=150, patience=25
        return [
            {"id": "lr_00_base", "train": {}, "arch": {}},
            {"id": "lr_01_lr3e3", "train": {"lr": 3e-3}, "arch": {}},
            {"id": "lr_02_lr3e2", "train": {"lr": 3e-2}, "arch": {}},
            {"id": "lr_03_wd1e3", "train": {"weight_decay": 1e-3}, "arch": {}},
            {"id": "lr_04_wd1e1", "train": {"weight_decay": 1e-1}, "arch": {}},
            {"id": "lr_05_lr3e3_wd1e3", "train": {"lr": 3e-3, "weight_decay": 1e-3}, "arch": {}},
            {"id": "lr_06_lr3e2_wd1e1", "train": {"lr": 3e-2, "weight_decay": 1e-1}, "arch": {}},
        ]
    if model == "mlp":
        # baseline: lr=1e-3, dropout=0.2, hidden=512, n_layers=3, wd=1e-4
        return [
            {"id": "mlp_00_base", "train": {}, "arch": {}},
            {"id": "mlp_01_h256", "train": {"hidden": 256}, "arch": {}},
            {"id": "mlp_02_h1024", "train": {"hidden": 1024}, "arch": {}},
            {"id": "mlp_03_drop1", "train": {"dropout": 0.1}, "arch": {}},
            {"id": "mlp_04_drop3", "train": {"dropout": 0.3}, "arch": {}},
            {"id": "mlp_05_lr3e4", "train": {"lr": 3e-4}, "arch": {}},
            {"id": "mlp_06_lr3e3", "train": {"lr": 3e-3}, "arch": {}},
            {"id": "mlp_07_wd1e3", "train": {"weight_decay": 1e-3}, "arch": {}},
            {"id": "mlp_08_wd1e5", "train": {"weight_decay": 1e-5}, "arch": {}},
            {"id": "mlp_09_l2", "train": {"n_layers": 2}, "arch": {}},
            {"id": "mlp_10_l4", "train": {"n_layers": 4}, "arch": {}},
        ]
    if model == "res_mlp":
        # baseline: lr=5e-4, dropout=0.2, hidden=1024, wd=1e-4
        return [
            {"id": "res_00_base", "train": {}, "arch": {}},
            {"id": "res_01_h512", "train": {"hidden": 512}, "arch": {}},
            {"id": "res_02_drop1", "train": {"dropout": 0.1}, "arch": {}},
            {"id": "res_03_drop3", "train": {"dropout": 0.3}, "arch": {}},
            {"id": "res_04_lr1e4", "train": {"lr": 1e-4}, "arch": {}},
            {"id": "res_05_lr1e3", "train": {"lr": 1e-3}, "arch": {}},
            {"id": "res_06_wd1e3", "train": {"weight_decay": 1e-3}, "arch": {}},
            {"id": "res_07_wd1e5", "train": {"weight_decay": 1e-5}, "arch": {}},
            {"id": "res_08_h512_drop3", "train": {"hidden": 512, "dropout": 0.3}, "arch": {}},
            {"id": "res_09_lr1e4_wd1e3", "train": {"lr": 1e-4, "weight_decay": 1e-3}, "arch": {}},
        ]
    if model == "proj_1dcnn":
        # baseline: lr=1e-3, dropout=0.2, proj_channels=64, proj_length=16, wd=1e-4
        return [
            {"id": "proj_00_base", "train": {}, "arch": {}},
            {"id": "proj_01_c32", "train": {"proj_channels": 32}, "arch": {}},
            {"id": "proj_02_c128", "train": {"proj_channels": 128}, "arch": {}},
            {"id": "proj_03_l8", "train": {"proj_length": 8}, "arch": {}},
            {"id": "proj_04_l32", "train": {"proj_length": 32}, "arch": {}},
            {"id": "proj_05_lr3e4", "train": {"lr": 3e-4}, "arch": {}},
            {"id": "proj_06_lr3e3", "train": {"lr": 3e-3}, "arch": {}},
            {"id": "proj_07_drop1", "train": {"dropout": 0.1}, "arch": {}},
            {"id": "proj_08_drop3", "train": {"dropout": 0.3}, "arch": {}},
            {"id": "proj_09_wd1e3", "train": {"weight_decay": 1e-3}, "arch": {}},
        ]
    if model == "direct_1dcnn":
        # baseline: lr=1e-3, dropout=0.3, wd=1e-4; architecture fixed
        return [
            {"id": "direct_00_base", "train": {}, "arch": {}},
            {"id": "direct_01_lr3e4", "train": {"lr": 3e-4}, "arch": {}},
            {"id": "direct_02_lr3e3", "train": {"lr": 3e-3}, "arch": {}},
            {"id": "direct_03_drop1", "train": {"dropout": 0.1}, "arch": {}},
            {"id": "direct_04_drop5", "train": {"dropout": 0.5}, "arch": {}},
            {"id": "direct_05_wd1e3", "train": {"weight_decay": 1e-3}, "arch": {}},
        ]
    if model == "clustered_branch_1dcnn":
        # baseline: lr=1e-3, dropout=0.2, wd=1e-4;
        # arch: g=(32,64,128), c=(16,32), k=5, head=256
        return [
            {"id": "clust_00_base", "train": {}, "arch": {}},
            {"id": "clust_01_lr3e4", "train": {"lr": 3e-4}, "arch": {}},
            {"id": "clust_02_lr3e3", "train": {"lr": 3e-3}, "arch": {}},
            {"id": "clust_03_drop1", "train": {"dropout": 0.1}, "arch": {}},
            {"id": "clust_04_drop3", "train": {"dropout": 0.3}, "arch": {}},
            {"id": "clust_05_head128", "train": {}, "arch": {"head_hidden": 128}},
            {"id": "clust_06_head512", "train": {}, "arch": {"head_hidden": 512}},
            {"id": "clust_07_k3", "train": {}, "arch": {"kernel_size": 3}},
            {"id": "clust_08_k7", "train": {}, "arch": {"kernel_size": 7}},
            {"id": "clust_09_small", "train": {}, "arch": {"g_channels": [16, 32, 64], "c_channels": [8, 16]}},
            {"id": "clust_10_large", "train": {}, "arch": {"g_channels": [64, 128, 256], "c_channels": [32, 64]}},
            {"id": "clust_11_wd1e3", "train": {"weight_decay": 1e-3}, "arch": {}},
        ]
    if model == "deepinsight_2dcnn":
        # baseline: lr=1e-3, dropout=0.2, wd=1e-4;
        # arch: channels=(32,64,128,128), k=3, head=256, img=32, pca=50, perp=30
        return [
            {"id": "deep_00_base", "train": {}, "arch": {}},
            {"id": "deep_01_lr3e4", "train": {"lr": 3e-4}, "arch": {}},
            {"id": "deep_02_lr3e3", "train": {"lr": 3e-3}, "arch": {}},
            {"id": "deep_03_drop1", "train": {"dropout": 0.1}, "arch": {}},
            {"id": "deep_04_drop3", "train": {"dropout": 0.3}, "arch": {}},
            {"id": "deep_05_head128", "train": {}, "arch": {"head_hidden": 128}},
            {"id": "deep_06_head512", "train": {}, "arch": {"head_hidden": 512}},
            {"id": "deep_07_k5", "train": {}, "arch": {"kernel_size": 5}},
            {"id": "deep_08_pca30", "train": {}, "arch": {"pca_components": 30}},
            {"id": "deep_09_pca80", "train": {}, "arch": {"pca_components": 80}},
            {"id": "deep_10_perp20", "train": {}, "arch": {"perplexity": 20.0}},
            {"id": "deep_11_img48", "train": {}, "arch": {"img_size": 48}},
        ]
    raise ValueError(f"unknown model {model}")


def build_train_config(model: str, config: dict, args: argparse.Namespace) -> common.TrainConfig:
    base_cfg = base.existing_config(model) if model in EXISTING else base.extra_config()
    values = asdict(base_cfg)
    values.update(config.get("train", {}))
    if args.epochs_override is not None:
        values["epochs"] = int(args.epochs_override)
    if args.patience_override is not None:
        values["patience"] = int(args.patience_override)
    return common.TrainConfig(**values)


def build_model_for_config(model: str, n_in: int, n_out: int, cfg: common.TrainConfig, config: dict, fold_state: dict) -> torch.nn.Module:
    if model in EXISTING:
        return models.build_model(model, n_in, n_out, cfg)
    arch = config.get("arch", {})
    if model == "clustered_branch_1dcnn":
        return ClusteredBranch1DCNN(
            n_g=772, n_c=100, n_cond=4, n_out=n_out,
            g_channels=tuple(arch.get("g_channels", (32, 64, 128))),
            c_channels=tuple(arch.get("c_channels", (16, 32))),
            kernel_size=int(arch.get("kernel_size", 5)),
            dropout=float(cfg.dropout),
            head_hidden=int(arch.get("head_hidden", 256)),
            g_order=fold_state["g_order"], c_order=fold_state["c_order"],
        )
    if model == "deepinsight_2dcnn":
        mapping = fold_state["mapping"]
        return DeepInsight2DCNN(
            n_features=872, n_cond=4, n_out=n_out,
            img_size=int(mapping["img_size"]),
            channels=tuple(arch.get("channels", (32, 64, 128, 128))),
            kernel_size=int(arch.get("kernel_size", 3)),
            dropout=float(cfg.dropout),
            head_hidden=int(arch.get("head_hidden", 256)),
            pixel_agg=mapping["agg"],
        )
    raise ValueError(model)


def run_model(model: str, args: argparse.Namespace, data: dict, device: torch.device) -> None:
    configs = get_configs(model)
    if args.config_limit is not None:
        configs = configs[: args.config_limit]
    model_out = Path(args.out_dir) / model
    model_out.mkdir(parents=True, exist_ok=True)
    log = base.Logger(model_out / "tuning.log")
    log(f"model={model} configs={len(configs)} rounds={args.rounds} seed={args.seed} device={device}")
    (model_out / "configs.json").write_text(
        json.dumps(configs, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    folds = data["folds"]
    y = data["y"]
    y_keep = base.dominant_keep_mask(folds, y)
    n_trt = len(y)
    n_test = len(data["test_sig_id"])
    X_test_base = None
    # Cluster orders and DeepInsight mappings are fold-level caches.
    cluster_cache: dict[int, dict] = {}
    deep_cache: dict[tuple, dict] = {}
    rows: list[dict] = []
    best: dict | None = None
    baseline_existing: np.ndarray | None = None
    existing_path = (
        ROOT / "results" / "preds" / f"{model}_oof.npy"
        if model in EXISTING
        else ROOT / "results" / "extra_models" / model / "oof.npy"
    )
    if existing_path.is_file():
        baseline_existing = np.load(existing_path)

    for ci, config in enumerate(configs):
        cfg = build_train_config(model, config, args)
        t_cfg = time.time()
        oof = np.full((n_trt, N_SCORED), np.nan, dtype=np.float32)
        oof_mask = np.zeros(n_trt, dtype=bool)
        test_folds: dict[int, np.ndarray] = {}
        fold_rows: list[dict] = []
        n_params: int | None = None
        total_prep = total_train = total_infer = 0.0
        for k in args.rounds:
            role = folds[f"round_{k}"].to_numpy()
            fit_mask = role == "fit"
            int_mask = role == "internal_val"
            out_mask = role == "outer_val"
            if not (fit_mask.any() and int_mask.any() and out_mask.any()):
                raise ValueError(f"round_{k} has empty role")
            t_prep = time.time()
            g_std, c_std, g_test_std, c_test_std = ep.standardize_fold(
                data["g_train"], data["c_train"], data["g_test"], data["c_test"], fit_mask
            )
            X_all = np.hstack([g_std, c_std, data["cond_train"]]).astype(np.float32)
            X_test = np.hstack([g_test_std, c_test_std, data["cond_test"]]).astype(np.float32)
            if model == "clustered_branch_1dcnn":
                if k not in cluster_cache:
                    _, _, g_order = ep.correlation_cluster_order(g_std[fit_mask])
                    _, _, c_order = ep.correlation_cluster_order(c_std[fit_mask])
                    cluster_cache[k] = {"g_order": g_order, "c_order": c_order}
                fold_state = cluster_cache[k]
            elif model == "deepinsight_2dcnn":
                arch = config.get("arch", {})
                key = (
                    int(arch.get("pca_components", 50)),
                    float(arch.get("perplexity", 30.0)),
                    int(arch.get("img_size", 32)),
                    str(arch.get("tsne_metric", "cosine")),
                    str(arch.get("embed_method", "tsne")),
                    int(args.seed),
                )
                if key not in deep_cache:
                    deep_cache[key] = ep.deepinsight_mapping(
                        g_std[fit_mask], c_std[fit_mask],
                        pca_components=key[0], embed_method=key[4], tsne_metric=key[3],
                        perplexity=key[1], img_size=key[2], seed=key[5],
                    )
                fold_state = {"mapping": deep_cache[key]}
            else:
                fold_state = {}
            prep_sec = time.time() - t_prep
            total_prep += prep_sec

            common.set_seed(args.seed)
            model_obj = build_model_for_config(model, X_all.shape[1], N_SCORED, cfg, config, fold_state)
            model_obj = model_obj.to(device)
            if n_params is None:
                n_params = count_parameters(model_obj)
            t_train = time.time()
            model_obj, hist, best_int, epochs_run = common.train_model(
                model_obj, X_all[fit_mask], y[fit_mask],
                X_all[int_mask], y[int_mask],
                cfg, device, n_eval_cols=N_SCORED, seed=args.seed,
            )
            train_sec = time.time() - t_train
            total_train += train_sec
            best_epoch = int(np.argmin(hist["internal"])) + 1

            t_infer = time.time()
            out_logits = common.predict_logits(model_obj, torch.as_tensor(X_all[out_mask], device=device))
            out_prob = torch.sigmoid(out_logits[:, :N_SCORED]).cpu().numpy().astype(np.float32)
            test_logits = common.predict_logits(model_obj, torch.as_tensor(X_test, device=device))
            test_prob = torch.sigmoid(test_logits[:, :N_SCORED]).cpu().numpy().astype(np.float32)
            test_prob[~data["test_is_trt"]] = 0.0
            infer_sec = time.time() - t_infer
            total_infer += infer_sec

            outer_ll = common.columnwise_logloss(y[out_mask], out_prob)
            oof[out_mask] = out_prob
            oof_mask[out_mask] = True
            test_folds[k] = test_prob
            fold_rows.append(
                {
                    "round": k,
                    "outer_logloss": float(outer_ll),
                    "internal_logloss": float(best_int),
                    "best_epoch": best_epoch,
                    "epochs_run": int(epochs_run),
                    "preprocess_seconds": round(prep_sec, 2),
                    "train_seconds": round(train_sec, 2),
                    "infer_seconds": round(infer_sec, 2),
                }
            )
            del model_obj, X_all, X_test
            if device.type == "cuda":
                torch.cuda.empty_cache()

        full = args.rounds == [0, 1, 2, 3, 4] and oof_mask.all()
        if full:
            oof206 = float(common.columnwise_logloss(y, oof))
            oof203 = float(common.columnwise_logloss(y[:, y_keep], oof[:, y_keep]))
        else:
            # partial OOF: score only covered rows
            oof206 = float(common.columnwise_logloss(y[oof_mask], oof[oof_mask]))
            oof203 = float(common.columnwise_logloss(y[oof_mask][:, y_keep], oof[oof_mask][:, y_keep]))
        fold_losses = [r["outer_logloss"] for r in fold_rows]
        total_sec = time.time() - t_cfg
        row = {
            "model": model,
            "config_id": config["id"],
            "train_overrides": json.dumps(config.get("train", {}), ensure_ascii=False),
            "arch_overrides": json.dumps(config.get("arch", {}), ensure_ascii=False),
            "oof_logloss_206": oof206,
            "oof_logloss_203_excl_dominant": oof203,
            "fold_mean": float(np.mean(fold_losses)),
            "fold_std": float(np.std(fold_losses)),
            "n_params": int(n_params or 0),
            "total_seconds": round(total_sec, 2),
            "rounds": ",".join(map(str, args.rounds)),
            "is_best": False,
        }
        if config["id"].endswith("_base") and baseline_existing is not None and full:
            ref = float(common.columnwise_logloss(y, baseline_existing))
            row["baseline_ref_oof"] = ref
            row["baseline_delta"] = oof206 - ref
            log(f"baseline check: got={oof206:.6f} existing={ref:.6f} delta={oof206-ref:+.6f}")
        rows.append(row)
        is_best = best is None or oof206 < best["oof206"]
        if is_best:
            best = {
                "config": config,
                "oof206": oof206,
                "oof203": oof203,
                "fold_rows": fold_rows,
                "n_params": int(n_params or 0),
                "total_seconds": total_sec,
                "oof": oof.copy(),
                "test_folds": {k: v.copy() for k, v in test_folds.items()},
            }
        pd.DataFrame(rows).to_csv(model_out / "tuning_results.csv", index=False)
        log(
            f"[{ci+1}/{len(configs)}] {config['id']}: oof206={oof206:.6f} oof203={oof203:.6f} "
            f"fold={np.mean(fold_losses):.6f}±{np.std(fold_losses):.6f} "
            f"params={n_params:,} time={total_sec:.1f}s"
        )

    # Mark and save best.
    df = pd.DataFrame(rows)
    if best is not None:
        df["is_best"] = df["config_id"] == best["config"]["id"]
        df.to_csv(model_out / "tuning_results.csv", index=False)
        best_dir = model_out / "best"
        best_dir.mkdir(parents=True, exist_ok=True)
        best_cfg = best["config"]
        (best_dir / "config.json").write_text(
            json.dumps(
                {
                    "model": model,
                    "config_id": best_cfg["id"],
                    "train_overrides": best_cfg.get("train", {}),
                    "arch_overrides": best_cfg.get("arch", {}),
                    "seed": args.seed,
                    "rounds": args.rounds,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        np.save(best_dir / "oof.npy", best["oof"])
        np.save(best_dir / "oof_sig_id.npy", np.asarray(data["train_sig_id"], dtype=str))
        np.save(best_dir / "test_sig_id.npy", np.asarray(data["test_sig_id"], dtype=str))
        np.save(best_dir / "test_is_trt.npy", data["test_is_trt"])
        test_mean = np.mean([best["test_folds"][k] for k in args.rounds], axis=0).astype(np.float32)
        test_mean[~data["test_is_trt"]] = 0.0
        np.save(best_dir / "test_mean.npy", test_mean)
        for k, v in best["test_folds"].items():
            np.save(best_dir / f"test_fold_{k}.npy", v)
        pd.DataFrame(best["fold_rows"]).to_csv(best_dir / "fold_metrics.csv", index=False)
        metrics = {
            "model": model,
            "config_id": best_cfg["id"],
            "task": "scored_only",
            "n_outputs": N_SCORED,
            "n_params": best["n_params"],
            "oof_logloss": best["oof206"],
            "oof_logloss_excl_dominant": best["oof203"],
            "fold_mean": float(np.mean([r["outer_logloss"] for r in best["fold_rows"]])),
            "fold_std": float(np.std([r["outer_logloss"] for r in best["fold_rows"]])),
            "fold_logloss": [r["outer_logloss"] for r in best["fold_rows"]],
            "total_seconds": round(best["total_seconds"], 2),
            "seed": args.seed,
            "rounds": args.rounds,
            "train_overrides": best_cfg.get("train", {}),
            "arch_overrides": best_cfg.get("arch", {}),
            "config": best_cfg,
        }
        (best_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # Save preprocessing artifacts for the best config.
        if model == "clustered_branch_1dcnn":
            prep_dir = best_dir / "preprocessing" / "cluster"
            prep_dir.mkdir(parents=True, exist_ok=True)
            for k in args.rounds:
                ep.save_cluster_orders(prep_dir, k, cluster_cache[k]["g_order"], cluster_cache[k]["c_order"])
        elif model == "deepinsight_2dcnn":
            prep_dir = best_dir / "preprocessing" / "deepinsight"
            prep_dir.mkdir(parents=True, exist_ok=True)
            arch = best_cfg.get("arch", {})
            key = (
                int(arch.get("pca_components", 50)),
                float(arch.get("perplexity", 30.0)),
                int(arch.get("img_size", 32)),
                str(arch.get("tsne_metric", "cosine")),
                str(arch.get("embed_method", "tsne")),
                int(args.seed),
            )
            if key in deep_cache:
                for k in args.rounds:
                    ep.save_deepinsight_artifacts(prep_dir, k, deep_cache[key])
        log(f"BEST {model}: {best_cfg['id']} oof206={best['oof206']:.6f} oof203={best['oof203']:.6f}")

    # Summary for this model.
    base_row = df[df["config_id"].str.endswith("_base")].iloc[0] if (df["config_id"].str.endswith("_base")).any() else None
    best_row = df.loc[df["oof_logloss_206"].idxmin()]
    print(
        f"\n=== {model} ===\n"
        f"baseline {base_row['config_id'] if base_row is not None else '?'}: "
        f"{base_row['oof_logloss_206'] if base_row is not None else float('nan'):.6f} -> "
        f"best {best_row['config_id']}: {best_row['oof_logloss_206']:.6f} "
        f"(delta {best_row['oof_logloss_206'] - (base_row['oof_logloss_206'] if base_row is not None else best_row['oof_logloss_206']):+.6f})",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hyperparameter search for 7 MoA models")
    parser.add_argument("--models", default="all")
    parser.add_argument("--rounds", default="0,1,2,3,4")
    parser.add_argument("--out-dir", default="results/hpo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config-limit", type=int, default=None)
    parser.add_argument("--epochs-override", type=int, default=None)
    parser.add_argument("--patience-override", type=int, default=None)
    args = parser.parse_args(argv)

    args.rounds = sorted(set(int(x.strip()) for x in args.rounds.split(",") if x.strip()))
    if any(k < 0 or k > 4 for k in args.rounds):
        raise ValueError("rounds must be in 0..4")
    if args.models == "all":
        model_names = MODEL_ORDER
    else:
        model_names = [x.strip() for x in args.models.split(",") if x.strip()]
        unknown = set(model_names) - set(MODEL_ORDER)
        if unknown:
            raise ValueError(f"unknown models: {sorted(unknown)}")
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir = str(out_dir)

    device = base.get_device()
    data = ep.load_extra_data(folds_file=FOLDS_FILE)
    for model in model_names:
        run_model(model, args, data, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Evaluate the best tuned configs on held-out split schemes (D+ / E).

The tuning itself selects the best config on folds_drug_group.  This script
takes results/hpo/<model>/best/config.json and runs the same config on other
split schemes, so the improvement can be checked for transfer rather than
being trusted as best-of-N on the tuning split.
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
import train_split_sweep as base
import tune_models as tune

ROOT = Path(__file__).resolve().parents[1]
N_SCORED = common.N_SCORED
SPLIT_FILES = {
    "drug_group": ROOT / "data" / "processed" / "folds_drug_group.csv",
    "Dplus": ROOT / "MoA_CV_v1_seed42(1)" / "folds_Dplus.csv",
    "E": ROOT / "MoA_CV_v1_seed42(1)" / "folds_E.csv",
}
MODEL_ORDER = tune.MODEL_ORDER


def load_best_config(model: str, hpo_dir: Path) -> dict:
    path = hpo_dir / model / "best" / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing tuned best config: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_cfg(model: str, config: dict) -> common.TrainConfig:
    base_cfg = base.existing_config(model) if model in tune.EXISTING else base.extra_config()
    values = asdict(base_cfg)
    values.update(config.get("train_overrides", {}))
    return common.TrainConfig(**values)


def run_one(model: str, split: str, config: dict, data: dict, device: torch.device, seed: int, out_base: Path) -> None:
    folds = data["folds"]
    y = data["y"]
    y_keep = base.dominant_keep_mask(folds, y)
    n_trt = len(y)
    n_test = len(data["test_sig_id"])
    cfg = build_cfg(model, config)
    out_dir = out_base / "verify" / split / model
    out_dir.mkdir(parents=True, exist_ok=True)
    log = base.Logger(out_dir / "run.log")
    log(f"verify model={model} split={split} config={config.get('config_id')} seed={seed}")

    oof = np.full((n_trt, N_SCORED), np.nan, dtype=np.float32)
    oof_mask = np.zeros(n_trt, dtype=bool)
    test_folds: dict[int, np.ndarray] = {}
    fold_rows: list[dict] = []
    cluster_cache: dict[int, dict] = {}
    deep_cache: dict[tuple, dict] = {}
    n_params: int | None = None
    total_prep = total_train = total_infer = 0.0
    t0 = time.time()

    for k in range(5):
        role = folds[f"round_{k}"].to_numpy()
        fit_mask = role == "fit"
        int_mask = role == "internal_val"
        out_mask = role == "outer_val"
        if not (fit_mask.any() and int_mask.any() and out_mask.any()):
            raise ValueError(f"{split} round_{k} has empty role")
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
            arch = config.get("arch_overrides", {})
            key = (
                int(arch.get("pca_components", 50)),
                float(arch.get("perplexity", 30.0)),
                int(arch.get("img_size", 32)),
                str(arch.get("tsne_metric", "cosine")),
                str(arch.get("embed_method", "tsne")),
                int(seed),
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

        common.set_seed(seed)
        config_for_model = {
            "id": config.get("config_id", "best"),
            "train": config.get("train_overrides", {}),
            "arch": config.get("arch_overrides", {}),
        }
        model_obj = tune.build_model_for_config(model, X_all.shape[1], N_SCORED, cfg, config_for_model, fold_state)
        model_obj = model_obj.to(device)
        if n_params is None:
            n_params = tune.count_parameters(model_obj)
        t_train = time.time()
        model_obj, hist, best_int, epochs_run = common.train_model(
            model_obj, X_all[fit_mask], y[fit_mask],
            X_all[int_mask], y[int_mask],
            cfg, device, n_eval_cols=N_SCORED, seed=seed,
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

    if not oof_mask.all():
        raise ValueError(f"{split}/{model}: incomplete OOF coverage")
    oof206 = float(common.columnwise_logloss(y, oof))
    oof203 = float(common.columnwise_logloss(y[:, y_keep], oof[:, y_keep]))
    test_mean = np.mean([test_folds[k] for k in range(5)], axis=0).astype(np.float32)
    test_mean[~data["test_is_trt"]] = 0.0
    if not np.isfinite(oof).all() or not np.isfinite(test_mean).all():
        raise ValueError("NaN/inf in verify output")
    np.save(out_dir / "oof.npy", oof)
    np.save(out_dir / "oof_sig_id.npy", np.asarray(data["train_sig_id"], dtype=str))
    np.save(out_dir / "test_mean.npy", test_mean)
    np.save(out_dir / "test_sig_id.npy", np.asarray(data["test_sig_id"], dtype=str))
    np.save(out_dir / "test_is_trt.npy", data["test_is_trt"])
    for k, v in test_folds.items():
        np.save(out_dir / f"test_fold_{k}.npy", v)
    pd.DataFrame(fold_rows).to_csv(out_dir / "fold_metrics.csv", index=False)
    metrics = {
        "model": model,
        "split": split,
        "config_id": config.get("config_id"),
        "seed": seed,
        "n_params": int(n_params or 0),
        "oof_logloss": oof206,
        "oof_logloss_excl_dominant": oof203,
        "fold_mean": float(np.mean([r["outer_logloss"] for r in fold_rows])),
        "fold_std": float(np.std([r["outer_logloss"] for r in fold_rows])),
        "fold_logloss": [r["outer_logloss"] for r in fold_rows],
        "total_preprocess_seconds": round(total_prep, 2),
        "total_train_seconds": round(total_train, 2),
        "total_infer_seconds": round(total_infer, 2),
        "total_seconds": round(time.time() - t0, 2),
        "train_overrides": config.get("train_overrides", {}),
        "arch_overrides": config.get("arch_overrides", {}),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"DONE {split}/{model}: OOF={oof206:.6f} OOF203={oof203:.6f} total={metrics['total_seconds']:.1f}s")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify tuned configs on D+/E")
    parser.add_argument("--models", default="all")
    parser.add_argument("--splits", default="Dplus,E")
    parser.add_argument("--hpo-dir", default="results/hpo")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    hpo_dir = Path(args.hpo_dir)
    if not hpo_dir.is_absolute():
        hpo_dir = ROOT / hpo_dir
    model_names = MODEL_ORDER if args.models == "all" else [x.strip() for x in args.models.split(",") if x.strip()]
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    unknown = set(splits) - set(SPLIT_FILES)
    if unknown:
        raise ValueError(f"unknown splits: {sorted(unknown)}")
    device = base.get_device()
    for split in splits:
        data = ep.load_extra_data(folds_file=SPLIT_FILES[split])
        for model in model_names:
            config = load_best_config(model, hpo_dir)
            run_one(model, split, config, data, device, args.seed, hpo_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

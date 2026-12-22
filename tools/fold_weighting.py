#!/usr/bin/env python3
"""Compare equal vs data-size-weighted five-fold test averaging.

OOF is per-sample and cannot be re-weighted; the only place fold weights apply
is the final test prediction ensemble.  For each model and split we compute:
  * equal mean        : (1/5) sum_k test_fold_k
  * fit-size weighted : sum_k w_k * test_fold_k, w_k = n_fit_k / sum n_fit
  * outer-size weighted: same with w_k = n_outer_k / sum n_outer
and compare the resulting test predictions.  We also compare the simple mean
of fold losses with the sample-weighted OOF (which equals the outer-size
weighted mean of fold losses).

Splits:
  * drug_group: 7 models, OOF/test folds from results/preds and results/extra_models
  * Dplus / E : 7 models, OOF/test folds from results/split_sweep/<split>/<model>
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "fold_weighting"
MODELS = [
    "lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn",
    "clustered_branch_1dcnn", "deepinsight_2dcnn",
]
EXISTING = {"lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn"}
SPLITS = {
    "drug_group": ROOT / "data" / "processed" / "folds_drug_group.csv",
    "Dplus": ROOT / "MoA_CV_v1_seed42(1)" / "folds_Dplus.csv",
    "E": ROOT / "MoA_CV_v1_seed42(1)" / "folds_E.csv",
}
SPLIT_LABELS = {"drug_group": "drug_group", "Dplus": "D+", "E": "E"}


def columnwise_logloss(y: np.ndarray, p: np.ndarray, eps: float = 1e-15) -> float:
    p = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    y = y.astype(np.float64)
    ll = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return float(ll.mean(axis=0).mean())


def paths_for(split: str, model: str):
    if split == "drug_group":
        if model in EXISTING:
            return (
                RES / "preds" / f"{model}_oof.npy",
                [RES / "preds" / f"{model}_test_fold{k}.npy" for k in range(5)],
                RES / "preds" / f"{model}_test_mean.npy",
            )
        return (
            RES / "extra_models" / model / "oof.npy",
            [RES / "extra_models" / model / f"test_fold_{k}.npy" for k in range(5)],
            RES / "extra_models" / model / "test_mean.npy",
        )
    base = RES / "split_sweep" / split / model
    return (
        base / "oof.npy",
        [base / f"test_fold_{k}.npy" for k in range(5)],
        base / "test_mean.npy",
    )


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    targets = pd.read_csv(ROOT / "data" / "processed" / "trt_targets_scored.csv")
    label_cols = [c for c in targets.columns if c != "sig_id"]
    y = targets[label_cols].to_numpy(np.float32)
    test = pd.read_csv(ROOT / "lish-moa" / "test_features.csv")
    is_trt = (test["cp_type"].to_numpy() == "trt_cp")
    ss = pd.read_csv(ROOT / "lish-moa" / "sample_submission.csv")

    all_rows = []
    all_weights = []
    for split, folds_path in SPLITS.items():
        folds = pd.read_csv(folds_path)
        n_fit = np.array([(folds[f"round_{k}"] == "fit").sum() for k in range(5)], dtype=np.float64)
        n_outer = np.array([(folds[f"round_{k}"] == "outer_val").sum() for k in range(5)], dtype=np.float64)
        w_fit = n_fit / n_fit.sum()
        w_outer = n_outer / n_outer.sum()
        split_dir = OUT / split
        split_dir.mkdir(parents=True, exist_ok=True)
        weight_rows = []
        for k in range(5):
            weight_rows.append(
                {
                    "split": split,
                    "fold": k,
                    "n_fit": int(n_fit[k]),
                    "n_outer": int(n_outer[k]),
                    "w_fit": float(w_fit[k]),
                    "w_outer": float(w_outer[k]),
                }
            )
        all_weights.extend(weight_rows)
        pd.DataFrame(weight_rows).to_csv(split_dir / "weights.csv", index=False)
        print(f"\n=== {SPLIT_LABELS[split]} fold weights ===")
        print(pd.DataFrame(weight_rows).to_string(index=False, float_format=lambda v: f"{v:.8f}"))

        for model in MODELS:
            oof_path, fold_paths, mean_path = paths_for(split, model)
            if not oof_path.is_file() or not all(p.is_file() for p in fold_paths):
                print(f"[skip] {split}/{model}: missing OOF or fold test predictions")
                continue
            oof = np.load(oof_path)
            fold_tests = [np.load(p).astype(np.float32) for p in fold_paths]
            if oof.shape != (len(y), 206) or any(t.shape != (len(ss), 206) for t in fold_tests):
                raise ValueError(f"{split}/{model}: unexpected shape")
            for t in fold_tests:
                t[~is_trt] = 0.0

            fold_losses = []
            for k in range(5):
                mask = (folds[f"round_{k}"] == "outer_val").to_numpy()
                fold_losses.append(columnwise_logloss(y[mask], oof[mask]))
            oof_ll = columnwise_logloss(y, oof)
            fold_mean = float(np.mean(fold_losses))
            fold_weighted_outer = float(np.sum(n_outer * np.array(fold_losses)) / n_outer.sum())

            test_equal = np.mean(np.stack(fold_tests, axis=0), axis=0).astype(np.float32)
            test_w_fit = np.tensordot(w_fit.astype(np.float32), np.stack(fold_tests, axis=0), axes=(0, 0)).astype(np.float32)
            test_w_outer = np.tensordot(w_outer.astype(np.float32), np.stack(fold_tests, axis=0), axes=(0, 0)).astype(np.float32)
            test_equal[~is_trt] = 0.0
            test_w_fit[~is_trt] = 0.0
            test_w_outer[~is_trt] = 0.0
            saved_mean = np.load(mean_path) if mean_path.is_file() else None
            mean_diff = float(np.abs(test_equal - saved_mean).max()) if saved_mean is not None else float("nan")

            def diff_stats(a: np.ndarray, b: np.ndarray) -> dict:
                d = np.abs(a.astype(np.float64) - b.astype(np.float64))
                return {
                    "max_abs_diff": float(d.max()),
                    "mean_abs_diff": float(d.mean()),
                    "mean_row_max_abs_diff": float(d.max(axis=1).mean()),
                    "pct_entries_gt_1e-6": float((d > 1e-6).mean() * 100.0),
                    "corr": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
                }

            d_fit = diff_stats(test_equal, test_w_fit)
            d_outer = diff_stats(test_equal, test_w_outer)
            model_out = split_dir / model
            model_out.mkdir(parents=True, exist_ok=True)
            np.save(model_out / "test_equal.npy", test_equal)
            np.save(model_out / "test_weighted_fit.npy", test_w_fit)
            np.save(model_out / "test_weighted_outer.npy", test_w_outer)
            np.save(model_out / "test_sig_id.npy", ss["sig_id"].to_numpy())
            if model == "proj_1dcnn":
                for tag, arr in (("equal", test_equal), ("weighted_fit", test_w_fit), ("weighted_outer", test_w_outer)):
                    sub = pd.DataFrame(arr, columns=label_cols)
                    sub.insert(0, "sig_id", ss["sig_id"].to_numpy())
                    sub.to_csv(model_out / f"submission_{tag}.csv", index=False)
            metrics = {
                "model": model,
                "split": split,
                "oof_logloss_206": oof_ll,
                "fold_logloss": fold_losses,
                "fold_mean_unweighted": fold_mean,
                "fold_mean_weighted_outer": fold_weighted_outer,
                "fold_mean_minus_oof": fold_mean - oof_ll,
                "test_equal_vs_saved_mean_max_abs_diff": mean_diff,
                "fit_weighted_vs_equal": d_fit,
                "outer_weighted_vs_equal": d_outer,
                "weights": {
                    "n_fit": n_fit.tolist(), "w_fit": w_fit.tolist(),
                    "n_outer": n_outer.tolist(), "w_outer": w_outer.tolist(),
                },
            }
            (model_out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
            all_rows.append(
                {
                    "split": split,
                    "model": model,
                    "oof206": oof_ll,
                    "fold_mean": fold_mean,
                    "fold_weighted_outer": fold_weighted_outer,
                    "fit_weighted_max_abs_diff": d_fit["max_abs_diff"],
                    "fit_weighted_mean_abs_diff": d_fit["mean_abs_diff"],
                    "fit_weighted_pct_gt_1e-6": d_fit["pct_entries_gt_1e-6"],
                    "fit_weighted_corr": d_fit["corr"],
                    "outer_weighted_max_abs_diff": d_outer["max_abs_diff"],
                    "outer_weighted_mean_abs_diff": d_outer["mean_abs_diff"],
                    "test_equal_vs_saved_mean_max_abs_diff": mean_diff,
                }
            )

    summary = pd.DataFrame(all_rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(all_weights).to_csv(OUT / "weights.csv", index=False)
    print("\n=== fold weighting summary ===")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.8f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Fast independent feature-preprocessing probe for the 4+1 protocol (v4).

Purpose
-------
Before the full v4 feature cache exists, compare candidate feature sets for the
``4+1`` protocol (4 train folds / 1 held-out fold used for both early stopping
and scoring) on the ``E`` split first and ``drug_group`` second.

For every fold the transforms are fitted on the fit rows only (``outer_fold != k``)
and reused across all models and variants:

    StandardScaler(g/c), QuantileTransformer(normal, g/c),
    PCA(raw g 200, raw c 40, std g 50, std c 15, rg g 50, rg c 15),
    row stats (mean/std/min/max/skew/kurtosis of raw g and c) + their scaler.

PCA uses ``svd_solver="covariance_eigh"`` by default: it is the exact
covariance-eigendecomposition PCA (mathematically equivalent to ``full`` SVD,
same component signs) but ~100x faster on 17.5k x 772.  Standardized scores
differ from the ``full`` solver by ~1e-5 on average / ~1e-3 max, which lets the
``std_pca_stats`` baseline reproduce the cached-feature numbers to ~1e-5.
Pass ``--pca-solver full`` for a bit-exact SVD check on a subset.

Variants (fit on fit rows, applied to all train rows and test rows)
-------------------------------------------------------------------
``std_pca_stats``  953 = [g_std, c_std, cond, pca_g_std(50), pca_c_std(15), stats]  (baseline)
``raw_pca``         69 = [pca_g_raw(50), pca_c_raw(15), cond]
``raw_pca_stats``   81 = [pca_g_raw(50), pca_c_raw(15), stats, cond]
``std_pca``         69 = [pca_g_std(50), pca_c_std(15), cond]
``rg_pca``          69 = [pca_g_rg(50), pca_c_rg(15), cond]   (RG = rank-gauss / QuantileTransformer(normal))
``raw``            876 = [g_raw, c_raw, cond]
``raw_pca256_stats`` 256 = [pca_g_raw(200), pca_c_raw(40), stats, cond]
``raw_pca_nostd``   69 = [pca_g_raw(50), pca_c_raw(15), cond] with unstandardized scores
``rg``             876 = [g_rg, c_rg, cond]
``raw_pca_g100_c20`` 124 = [pca_g_raw(100), pca_c_raw(20), cond]

PCA scores are standardized on fit rows unless the variant name says ``nostd``.
Row stats are computed on RAW g/c and standardized on fit rows (matches the
existing 953d pipeline).  Feature order is irrelevant for lr/mlp/res_mlp/proj_1dcnn
(all are permutation-equivariant in the input columns).

Models
------
``mlp``, ``proj_1dcnn``, ``lr``, ``res_mlp`` with the ``final`` configs from
``src/train_final_handoff.py`` (AdamW, batch 512, plateau, smoothing 0.001).

Outputs
-------
``results/v4_probe/{split}/{variant}/{model}/`` : oof.npy, test_mean.npy,
fold_metrics.csv, metrics.json (full 5-fold runs).
``results/v4_probe/summary.csv``, ``pivot_206_{split}.csv``,
``pivot_203_{split}.csv``, ``delta_206_{split}.csv``, ``README.md``.
Completed runs are skipped on re-invocation unless ``--force`` is given, so the
probe can be run in stages (E first, drug_group later, extra models later).

Examples
--------
    python src/probe_v4.py --splits E --models mlp,proj_1dcnn,lr --variants all
    python src/probe_v4.py --splits drug_group --models mlp,proj_1dcnn,lr --variants all
    python src/probe_v4.py --splits E --models res_mlp --variants core
    python src/probe_v4.py --summary-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import QuantileTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import common  # noqa: E402
import extra_preprocessing as ep  # noqa: E402
import models  # noqa: E402
import train_split_sweep as base  # noqa: E402
from train_final_handoff import build_cfg  # noqa: E402
from train_loss_experiments import WeightedSmoothedBCE  # noqa: E402

N_SCORED = common.N_SCORED
PROTOCOL = "valtest_4train_1val_test"
CONFIG_SET = "final"
SPLIT_FILES = {
    "E": ROOT / "MoA_CV_v1_seed42(1)" / "folds_E.csv",
    "drug_group": ROOT / "data" / "processed" / "folds_drug_group.csv",
    "Dplus": ROOT / "MoA_CV_v1_seed42(1)" / "folds_Dplus.csv",
}
SPLIT_ORDER = ["E", "drug_group", "Dplus"]
MODEL_ORDER = ["mlp", "proj_1dcnn", "lr", "res_mlp"]
# Known AdamW 4+1 numbers for the 953d baseline (cached features, full-SVD PCA).
KNOWN_BASELINE = {
    "E": ROOT / "results" / "final_E" / "adamw" / "summary.csv",
    "drug_group": ROOT / "results" / "final_4plus1" / "adamw" / "summary.csv",
}

# variant -> (n_features, description)
VARIANTS: dict[str, tuple[int, str]] = {
    "std_pca_stats": (953, "[g_std(772), c_std(100), cond(4), pca_g_std(50), pca_c_std(15), stats(12)]"),
    "raw_pca": (69, "[pca_g_raw(50), pca_c_raw(15), cond(4)]"),
    "raw_pca_stats": (81, "[pca_g_raw(50), pca_c_raw(15), stats(12), cond(4)]"),
    "std_pca": (69, "[pca_g_std(50), pca_c_std(15), cond(4)]"),
    "rg_pca": (69, "[pca_g_rg(50), pca_c_rg(15), cond(4)]"),
    "raw": (876, "[g_raw(772), c_raw(100), cond(4)]"),
    "raw_pca256_stats": (256, "[pca_g_raw(200), pca_c_raw(40), stats(12), cond(4)]"),
    "raw_pca_nostd": (69, "[pca_g_raw(50), pca_c_raw(15), cond(4)] (scores not standardized)"),
    "rg": (876, "[g_rg(772), c_rg(100), cond(4)]"),
    "raw_pca_g100_c20": (124, "[pca_g_raw(100), pca_c_raw(20), cond(4)]"),
}
CORE_VARIANTS = [
    "std_pca_stats", "raw_pca", "raw_pca_stats", "std_pca", "rg_pca", "raw", "raw_pca256_stats",
]
EXTRA_VARIANTS = ["raw_pca_nostd", "rg", "raw_pca_g100_c20"]
ALL_VARIANTS = CORE_VARIANTS + EXTRA_VARIANTS


# --------------------------------------------------------------------------- #
# Feature engineering (fit on fit rows only)
# --------------------------------------------------------------------------- #
def row_stats(matrix: np.ndarray) -> np.ndarray:
    """Row-wise mean/std/min/max/skew/kurtosis, matching build_features.py."""
    values = matrix.astype(np.float64, copy=False)
    out = np.column_stack(
        [
            values.mean(axis=1),
            values.std(axis=1),
            values.min(axis=1),
            values.max(axis=1),
            stats.skew(values, axis=1),
            stats.kurtosis(values, axis=1),
        ]
    )
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _pca_fit_transform(
    X_fit: np.ndarray,
    X_all: np.ndarray,
    X_test: np.ndarray,
    n_components: int,
    solver: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    pca = PCA(n_components=n_components, svd_solver=solver, random_state=seed)
    pca.fit(X_fit)
    z = pca.transform(X_all).astype(np.float32)
    zt = pca.transform(X_test).astype(np.float32)
    evr = float(np.sum(pca.explained_variance_ratio_))
    return z, zt, evr


def _std_scores(
    z: np.ndarray, zt: np.ndarray, fit_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler().fit(z[fit_mask])
    return scaler.transform(z).astype(np.float32), scaler.transform(zt).astype(np.float32)


def build_fold_variants(
    data: dict,
    fit_mask: np.ndarray,
    variants: list[str],
    seed: int,
    pca_solver: str,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict]:
    """Fit all transforms on fit rows and assemble the requested variants."""
    g, c = data["g_train"], data["c_train"]
    g_test, c_test = data["g_test"], data["c_test"]
    cond, cond_test = data["cond_train"], data["cond_test"]
    need = {
        "std": any(v in ("std_pca_stats", "std_pca") for v in variants),
        "raw": "raw" in variants,
        "rg": any(v in ("rg", "rg_pca") for v in variants),
        "stats": any(v in ("std_pca_stats", "raw_pca_stats", "raw_pca256_stats") for v in variants),
        "raw_pca": any(v.startswith("raw_pca") for v in variants),
    }
    info: dict = {"pca_explained": {}}

    g_std = c_std = g_std_test = c_std_test = None
    if need["std"]:
        g_std, c_std, g_std_test, c_std_test = ep.standardize_fold(g, c, g_test, c_test, fit_mask)

    stats_tr = stats_te = None
    if need["stats"]:
        st = np.hstack([row_stats(g), row_stats(c)]).astype(np.float32)
        st_te = np.hstack([row_stats(g_test), row_stats(c_test)]).astype(np.float32)
        scaler = StandardScaler().fit(st[fit_mask])
        stats_tr = scaler.transform(st).astype(np.float32)
        stats_te = scaler.transform(st_te).astype(np.float32)

    g_rg = c_rg = g_rg_test = c_rg_test = None
    if need["rg"]:
        qt_g = QuantileTransformer(
            n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=seed
        ).fit(g[fit_mask])
        qt_c = QuantileTransformer(
            n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=seed
        ).fit(c[fit_mask])
        g_rg = qt_g.transform(g).astype(np.float32)
        c_rg = qt_c.transform(c).astype(np.float32)
        g_rg_test = qt_g.transform(g_test).astype(np.float32)
        c_rg_test = qt_c.transform(c_test).astype(np.float32)

    # ---- PCA blocks ----
    pg_std = pg_std_te = pc_std = pc_std_te = None
    if need["std"]:
        pg_std, pg_std_te, info["pca_explained"]["std_g50"] = _pca_fit_transform(
            g_std[fit_mask], g_std, g_std_test, 50, pca_solver, seed
        )
        pg_std, pg_std_te = _std_scores(pg_std, pg_std_te, fit_mask)
        pc_std, pc_std_te, info["pca_explained"]["std_c15"] = _pca_fit_transform(
            c_std[fit_mask], c_std, c_std_test, 15, pca_solver, seed
        )
        pc_std, pc_std_te = _std_scores(pc_std, pc_std_te, fit_mask)

    pg_rg = pg_rg_te = pc_rg = pc_rg_te = None
    if need["rg"]:
        pg_rg, pg_rg_te, info["pca_explained"]["rg_g50"] = _pca_fit_transform(
            g_rg[fit_mask], g_rg, g_rg_test, 50, pca_solver, seed
        )
        pg_rg, pg_rg_te = _std_scores(pg_rg, pg_rg_te, fit_mask)
        pc_rg, pc_rg_te, info["pca_explained"]["rg_c15"] = _pca_fit_transform(
            c_rg[fit_mask], c_rg, c_rg_test, 15, pca_solver, seed
        )
        pc_rg, pc_rg_te = _std_scores(pc_rg, pc_rg_te, fit_mask)

    zg = zg_te = zc = zc_te = None
    zg_std = zg_std_te = zc_std = zc_std_te = None
    if need["raw_pca"]:
        # One fit per block, then slice: PCA components are ordered, and the
        # per-column StandardScaler of the first k scores does not depend on
        # later columns.
        ng = 200 if "raw_pca256_stats" in variants else (100 if "raw_pca_g100_c20" in variants else 50)
        nc = 40 if "raw_pca256_stats" in variants else (20 if "raw_pca_g100_c20" in variants else 15)
        zg, zg_te, info["pca_explained"][f"raw_g{ng}"] = _pca_fit_transform(
            g[fit_mask], g, g_test, ng, pca_solver, seed
        )
        zc, zc_te, info["pca_explained"][f"raw_c{nc}"] = _pca_fit_transform(
            c[fit_mask], c, c_test, nc, pca_solver, seed
        )
        zg_std, zg_std_te = _std_scores(zg, zg_te, fit_mask)
        zc_std, zc_std_te = _std_scores(zc, zc_te, fit_mask)

    # ---- assemble requested variants ----
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for v in variants:
        if v == "std_pca_stats":
            parts = [g_std, c_std, cond, pg_std, pc_std, stats_tr]
            parts_te = [g_std_test, c_std_test, cond_test, pg_std_te, pc_std_te, stats_te]
        elif v == "raw_pca":
            parts = [zg_std[:, :50], zc_std[:, :15], cond]
            parts_te = [zg_std_te[:, :50], zc_std_te[:, :15], cond_test]
        elif v == "raw_pca_stats":
            parts = [zg_std[:, :50], zc_std[:, :15], stats_tr, cond]
            parts_te = [zg_std_te[:, :50], zc_std_te[:, :15], stats_te, cond_test]
        elif v == "std_pca":
            parts = [pg_std, pc_std, cond]
            parts_te = [pg_std_te, pc_std_te, cond_test]
        elif v == "rg_pca":
            parts = [pg_rg, pc_rg, cond]
            parts_te = [pg_rg_te, pc_rg_te, cond_test]
        elif v == "raw":
            parts = [g, c, cond]
            parts_te = [g_test, c_test, cond_test]
        elif v == "raw_pca256_stats":
            parts = [zg_std[:, :200], zc_std[:, :40], stats_tr, cond]
            parts_te = [zg_std_te[:, :200], zc_std_te[:, :40], stats_te, cond_test]
        elif v == "raw_pca_nostd":
            parts = [zg[:, :50], zc[:, :15], cond]
            parts_te = [zg_te[:, :50], zc_te[:, :15], cond_test]
        elif v == "rg":
            parts = [g_rg, c_rg, cond]
            parts_te = [g_rg_test, c_rg_test, cond_test]
        elif v == "raw_pca_g100_c20":
            parts = [zg_std[:, :100], zc_std[:, :20], cond]
            parts_te = [zg_std_te[:, :100], zc_std_te[:, :20], cond_test]
        else:
            raise ValueError(f"unknown variant: {v}")
        X = np.hstack(parts).astype(np.float32, copy=False)
        X_te = np.hstack(parts_te).astype(np.float32, copy=False)
        expected = VARIANTS[v][0]
        if X.shape[1] != expected or X_te.shape[1] != expected:
            raise ValueError(f"{v}: expected {expected} features, got {X.shape[1]}/{X_te.shape[1]}")
        if not np.isfinite(X).all() or not np.isfinite(X_te).all():
            raise ValueError(f"{v}: non-finite feature values")
        out[v] = (X, X_te)
    return out, info


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
def _make_logger(path: Path):
    def log(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    return log


def _train_one_fold(
    model_name: str,
    variant: str,
    X_all: np.ndarray,
    X_test: np.ndarray,
    y: np.ndarray,
    data: dict,
    fit_mask: np.ndarray,
    val_mask: np.ndarray,
    cfg: common.TrainConfig,
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    """Train one model on one fold; return predictions + fold metrics."""
    common.set_seed(args.seed)
    model = models.build_model(model_name, X_all.shape[1], N_SCORED, cfg).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    loss_fn = WeightedSmoothedBCE(pos_weight=None, smoothing=args.smoothing).to(device)

    t_train = time.time()
    model, hist, best_val, epochs_run = common.train_model(
        model,
        X_all[fit_mask],
        y[fit_mask],
        X_all[val_mask],
        y[val_mask],
        cfg,
        device,
        n_eval_cols=N_SCORED,
        seed=args.seed,
        loss_fn=loss_fn,
    )
    train_sec = time.time() - t_train

    t_infer = time.time()
    val_logits = common.predict_logits(model, torch.as_tensor(X_all[val_mask], device=device))
    val_prob = torch.sigmoid(val_logits[:, :N_SCORED]).cpu().numpy().astype(np.float32)
    test_logits = common.predict_logits(model, torch.as_tensor(X_test, device=device))
    test_prob = torch.sigmoid(test_logits[:, :N_SCORED]).cpu().numpy().astype(np.float32)
    test_prob[~data["test_is_trt"]] = 0.0
    infer_sec = time.time() - t_infer

    if not np.isfinite(val_prob).all() or not np.isfinite(test_prob).all():
        raise ValueError(f"{variant}/{model_name}: NaN/inf prediction")
    if val_prob.shape != (int(val_mask.sum()), N_SCORED):
        raise ValueError(f"{variant}/{model_name}: unexpected val shape {val_prob.shape}")
    if test_prob.shape != (len(data["test_sig_id"]), N_SCORED):
        raise ValueError(f"{variant}/{model_name}: unexpected test shape {test_prob.shape}")
    if not (test_prob[~data["test_is_trt"]] == 0).all():
        raise ValueError(f"{variant}/{model_name}: test ctl rows not zero")

    out_ll = float(common.columnwise_logloss(y[val_mask], val_prob))
    best_epoch = int(np.argmin(hist["internal"])) + 1
    del model, loss_fn, val_logits, test_logits
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "val_prob": val_prob,
        "test_prob": test_prob,
        "fold_row": {
            "val_logloss": out_ll,
            "internal_logloss": float(best_val),
            "best_epoch": best_epoch,
            "epochs_run": int(epochs_run),
            "train_seconds": round(train_sec, 2),
            "infer_seconds": round(infer_sec, 2),
            "n_fit": int(fit_mask.sum()),
            "n_val": int(val_mask.sum()),
            "n_params": n_params,
        },
        "train_sec": train_sec,
        "infer_sec": infer_sec,
        "n_params": n_params,
    }


def _finalize_run(
    state: dict,
    folds: pd.DataFrame,
    y: np.ndarray,
    keep: np.ndarray,
    test_is_trt: np.ndarray,
    args: argparse.Namespace,
    cfg: common.TrainConfig,
    split: str,
    log,
) -> None:
    """Validate, recompute fold losses from OOF, and save one run."""
    variant, model_name = state["variant"], state["model"]
    rounds = args.rounds
    out_dir: Path = state["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    oof = state["oof"]
    n_trt = len(y)
    full = rounds == [0, 1, 2, 3, 4]

    fold_rows = []
    recomputed = []
    for row, k in zip(state["folds"], rounds):
        val_mask = folds["outer_fold"].to_numpy() == k
        ll = float(common.columnwise_logloss(y[val_mask], oof[val_mask]))
        recomputed.append(ll)
        fold_rows.append({"round": k, **row, "recomputed_val_logloss": ll})
    max_diff = max(abs(r["val_logloss"] - r["recomputed_val_logloss"]) for r in fold_rows)
    if max_diff > 1e-7:
        raise ValueError(f"{split}/{variant}/{model_name}: OOF recompute mismatch {max_diff}")
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(out_dir / "fold_metrics.csv", index=False)

    train_total = float(sum(r["train_seconds"] for r in state["folds"]))
    infer_total = float(sum(r["infer_seconds"] for r in state["folds"]))
    # Active train+infer time for this run (shared per-fold preprocessing is
    # reported separately in {split}/preprocess_metrics.csv).
    run_seconds = train_total + infer_total
    fold_mean = float(np.mean(recomputed))
    fold_std = float(np.std(recomputed))
    n_features = int(state["n_features"])
    n_params = int(state["folds"][0]["n_params"])

    if not full:
        partial = {
            "model": model_name,
            "variant": variant,
            "split": split,
            "protocol": PROTOCOL,
            "partial": True,
            "rounds": rounds,
            "n_features": n_features,
            "n_params": n_params,
            "fold_logloss": recomputed,
            "fold_mean": fold_mean,
            "fold_std": fold_std,
            "max_fold_recompute_diff": max_diff,
            "train_seconds": round(train_total, 2),
            "infer_seconds": round(infer_total, 2),
            "total_seconds": round(run_seconds, 2),
            "seed": args.seed,
            "pca_solver": args.pca_solver,
            "smoothing": args.smoothing,
            "config_set": CONFIG_SET,
            "train_config": asdict(cfg),
        }
        (out_dir / "partial_metrics.json").write_text(
            json.dumps(partial, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log(
            f"PARTIAL {split}/{variant}/{model_name}: folds={[round(v, 6) for v in recomputed]} "
            f"({run_seconds:.1f}s)"
        )
        return

    if not np.isfinite(oof).all():
        raise ValueError(f"{split}/{variant}/{model_name}: OOF has NaN/inf")
    if oof.shape != (n_trt, N_SCORED):
        raise ValueError(f"{split}/{variant}/{model_name}: OOF shape {oof.shape}")
    test_mean = (state["test_sum"] / len(rounds)).astype(np.float32)
    test_mean[~test_is_trt] = 0.0
    if not np.isfinite(test_mean).all():
        raise ValueError(f"{split}/{variant}/{model_name}: test_mean has NaN/inf")
    if not (test_mean[~test_is_trt] == 0).all():
        raise ValueError(f"{split}/{variant}/{model_name}: test ctl rows not zero")

    oof206 = float(common.columnwise_logloss(y, oof))
    oof203 = float(common.columnwise_logloss(y[:, keep], oof[:, keep]))

    np.save(out_dir / "oof.npy", oof)
    np.save(out_dir / "test_mean.npy", test_mean)
    metrics = {
        "model": model_name,
        "variant": variant,
        "split": split,
        "protocol": PROTOCOL,
        "optimizer": "adamw",
        "config_set": CONFIG_SET,
        "seed": args.seed,
        "pca_solver": args.pca_solver,
        "smoothing": args.smoothing,
        "n_features": n_features,
        "n_params": n_params,
        "oof_shape": list(oof.shape),
        "test_mean_shape": list(test_mean.shape),
        "oof_finite": bool(np.isfinite(oof).all()),
        "test_mean_finite": bool(np.isfinite(test_mean).all()),
        "test_ctl_rows_zero": bool((test_mean[~test_is_trt] == 0).all()),
        "test_is_trt_count": int(test_is_trt.sum()),
        "oof_logloss": oof206,
        "oof_logloss_excl_dominant": oof203,
        "fold_mean": fold_mean,
        "fold_std": fold_std,
        "fold_logloss": recomputed,
        "max_fold_recompute_diff": max_diff,
        "train_seconds": round(train_total, 2),
        "infer_seconds": round(infer_total, 2),
        "total_seconds": round(run_seconds, 2),
        "rounds": rounds,
        "n_fit_per_fold": [int(r["n_fit"]) for r in state["folds"]],
        "n_val_per_fold": [int(r["n_val"]) for r in state["folds"]],
        "train_config": asdict(cfg),
        "model_config": {"architecture": model_name, "n_features": n_features},
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(
        f"DONE {split}/{variant}/{model_name}: OOF={oof206:.6f} OOF203={oof203:.6f} "
        f"fold={fold_mean:.6f}±{fold_std:.6f} n_params={n_params:,} ({run_seconds:.1f}s)"
    )


# --------------------------------------------------------------------------- #
# Summary / README
# --------------------------------------------------------------------------- #
def _load_known_baseline(split: str) -> dict[str, dict]:
    path = KNOWN_BASELINE.get(split)
    if path is None or not path.is_file():
        return {}
    df = pd.read_csv(path)
    out = {}
    for _, row in df.iterrows():
        out[str(row["model"])] = {
            "oof206": float(row["oof_logloss_206"]),
            "oof203": float(row["oof_logloss_203_excl_dominant"]),
        }
    return out


def collect_rows(out_base: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Scan completed runs, recompute OOF metrics from saved OOF arrays."""
    y, _, _ = common.load_targets()
    rows = []
    keep_by_split: dict[str, np.ndarray] = {}
    for split in SPLIT_ORDER:
        folds_path = SPLIT_FILES.get(split)
        if folds_path is None or not folds_path.is_file():
            continue
        folds = pd.read_csv(folds_path)
        keep = base.dominant_keep_mask(folds, y)
        keep_by_split[split] = keep
        for variant in ALL_VARIANTS:
            for model_name in MODEL_ORDER:
                d = out_base / split / variant / model_name
                if not (d / "metrics.json").is_file() or not (d / "oof.npy").is_file():
                    continue
                m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
                oof = np.load(d / "oof.npy")
                if oof.shape != y.shape or not np.isfinite(oof).all():
                    raise ValueError(f"bad OOF in {d}: {oof.shape}")
                fold_losses = []
                for k in range(5):
                    val_mask = folds["outer_fold"].to_numpy() == k
                    fold_losses.append(float(common.columnwise_logloss(y[val_mask], oof[val_mask])))
                rows.append(
                    {
                        "split": split,
                        "model": model_name,
                        "variant": variant,
                        "n_features": int(m["n_features"]),
                        "oof_logloss_206": float(common.columnwise_logloss(y, oof)),
                        "oof_logloss_203_excl_dominant": float(
                            common.columnwise_logloss(y[:, keep], oof[:, keep])
                        ),
                        "fold_mean": float(np.mean(fold_losses)),
                        "fold_std": float(np.std(fold_losses)),
                        "fold_logloss": json.dumps([round(v, 6) for v in fold_losses]),
                        "train_seconds": float(m.get("train_seconds", float("nan"))),
                        "infer_seconds": float(m.get("infer_seconds", float("nan"))),
                        "total_seconds": float(m.get("total_seconds", float("nan"))),
                        "n_params": int(m.get("n_params", 0)),
                        "seed": int(m.get("seed", 42)),
                        "pca_solver": m.get("pca_solver", "?"),
                        "smoothing": float(m.get("smoothing", 0.001)),
                        "config_set": m.get("config_set", CONFIG_SET),
                        "source": str((d / "oof.npy").relative_to(ROOT)),
                    }
                )
    df = pd.DataFrame(rows)
    if len(df):
        base_rows = df[df["variant"] == "std_pca_stats"].set_index(["split", "model"])
        for col, out_col in (
            ("oof_logloss_206", "delta_206_vs_baseline"),
            ("oof_logloss_203_excl_dominant", "delta_203_vs_baseline"),
        ):
            base_map = base_rows[col].to_dict()
            df[out_col] = [
                row[col] - base_map.get((row["split"], row["model"]), float("nan"))
                for _, row in df.iterrows()
            ]
        order = {s: i for i, s in enumerate(SPLIT_ORDER)}
        vorder = {v: i for i, v in enumerate(ALL_VARIANTS)}
        morder = {m: i for i, m in enumerate(MODEL_ORDER)}
        df["_s"] = df["split"].map(order)
        df["_v"] = df["variant"].map(vorder)
        df["_m"] = df["model"].map(morder)
        df = df.sort_values(["_s", "_v", "_m"]).drop(columns=["_s", "_v", "_m"])
        df = df.reset_index(drop=True)
    return df, keep_by_split


def _md_table(df: pd.DataFrame, index_name: str, value_col: str, float_fmt: str = "{:.6f}") -> str:
    """Markdown table: rows=variants (order kept), cols=models, bold best per column."""
    models = [m for m in MODEL_ORDER if m in set(df["model"])]
    variants = [v for v in ALL_VARIANTS if v in set(df["variant"])]
    pivot = df.pivot(index="variant", columns="model", values=value_col).reindex(index=variants, columns=models)
    best = {m: pivot[m].min() for m in models if pivot[m].notna().any()}
    lines = ["| " + index_name + " | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for v in variants:
        cells = []
        for m in models:
            val = pivot.loc[v, m]
            if pd.isna(val):
                cells.append("—")
            else:
                txt = float_fmt.format(float(val))
                if abs(float(val) - best.get(m, float("nan"))) < 1e-12:
                    txt = f"**{txt}**"
                cells.append(txt)
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _md_delta_table(df: pd.DataFrame, split: str, value_col: str = "delta_206_vs_baseline") -> str:
    models = [m for m in MODEL_ORDER if m in set(df["model"])]
    variants = [v for v in ALL_VARIANTS if v in set(df["variant"])]
    pivot = df.pivot(index="variant", columns="model", values=value_col).reindex(index=variants, columns=models)
    lines = ["| variant | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for v in variants:
        cells = []
        for m in models:
            val = pivot.loc[v, m]
            cells.append("—" if pd.isna(val) else f"{float(val):+.6f}")
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _build_observations(df: pd.DataFrame) -> list[str]:
    """Programmatic observations (refined by hand in README when needed)."""
    obs: list[str] = []
    splits = [s for s in SPLIT_ORDER if s in set(df["split"])]
    for split in splits:
        sub = df[df["split"] == split]
        models = [m for m in MODEL_ORDER if m in set(sub["model"])]
        obs.append(f"**{split}**")
        for m in models:
            s = sub[sub["model"] == m].sort_values("oof_logloss_206")
            if len(s) == 0:
                continue
            b = s[s["variant"] == "std_pca_stats"]
            base_val = float(b["oof_logloss_206"].iloc[0]) if len(b) else float("nan")
            best = s.iloc[0]
            obs.append(
                f"- {m}: best `{best['variant']}` = {float(best['oof_logloss_206']):.6f} "
                f"({float(best['delta_206_vs_baseline']):+.6f} vs baseline); "
                f"baseline = {base_val:.6f}"
            )
        # mean delta across models per variant
        g = sub.dropna(subset=["delta_206_vs_baseline"]).groupby("variant")["delta_206_vs_baseline"].agg(["mean", "count"])
        g = g.reindex([v for v in ALL_VARIANTS if v in g.index])
        if len(g):
            ranked = g.sort_values("mean")
            nonbase = sub[sub["variant"] != "std_pca_stats"]
            wins = int((nonbase["delta_206_vs_baseline"] < 0).sum())
            n_pairs = int(nonbase["delta_206_vs_baseline"].notna().sum())
            obs.append(
                "- mean Δ206 vs baseline across models (negative = better): "
                + ", ".join(f"`{v}` {r['mean']:+.6f}" for v, r in ranked.iterrows())
                + f"; non-baseline variants beat baseline in {wins}/{n_pairs} (split, model) pairs."
            )
    return obs


def write_summary(out_base: Path, log) -> pd.DataFrame | None:
    df, _ = collect_rows(out_base)
    if len(df) == 0:
        log("[summary] no completed runs found; nothing written")
        return None
    df.to_csv(out_base / "summary.csv", index=False)
    for split in SPLIT_ORDER:
        sub = df[df["split"] == split]
        if len(sub) == 0:
            continue
        for col, tag in (("oof_logloss_206", "206"), ("oof_logloss_203_excl_dominant", "203")):
            pivot = sub.pivot(index="variant", columns="model", values=col)
            pivot = pivot.reindex(index=[v for v in ALL_VARIANTS if v in pivot.index],
                                  columns=[m for m in MODEL_ORDER if m in pivot.columns])
            pivot.index.name = "variant"
            pivot.to_csv(out_base / f"pivot_{tag}_{split}.csv")
        if (sub["variant"] == "std_pca_stats").any():
            delta = sub.pivot(index="variant", columns="model", values="delta_206_vs_baseline")
            delta = delta.reindex(index=[v for v in ALL_VARIANTS if v in delta.index],
                                  columns=[m for m in MODEL_ORDER if m in delta.columns])
            delta.index.name = "variant"
            delta.to_csv(out_base / f"delta_206_{split}.csv")

    # ---- README ----
    lines: list[str] = []
    lines.append("# v4 preprocessing probe (4+1 protocol)\n")
    lines.append(
        "Fast independent check of candidate feature sets before the full v4 cache is ready. "
        "Every transform is fitted on the 4 training folds (`outer_fold != k`) and reused for all "
        "models and variants; the held-out fold is used for both early stopping and scoring "
        "(same 4+1 protocol as `src/train_valtest_sweep.py`).\n"
    )
    lines.append(
        f"- Seed: {int(df['seed'].iloc[0])}; smoothing: {float(df['smoothing'].iloc[0])}; "
        f"optimizer: AdamW; config set: `{CONFIG_SET}` (from `src/train_final_handoff.py`); "
        f"PCA solver: `{df['pca_solver'].iloc[0]}`.\n"
        "- Configs: `mlp` hidden=256/lr=1e-3/epochs=80/patience=10; `proj_1dcnn` 64x16/lr=1e-3/epochs=80/patience=10; "
        "`lr` lr=0.03/wd=0.01/epochs=150/patience=25; `res_mlp` hidden=1024/lr=5e-4/epochs=80/patience=10. "
        "Batch 512, plateau scheduler, wd=1e-4 unless noted, loss = `WeightedSmoothedBCE(smoothing=0.001)`.\n"
        "- PCA: `svd_solver=\"covariance_eigh\"` (exact covariance-eigendecomposition PCA, mathematically "
        "equivalent to full SVD with the same component signs). On 17.5k x 772 it is ~0.35 s vs ~5-40 s "
        "for `full`; standardized scores differ from `full` by ~1e-5 mean / ~1.6e-3 max. Use "
        "`--pca-solver full` for a bit-exact SVD run.\n"
        "- OOF206 is the official column-wise log loss; OOF203 excludes dominant labels "
        "(`base.dominant_keep_mask`). Fold losses are recomputed from the saved OOF arrays and match "
        "the training-time values to <1e-7. Test predictions are the 5-fold mean with ctl_vehicle rows zeroed.\n"
    )
    lines.append("\n## Feature variants\n")
    lines.append("| variant | dim | construction |")
    lines.append("|---|---:|---|")
    for v in ALL_VARIANTS:
        if v in set(df["variant"]):
            lines.append(f"| `{v}` | {VARIANTS[v][0]} | {VARIANTS[v][1]} |")
    lines.append(
        "\n`raw` = unscaled raw g/c; `std` = per-feature StandardScaler; `rg` = QuantileTransformer("
        "output_distribution='normal', n_quantiles=1000, fit on fit rows); `stats` = 12 row stats "
        "(mean/std/min/max/skew/kurtosis of raw g and c) standardized on fit rows. "
        "PCA scores are standardized on fit rows unless the variant ends in `nostd`.\n"
    )

    for split in [s for s in SPLIT_ORDER if s in set(df["split"])]:
        sub = df[df["split"] == split]
        models = [m for m in MODEL_ORDER if m in set(sub["model"])]
        lines.append(f"\n## {split}: OOF206 (lower is better)\n")
        lines.append(_md_table(sub, "variant", "oof_logloss_206"))
        lines.append(f"\n### {split}: OOF203 (exclude dominant labels)\n")
        lines.append(_md_table(sub, "variant", "oof_logloss_203_excl_dominant"))
        lines.append(f"\n### {split}: Δ206 vs `std_pca_stats` baseline (same model; negative = better)\n")
        lines.append(_md_delta_table(sub, split))
        # fold mean ± std for best variant per model
        lines.append(f"\n### {split}: fold mean ± std (recomputed from OOF) and runtime\n")
        lines.append("| model | variant | fold mean ± std | OOF206 | train s | infer s |")
        lines.append("|---|---|---|---:|---:|---:|")
        for m in models:
            s = sub[sub["model"] == m].sort_values("oof_logloss_206")
            for _, r in s.head(3).iterrows():
                lines.append(
                    f"| {m} | `{r['variant']}` | {r['fold_mean']:.6f} ± {r['fold_std']:.6f} | "
                    f"{r['oof_logloss_206']:.6f} | {r['train_seconds']:.1f} | {r['infer_seconds']:.1f} |"
                )

    # ---- baseline verification against cached-feature numbers ----
    lines.append("\n## Baseline check: `std_pca_stats` vs known 4+1 AdamW numbers\n")
    lines.append(
        "Known numbers come from the cached 953d features (`results/final_E/adamw/summary.csv`, "
        "`results/final_4plus1/adamw/summary.csv`; full-SVD PCA, cached features). Differences are "
        "expected to be tiny and come from the PCA solver only.\n"
    )
    lines.append("| split | model | known 206 | probe 206 | Δ206 | known 203 | probe 203 | Δ203 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    any_known = False
    for split in [s for s in SPLIT_ORDER if s in set(df["split"])]:
        known = _load_known_baseline(split)
        sub = df[(df["split"] == split) & (df["variant"] == "std_pca_stats")]
        for _, r in sub.iterrows():
            k = known.get(r["model"])
            if k is None:
                continue
            any_known = True
            lines.append(
                f"| {split} | {r['model']} | {k['oof206']:.6f} | {r['oof_logloss_206']:.6f} | "
                f"{r['oof_logloss_206'] - k['oof206']:+.6f} | {k['oof203']:.6f} | "
                f"{r['oof_logloss_203_excl_dominant']:.6f} | "
                f"{r['oof_logloss_203_excl_dominant'] - k['oof203']:+.6f} |"
            )
    if not any_known:
        lines.append("| — | — | — | — | — | — | — | — |")

    lines.append("\n## Observations (auto-generated; see notes below)\n")
    lines.extend(_build_observations(df))
    lines.append(
        "\n## Caveats\n"
        "- Single training seed (42) and a single 4+1 split per setting; differences of ~1e-4 are "
        "within seed noise. The 4+1 protocol is optimistic because early stopping sees the scoring fold.\n"
        "- `covariance_eigh` vs `full` PCA shifts the baseline by ~1e-5; all variants use the same solver, "
        "so the comparison is internally consistent.\n"
        "- Runtime excludes the shared per-fold preprocessing (reported per split in "
        "`preprocess_metrics.csv`). Per-run seconds are train+inference only.\n"
        "- Row stats are computed on raw g/c and standardized on fit rows, matching the existing 953d pipeline. "
        "Feature order for stats variants is `[pca_g, pca_c, stats, cond]`; order is irrelevant for these "
        "models (all are permutation-equivariant in input columns).\n"
    )
    lines.append(
        "\n## Files\n"
        "- `summary.csv`: all completed runs (one row per split × variant × model), with OOF metrics, "
        "fold mean/std, deltas vs baseline, runtimes.\n"
        "- `pivot_206_{split}.csv`, `pivot_203_{split}.csv`, `delta_206_{split}.csv`: wide tables.\n"
        "- `{split}/{variant}/{model}/`: `oof.npy` (21948×206), `test_mean.npy` (3982×206), "
        "`fold_metrics.csv`, `metrics.json`.\n"
        "- `{split}/preprocess_metrics.csv`, `{split}/oof_sig_id.npy`, `{split}/test_sig_id.npy`, "
        "`{split}/test_is_trt.npy`.\n"
        "- `probe.log`: full progress log.\n"
    )
    lines.append(
        "\n## Reproduce\n"
        "```powershell\n"
        ".\\.venv\\Scripts\\python.exe src\\probe_v4.py --splits E --models mlp,proj_1dcnn,lr --variants all\n"
        ".\\.venv\\Scripts\\python.exe src\\probe_v4.py --splits drug_group --models mlp,proj_1dcnn,lr --variants all\n"
        ".\\.venv\\Scripts\\python.exe src\\probe_v4.py --summary-only\n"
        "```\n"
    )
    (out_base / "README.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"[summary] wrote {out_base / 'summary.csv'} ({len(df)} runs) and README.md")
    return df


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_variants(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(ALL_VARIANTS)
    if raw.strip().lower() == "core":
        return list(CORE_VARIANTS)
    variants = [v.strip() for v in raw.split(",") if v.strip()]
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise ValueError(f"unknown variants: {sorted(unknown)}; choose from {list(VARIANTS)}")
    # keep canonical order, no duplicates
    return [v for v in ALL_VARIANTS if v in set(variants)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fast feature-preprocessing probe for the 4+1 protocol")
    parser.add_argument("--splits", default="E", help="comma list: E,drug_group,Dplus")
    parser.add_argument("--models", default="mlp,proj_1dcnn,lr", help="comma list: mlp,proj_1dcnn,lr,res_mlp")
    parser.add_argument("--variants", default="all", help="'core', 'all', or comma list of variant names")
    parser.add_argument("--rounds", default="0,1,2,3,4")
    parser.add_argument("--out-dir", default="results/v4_probe")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoothing", type=float, default=0.001)
    parser.add_argument(
        "--pca-solver", default="covariance_eigh", choices=("covariance_eigh", "full", "randomized")
    )
    parser.add_argument("--force", action="store_true", help="retrain runs that already have metrics.json")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--no-summary", action="store_true", help="skip summary/README writing")
    args = parser.parse_args(argv)

    args.rounds = sorted(set(int(x.strip()) for x in args.rounds.split(",") if x.strip()))
    if any(k < 0 or k > 4 for k in args.rounds):
        raise ValueError("rounds must be in 0..4")
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    for s in splits:
        if s not in SPLIT_FILES:
            raise ValueError(f"unknown split: {s}")
    splits = [s for s in SPLIT_ORDER if s in set(splits)]  # canonical order, E first
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = set(model_names) - set(MODEL_ORDER)
    if unknown:
        raise ValueError(f"unknown models: {sorted(unknown)}")
    model_names = [m for m in MODEL_ORDER if m in set(model_names)]
    variants = parse_variants(args.variants)

    out_base = Path(args.out_dir)
    if not out_base.is_absolute():
        out_base = ROOT / out_base
    out_base.mkdir(parents=True, exist_ok=True)
    log = _make_logger(out_base / "probe.log")
    log(
        f"probe start: splits={splits} models={model_names} variants={variants} rounds={args.rounds} "
        f"seed={args.seed} solver={args.pca_solver} smoothing={args.smoothing} out={out_base}"
    )

    if args.summary_only:
        write_summary(out_base, log)
        return 0

    t_all = time.time()
    device = base.get_device()
    cfgs = {m: build_cfg(m, CONFIG_SET) for m in model_names}
    for m in model_names:
        c = cfgs[m]
        log(
            f"cfg {m}: lr={c.lr} wd={c.weight_decay} dropout={c.dropout} hidden={c.hidden} "
            f"epochs={c.epochs} patience={c.patience} batch={c.batch_size} proj={c.proj_channels}x{c.proj_length}"
        )

    for split in splits:
        folds_path = SPLIT_FILES[split]
        if not folds_path.is_file():
            log(f"[warn] missing folds {folds_path}; skipping {split}")
            continue
        data = ep.load_extra_data(folds_file=folds_path)
        folds = data["folds"]
        y = data["y"]
        keep = base.dominant_keep_mask(folds, y)
        n_trt, n_test = len(y), len(data["test_sig_id"])
        log(
            f"[{split}] loaded: n_trt={n_trt} n_test={n_test} "
            f"test_trt={int(data['test_is_trt'].sum())} keep={int(keep.sum())}/{len(keep)}"
        )

        pending: list[tuple[str, str]] = []
        for variant in variants:
            for model_name in model_names:
                d = out_base / split / variant / model_name
                if not args.force and (d / "metrics.json").is_file() and args.rounds == [0, 1, 2, 3, 4]:
                    log(f"[{split}] skip completed {variant}/{model_name}")
                    continue
                pending.append((variant, model_name))
        if not pending:
            log(f"[{split}] all requested runs already complete")
            continue
        log(f"[{split}] pending runs: {len(pending)}")

        states: dict[tuple[str, str], dict] = {}
        for variant, model_name in pending:
            states[(variant, model_name)] = {
                "variant": variant,
                "model": model_name,
                "out_dir": out_base / split / variant / model_name,
                "oof": np.full((n_trt, N_SCORED), np.nan, dtype=np.float32),
                "test_sum": np.zeros((n_test, N_SCORED), dtype=np.float32),
                "folds": [],
                "t0": time.time(),
                "n_features": VARIANTS[variant][0],
            }

        preprocess_rows: list[dict] = []
        for k in args.rounds:
            val_mask = folds["outer_fold"].to_numpy() == k
            fit_mask = ~val_mask
            if not fit_mask.any() or not val_mask.any():
                raise ValueError(f"{split} fold {k} has empty fit/val")
            t_prep = time.time()
            var_mats, info = build_fold_variants(data, fit_mask, variants, args.seed, args.pca_solver)
            prep_sec = time.time() - t_prep
            preprocess_rows.append(
                {
                    "fold": k,
                    "n_fit": int(fit_mask.sum()),
                    "n_val": int(val_mask.sum()),
                    "preprocess_seconds": round(prep_sec, 2),
                    **{f"evr_{key}": round(val, 4) for key, val in info["pca_explained"].items()},
                }
            )
            log(
                f"[{split}] fold {k}: prep={prep_sec:.1f}s "
                + ", ".join(f"{key}={val:.3f}" for key, val in info["pca_explained"].items())
            )
            t_fold = time.time()
            n_done = 0
            for variant, model_name in pending:
                X_all, X_test = var_mats[variant]
                cfg = cfgs[model_name]
                res = _train_one_fold(
                    model_name, variant, X_all, X_test, y, data, fit_mask, val_mask,
                    cfg, device, args,
                )
                st = states[(variant, model_name)]
                st["oof"][val_mask] = res["val_prob"]
                st["test_sum"] += res["test_prob"]
                st["folds"].append(res["fold_row"])
                n_done += 1
                row = res["fold_row"]
                log(
                    f"  [{split}] fold {k} {variant}/{model_name}: val={row['val_logloss']:.6f} "
                    f"internal={row['internal_logloss']:.6f} ep={row['epochs_run']} "
                    f"best={row['best_epoch']} train={row['train_seconds']:.1f}s infer={row['infer_seconds']:.1f}s"
                )
            log(f"[{split}] fold {k} done: {n_done} runs in {time.time() - t_fold:.1f}s")
            del var_mats
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # split-level metadata
        if any(args.rounds == [0, 1, 2, 3, 4] for _ in pending):
            split_dir = out_base / split
            split_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(preprocess_rows).to_csv(split_dir / "preprocess_metrics.csv", index=False)
            np.save(split_dir / "oof_sig_id.npy", np.asarray(data["train_sig_id"], dtype=str))
            np.save(split_dir / "test_sig_id.npy", np.asarray(data["test_sig_id"], dtype=str))
            np.save(split_dir / "test_is_trt.npy", data["test_is_trt"])

        for (variant, model_name), st in states.items():
            _finalize_run(
                st, folds, y, keep, data["test_is_trt"], args, cfgs[model_name], split, log
            )
        del data, states
        if device.type == "cuda":
            torch.cuda.empty_cache()

    wall = time.time() - t_all
    log(f"probe runs finished in {wall:.1f}s")
    if not args.no_summary:
        write_summary(out_base, log)
    log(f"probe total wall time {time.time() - t_all:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

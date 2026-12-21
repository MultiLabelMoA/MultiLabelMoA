#!/usr/bin/env python3
"""Build fit-only 953-dim feature cache for the E split under the 4+1 protocol.

For each round k (0..4):
    fit      = all rows with outer_fold != k   (4 folds, 80%)
    val+test = rows with outer_fold == k       (1 fold)

StandardScaler / PCA / PCA-score scaler / row-stats scaler are fit on the
4-fold fit rows only, then applied to all training rows and the test set.
Outputs mirror ``src/build_features.py`` so ``train_final_handoff.py`` can
consume them with ``--features-dir results/features_E``.
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import common
from build_features import C_PCA, G_PCA, encode_conditions, row_statistics

ROOT = Path(__file__).resolve().parents[1]
FOLDS_PATH = ROOT / "MoA_CV_v1_seed42(1)" / "folds_E.csv"
OUT = ROOT / "results" / "features_E"
TRANS = ROOT / "results" / "transformers_E"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    TRANS.mkdir(parents=True, exist_ok=True)
    raw = common.resolve_raw_dir()
    folds = pd.read_csv(FOLDS_PATH)
    assert np.array_equal(folds["sig_id"].to_numpy(), common.load_targets()[2]), "E folds sig_id order differs from targets"
    tr = pd.read_csv(raw / "train_features.csv").set_index("sig_id").loc[folds["sig_id"]].reset_index()
    assert (tr["cp_type"].to_numpy() == "trt_cp").all()
    sub = pd.read_csv(raw / "sample_submission.csv")
    te = pd.read_csv(raw / "test_features.csv").set_index("sig_id").loc[sub["sig_id"]].reset_index()
    assert te["sig_id"].is_unique

    g_cols = [c for c in tr.columns if c.startswith("g-")]
    c_cols = [c for c in tr.columns if c.startswith("c-")]
    assert len(g_cols) == 772 and len(c_cols) == 100
    tr_g = tr[g_cols].to_numpy(np.float32)
    tr_c = tr[c_cols].to_numpy(np.float32)
    test_g = te[g_cols].to_numpy(np.float32)
    test_c = te[c_cols].to_numpy(np.float32)
    tr_cond, cond_names = encode_conditions(tr)
    test_cond, _ = encode_conditions(te)
    test_is_trt = (te["cp_type"].astype(str) == "trt_cp").to_numpy()
    tr_stats_g, stats_g_names = row_statistics(tr_g, "g")
    tr_stats_c, stats_c_names = row_statistics(tr_c, "c")
    test_stats_g, _ = row_statistics(test_g, "g")
    test_stats_c, _ = row_statistics(test_c, "c")
    tr_stats = np.concatenate([tr_stats_g, tr_stats_c], axis=1)
    test_stats = np.concatenate([test_stats_g, test_stats_c], axis=1)
    stats_names = stats_g_names + stats_c_names

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "folds": str(FOLDS_PATH.relative_to(ROOT)),
        "protocol": "4+1: fit = outer_fold != k (4 folds), val+test = outer_fold == k",
        "n_trt": int(len(tr)),
        "n_test": int(len(te)),
        "n_test_trt": int(test_is_trt.sum()),
        "g_columns": len(g_cols),
        "c_columns": len(c_cols),
        "condition_columns": cond_names,
        "stats_columns": stats_names,
        "pca": {"g_components": G_PCA, "c_components": C_PCA},
        "folds": {},
        "pca_variance": {},
    }
    for k in range(5):
        t0 = time.time()
        fit_mask = folds["outer_fold"].to_numpy() != k
        val_mask = ~fit_mask
        scaler_g = StandardScaler().fit(tr_g[fit_mask])
        scaler_c = StandardScaler().fit(tr_c[fit_mask])
        tr_g_s = scaler_g.transform(tr_g).astype(np.float32)
        test_g_s = scaler_g.transform(test_g).astype(np.float32)
        tr_c_s = scaler_c.transform(tr_c).astype(np.float32)
        test_c_s = scaler_c.transform(test_c).astype(np.float32)

        pca_g = PCA(svd_solver="full", random_state=common.SEED).fit(tr_g_s[fit_mask])
        pca_c = PCA(svd_solver="full", random_state=common.SEED).fit(tr_c_s[fit_mask])
        tr_pg = pca_g.transform(tr_g_s)[:, :G_PCA].astype(np.float32)
        test_pg = pca_g.transform(test_g_s)[:, :G_PCA].astype(np.float32)
        tr_pc = pca_c.transform(tr_c_s)[:, :C_PCA].astype(np.float32)
        test_pc = pca_c.transform(test_c_s)[:, :C_PCA].astype(np.float32)
        scaler_pg = StandardScaler().fit(tr_pg[fit_mask])
        scaler_pc = StandardScaler().fit(tr_pc[fit_mask])
        tr_pg = scaler_pg.transform(tr_pg).astype(np.float32)
        test_pg = scaler_pg.transform(test_pg).astype(np.float32)
        tr_pc = scaler_pc.transform(tr_pc).astype(np.float32)
        test_pc = scaler_pc.transform(test_pc).astype(np.float32)
        scaler_stats = StandardScaler().fit(tr_stats[fit_mask])
        tr_stats_s = scaler_stats.transform(tr_stats).astype(np.float32)
        test_stats_s = scaler_stats.transform(test_stats).astype(np.float32)

        np.savez(
            OUT / f"round_{k}_trt.npz",
            g=tr_g_s, c=tr_c_s, cond=tr_cond, pca_g=tr_pg, pca_c=tr_pc, stats=tr_stats_s,
            sig_id=folds["sig_id"].to_numpy().astype(str),
        )
        np.savez(
            OUT / f"round_{k}_test.npz",
            g=test_g_s, c=test_c_s, cond=test_cond, pca_g=test_pg, pca_c=test_pc, stats=test_stats_s,
            sig_id=te["sig_id"].to_numpy().astype(str),
            is_trt=test_is_trt,
        )
        payload = {
            "round": k,
            "fit_mask": fit_mask,
            "scaler_g": scaler_g, "scaler_c": scaler_c,
            "pca_g": pca_g, "pca_c": pca_c,
            "scaler_pca_g": scaler_pg, "scaler_pca_c": scaler_pc,
            "scaler_stats": scaler_stats,
            "g_cols": g_cols, "c_cols": c_cols,
            "cond_cols": cond_names, "stats_cols": stats_names,
        }
        with (TRANS / f"fold_{k}_transformers.pkl").open("wb") as fh:
            pickle.dump(payload, fh)
        manifest["folds"][str(k)] = {
            "n_fit": int(fit_mask.sum()),
            "n_val_test": int(val_mask.sum()),
            "pca_g_explained_50": float(pca_g.explained_variance_ratio_[:G_PCA].sum()),
            "pca_c_explained_15": float(pca_c.explained_variance_ratio_[:C_PCA].sum()),
        }
        manifest["pca_variance"][str(k)] = {
            "g": pca_g.explained_variance_ratio_.tolist(),
            "c": pca_c.explained_variance_ratio_.tolist(),
        }
        print(f"[round_{k}] fit={int(fit_mask.sum())} val+test={int(val_mask.sum())} ({time.time()-t0:.1f}s)")
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {OUT} and {TRANS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

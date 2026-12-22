#!/usr/bin/env python3
"""Build extra unstandardized-PCA feature specs from the v4 caches.

Adds:
  raw_pca_g30_c10_nostd  (44)
  raw_pca_g100_c20_nostd (124)
  raw_pca_g200_c40_nostd (240)
  std_pca_nostd          (69)
  rg_pca_nostd           (69)

All transforms are already fit on the 4+1 fit rows and stored in
results/v4/features_{split}/transformers/fold_{k}.pkl; this script only applies
them and writes the new spec caches in the same layout as build_features_v4.py.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402

V4 = ROOT / "results" / "v4"
SPLITS = ["drug_group", "E"]
SPECS = {
    "raw_pca_g30_c10_nostd": 44,
    "raw_pca_g100_c20_nostd": 124,
    "raw_pca_g200_c40_nostd": 244,
    "std_pca_nostd": 69,
    "rg_pca_nostd": 69,
}


def load(split: str, spec: str, k: int) -> dict:
    with np.load(V4 / f"features_{split}" / spec / f"round_{k}.npz", allow_pickle=False) as d:
        return {key: d[key] for key in d.files}


def main() -> int:
    t0 = time.time()
    for split in SPLITS:
        for k in range(5):
            raw = load(split, "raw", k)
            std = load(split, "std", k)
            rg = load(split, "rg", k)
            with (V4 / f"features_{split}" / "transformers" / f"fold_{k}.pkl").open("rb") as fh:
                tr = pickle.load(fh)
            fit_mask = np.asarray(tr["fit_mask"], dtype=bool)
            cond = raw["X"][:, 872:876]
            cond_test = raw["X_test"][:, 872:876]
            g_raw, c_raw = raw["X"][:, :772], raw["X"][:, 772:872]
            g_raw_te, c_raw_te = raw["X_test"][:, :772], raw["X_test"][:, 772:872]
            g_std, c_std = std["X"][:, :772], std["X"][:, 772:872]
            g_std_te, c_std_te = std["X_test"][:, :772], std["X_test"][:, 772:872]
            g_rg, c_rg = rg["X"][:, :772], rg["X"][:, 772:872]
            g_rg_te, c_rg_te = rg["X_test"][:, :772], rg["X_test"][:, 772:872]

            # Full unstandardized PCA scores (transform only; all PCAs are fit-only).
            sc = {}
            for rep, (g, c, gt, ct) in {
                "raw": (g_raw, c_raw, g_raw_te, c_raw_te),
                "std": (g_std, c_std, g_std_te, c_std_te),
                "rg": (g_rg, c_rg, g_rg_te, c_rg_te),
            }.items():
                pg = tr[f"pca_g_{rep}"].transform(g).astype(np.float32)
                pc = tr[f"pca_c_{rep}"].transform(c).astype(np.float32)
                pgt = tr[f"pca_g_{rep}"].transform(gt).astype(np.float32)
                pct = tr[f"pca_c_{rep}"].transform(ct).astype(np.float32)
                sc[rep] = (pg, pc, pgt, pct)

            out = {}
            pg, pc, pgt, pct = sc["raw"]
            out["raw_pca_g30_c10_nostd"] = (
                np.hstack([pg[:, :30], pc[:, :10], cond]),
                np.hstack([pgt[:, :30], pct[:, :10], cond_test]),
            )
            out["raw_pca_g100_c20_nostd"] = (
                np.hstack([pg[:, :100], pc[:, :20], cond]),
                np.hstack([pgt[:, :100], pct[:, :20], cond_test]),
            )
            out["raw_pca_g200_c40_nostd"] = (
                np.hstack([pg[:, :200], pc[:, :40], cond]),
                np.hstack([pgt[:, :200], pct[:, :40], cond_test]),
            )
            pg, pc, pgt, pct = sc["std"]
            out["std_pca_nostd"] = (
                np.hstack([pg[:, :50], pc[:, :15], cond]),
                np.hstack([pgt[:, :50], pct[:, :15], cond_test]),
            )
            pg, pc, pgt, pct = sc["rg"]
            out["rg_pca_nostd"] = (
                np.hstack([pg[:, :50], pc[:, :15], cond]),
                np.hstack([pgt[:, :50], pct[:, :15], cond_test]),
            )
            for name, (X, Xt) in out.items():
                X = np.ascontiguousarray(X, dtype=np.float32)
                Xt = np.ascontiguousarray(Xt, dtype=np.float32)
                assert X.shape == (21948, SPECS[name]), (name, X.shape)
                assert Xt.shape == (3982, SPECS[name]), (name, Xt.shape)
                assert np.isfinite(X).all() and np.isfinite(Xt).all(), name
                dst = V4 / f"features_{split}" / name
                dst.mkdir(parents=True, exist_ok=True)
                np.savez(
                    dst / f"round_{k}.npz",
                    X=X,
                    X_test=Xt,
                    sig_id=raw["sig_id"],
                    test_sig_id=raw["test_sig_id"],
                    is_trt=raw["is_trt"],
                )
            print(f"[{split}] fold {k} done ({time.time() - t0:.1f}s)", flush=True)
        # per-spec manifests
        for name, dim in SPECS.items():
            dst = V4 / f"features_{split}" / name
            manifest = {
                "split": split,
                "spec": name,
                "n_features": dim,
                "protocol": "4+1: fit = outer_fold != k, val+test = outer_fold == k",
                "folds_file": "data/processed/folds_drug_group.csv" if split == "drug_group" else "MoA_CV_v1_seed42(1)/folds_E.csv",
                "n_trt": 21948,
                "n_test": 3982,
                "n_test_trt": 3624,
                "note": "unstandardized PCA scores built by tools/build_extra_nostd_specs.py from fit-only PCA transformers",
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            (dst / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"all done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Controlled preprocessing comparison on the canonical drug-group five folds.

Fixed model: MLP (the best config from the existing pipeline).
Every transform is fitted on the round's ``fit`` rows only and applied to
``internal_val``, ``outer_val`` and test rows.  No target information is used.

Variant names are ``<base>[+pcaN_M][+pcaonlyN_M][+stats]``; the legacy names
``pcaonly_*``, ``pcap_*``, ``pcapstats_*``, ``quantpca_*`` and ``std_stats`` are
also accepted so earlier runs stay comparable.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402

SEED = 42
TRAIN_SEED = 42
N_SCORED = 206
PCA_SOLVER = "full"


def load_raw(folds_file: str = "data/processed/folds_drug_group.csv"):
    folds_path = Path(folds_file)
    if not folds_path.is_absolute():
        folds_path = ROOT / folds_path
    folds = pd.read_csv(folds_path)
    scored = pd.read_csv(ROOT / "data" / "processed" / "trt_targets_scored.csv")
    labels = [c for c in scored.columns if c != "sig_id"]
    y = scored[labels].to_numpy(np.float32)
    assert np.array_equal(folds["sig_id"].to_numpy(), scored["sig_id"].to_numpy())

    tr = pd.read_csv(ROOT / "lish-moa" / "train_features.csv").set_index("sig_id")
    te = pd.read_csv(ROOT / "lish-moa" / "test_features.csv")
    tr = tr.loc[folds["sig_id"]].reset_index()
    assert np.array_equal(tr["sig_id"].to_numpy(), folds["sig_id"].to_numpy())
    g_cols = [c for c in tr.columns if c.startswith("g-")]
    c_cols = [c for c in tr.columns if c.startswith("c-")]

    def cond(frame):
        t = frame["cp_time"].to_numpy()
        d = (frame["cp_dose"].astype(str) == "D2").to_numpy(np.float32)
        return np.column_stack(
            [np.isclose(t, 24).astype(np.float32),
             np.isclose(t, 48).astype(np.float32),
             np.isclose(t, 72).astype(np.float32), d]
        ).astype(np.float32)

    return (
        folds, y,
        tr[g_cols].to_numpy(np.float32), tr[c_cols].to_numpy(np.float32), cond(tr),
        te[g_cols].to_numpy(np.float32), te[c_cols].to_numpy(np.float32), cond(te),
    )


def row_stats(A):
    A = A.astype(np.float64)
    out = np.column_stack([
        A.mean(1), A.std(1), A.min(1), A.max(1),
        stats.skew(A, axis=1), stats.kurtosis(A, axis=1),
    ])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def row_zscore(A):
    A = A.astype(np.float32)
    mu = A.mean(1, keepdims=True)
    sd = A.std(1, keepdims=True)
    return ((A - mu) / np.maximum(sd, 1e-6)).astype(np.float32)


def row_rank_gauss(A):
    """Per-row rank -> standard normal quantiles, applied independently per row."""
    A = A.astype(np.float64)
    n, d = A.shape
    order = np.argsort(A, axis=1)
    ranks = np.empty_like(order)
    rows = np.arange(n)[:, None]
    ranks[rows, order] = np.arange(d)[None, :]
    from scipy.special import ndtri
    return ndtri((ranks + 0.5) / d).astype(np.float32)


def condition_group(cond):
    time_idx = np.argmax(cond[:, :3], axis=1)
    dose = cond[:, 3].astype(int)
    return time_idx * 2 + dose


def base_transform(mode, g, c, cond, fit_mask, tg, tc, tcond):
    """Return (g_train, c_train, g_test, c_test) after the base transform."""
    g_fit, c_fit = g[fit_mask], c[fit_mask]

    if mode == "raw":
        return g, c, tg, tc
    if mode == "std":
        sg, sc = StandardScaler().fit(g_fit), StandardScaler().fit(c_fit)
        return sg.transform(g), sc.transform(c), sg.transform(tg), sc.transform(tc)
    if mode == "robust":
        sg, sc = RobustScaler().fit(g_fit), RobustScaler().fit(c_fit)
        return sg.transform(g), sc.transform(c), sg.transform(tg), sc.transform(tc)
    if mode == "quantile":
        sg = QuantileTransformer(
            n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=SEED
        ).fit(g_fit)
        sc = QuantileTransformer(
            n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=SEED
        ).fit(c_fit)
        return sg.transform(g), sc.transform(c), sg.transform(tg), sc.transform(tc)
    if mode in ("winsor_std", "winsor_raw"):
        lo_g, hi_g = np.quantile(g_fit, [0.001, 0.999], axis=0)
        lo_c, hi_c = np.quantile(c_fit, [0.001, 0.999], axis=0)
        g2, c2 = np.clip(g, lo_g, hi_g), np.clip(c, lo_c, hi_c)
        tg2, tc2 = np.clip(tg, lo_g, hi_g), np.clip(tc, lo_c, hi_c)
        if mode == "winsor_raw":
            return g2, c2, tg2, tc2
        sg, sc = StandardScaler().fit(g2[fit_mask]), StandardScaler().fit(c2[fit_mask])
        return sg.transform(g2), sc.transform(c2), sg.transform(tg2), sc.transform(tc2)
    if mode in ("row_z_std", "row_z_raw"):
        g2, c2, tg2, tc2 = row_zscore(g), row_zscore(c), row_zscore(tg), row_zscore(tc)
        if mode == "row_z_raw":
            return g2, c2, tg2, tc2
        sg, sc = StandardScaler().fit(g2[fit_mask]), StandardScaler().fit(c2[fit_mask])
        return sg.transform(g2), sc.transform(c2), sg.transform(tg2), sc.transform(tc2)
    if mode == "row_rank_gauss":
        g2, c2, tg2, tc2 = row_rank_gauss(g), row_rank_gauss(c), row_rank_gauss(tg), row_rank_gauss(tc)
        sg, sc = StandardScaler().fit(g2[fit_mask]), StandardScaler().fit(c2[fit_mask])
        return sg.transform(g2), sc.transform(c2), sg.transform(tg2), sc.transform(tc2)
    if mode in ("cond_center_raw", "cond_center_std", "cond_z"):
        grp, tgrp = condition_group(cond), condition_group(tcond)
        g2, c2 = g.astype(np.float32).copy(), c.astype(np.float32).copy()
        tg2, tc2 = tg.astype(np.float32).copy(), tc.astype(np.float32).copy()
        for gid in np.unique(grp):
            f = fit_mask & (grp == gid)
            if not f.any():
                continue
            mg, mc = g[f].mean(0), c[f].mean(0)
            g2[grp == gid] -= mg
            c2[grp == gid] -= mc
            tg2[tgrp == gid] -= mg
            tc2[tgrp == gid] -= mc
            if mode == "cond_z":
                sg, sc = g[f].std(0) + 1e-6, c[f].std(0) + 1e-6
                g2[grp == gid] /= sg
                c2[grp == gid] /= sc
                tg2[tgrp == gid] /= sg
                tc2[tgrp == gid] /= sc
        if mode == "cond_center_raw":
            return g2, c2, tg2, tc2
        sg, sc = StandardScaler().fit(g2[fit_mask]), StandardScaler().fit(c2[fit_mask])
        return sg.transform(g2), sc.transform(c2), sg.transform(tg2), sc.transform(tc2)
    if mode in ("g_only", "g_only_raw"):
        g2, tg2 = (g, tg) if mode == "g_only_raw" else (
            StandardScaler().fit(g_fit).transform(g), StandardScaler().fit(g_fit).transform(tg)
        )
        return g2, np.zeros((len(g), 0), np.float32), tg2, np.zeros((len(tg), 0), np.float32)
    if mode in ("c_only", "c_only_raw"):
        c2, tc2 = (c, tc) if mode == "c_only_raw" else (
            StandardScaler().fit(c_fit).transform(c), StandardScaler().fit(c_fit).transform(tc)
        )
        return np.zeros((len(g), 0), np.float32), c2, np.zeros((len(tg), 0), np.float32), tc2
    raise ValueError(f"unknown base mode: {mode}")


def make_features(name, g, c, cond, fit_mask, tg, tc, tcond):
    """Return (train_matrix, test_matrix) for the named preprocessing variant."""
    BASE_MODES = {
        "raw", "std", "robust", "quantile", "winsor_std", "winsor_raw",
        "row_z_std", "row_z_raw", "row_rank_gauss", "cond_center_raw",
        "cond_center_std", "cond_z", "g_only", "g_only_raw", "c_only", "c_only_raw",
    }
    legacy = {
        "std_stats": ("std", ["stats"]),
        "pcap_50_15": ("std", ["pca50_15"]),
        "pcapstats_50_15": ("std", ["pca50_15", "stats"]),
        "quantpca_50_15": ("quantile", ["pca50_15", "stats"]),
    }
    if name in legacy:
        base_mode, addons = legacy[name]
    else:
        tokens = name.split("+")
        first = tokens[0]
        if first in BASE_MODES:
            base_mode, addons = first, tokens[1:]
        elif first.startswith("pcaonly_"):
            base_mode, addons = "std", [first] + tokens[1:]
        elif first.startswith("pcapstats_"):
            base_mode, addons = "std", ["pca" + first[len("pcapstats_"):]] + ["stats"] + tokens[1:]
        elif first.startswith("pcap_"):
            base_mode, addons = "std", ["pca" + first[len("pcap_"):]] + tokens[1:]
        elif first.startswith("quantpca_"):
            base_mode, addons = "quantile", ["pca" + first[len("quantpca_"):]] + ["stats"] + tokens[1:]
        else:
            raise ValueError(f"unknown variant: {name}")

    g2, c2, tg2, tc2 = base_transform(base_mode, g, c, cond, fit_mask, tg, tc, tcond)
    # Keep the original column order: g, c, cond, pca_g, pca_c, stats.
    train_parts, test_parts = [g2, c2, cond], [tg2, tc2, tcond]

    for addon in addons:
        if addon.startswith("pcaonly") or addon.startswith("pca"):
            only = addon.startswith("pcaonly")
            ng, nc = (
                int(x)
                for x in addon.replace("pcaonly", "").replace("pca", "").strip("_").split("_")
            )
            if ng > 0:
                pg = PCA(n_components=ng, svd_solver=PCA_SOLVER, random_state=SEED).fit(g2[fit_mask])
                gtr_raw, gte_raw = pg.transform(g2), pg.transform(tg2)
            else:
                gtr_raw = np.zeros((len(g2), 0), np.float32)
                gte_raw = np.zeros((len(tg2), 0), np.float32)
            if nc > 0:
                pc = PCA(n_components=nc, svd_solver=PCA_SOLVER, random_state=SEED).fit(c2[fit_mask])
                ctr_raw, cte_raw = pc.transform(c2), pc.transform(tc2)
            else:
                ctr_raw = np.zeros((len(c2), 0), np.float32)
                cte_raw = np.zeros((len(tc2), 0), np.float32)
            if "nostdpca" not in addons:
                # The existing pipeline standardizes PCA scores again on the fit set.
                if gtr_raw.shape[1] > 0:
                    spg = StandardScaler().fit(gtr_raw[fit_mask])
                    gtr, gte = spg.transform(gtr_raw), spg.transform(gte_raw)
                else:
                    gtr, gte = gtr_raw, gte_raw
                if ctr_raw.shape[1] > 0:
                    spc = StandardScaler().fit(ctr_raw[fit_mask])
                    ctr, cte = spc.transform(ctr_raw), spc.transform(cte_raw)
                else:
                    ctr, cte = ctr_raw, cte_raw
            else:
                gtr, ctr, gte, cte = gtr_raw, ctr_raw, gte_raw, cte_raw
            if only:
                train_parts[0], train_parts[1] = gtr, ctr
                test_parts[0], test_parts[1] = gte, cte
            else:
                train_parts += [gtr, ctr]
                test_parts += [gte, cte]
        elif addon == "nostdpca":
            continue
        elif addon == "stats":
            # Match the original pipeline: row statistics are computed on raw
            # g/c values and then standardized on the fit set.
            st = np.hstack([row_stats(g), row_stats(c)])
            tst = np.hstack([row_stats(tg), row_stats(tc)])
            ss = StandardScaler().fit(st[fit_mask])
            train_parts.append(ss.transform(st))
            test_parts.append(ss.transform(tst))
        else:
            raise ValueError(f"unknown addon: {addon}")

    return np.hstack(train_parts).astype(np.float32), np.hstack(test_parts).astype(np.float32)


def run_variant(name, data, cfg, device, rounds=range(5)):
    folds, y, g, c, cond, tg, tc, tcond = data
    oof = np.zeros_like(y)
    fold_losses = []
    n_features = None
    t0 = time.time()
    for k in rounds:
        role = folds[f"round_{k}"].to_numpy()
        fit, out = role == "fit", role == "outer_val"
        X, Xt = make_features(name, g, c, cond, fit, tg, tc, tcond)
        n_features = X.shape[1]
        common.set_seed(TRAIN_SEED)
        model = common.make_model("mlp", X.shape[1], cfg)
        model, _, _, _ = common.train_model(
            model, X[fit], y[fit], X[role == "internal_val"], y[role == "internal_val"],
            cfg, device, n_eval_cols=N_SCORED, seed=TRAIN_SEED,
        )
        out_logits = common.predict_logits(model, common._as_tensor(X[out], device))
        oof[out] = torch_sigmoid(out_logits)
        fold_losses.append(common.columnwise_logloss(y[out], oof[out]))
        del X, Xt, model
    return oof, fold_losses, time.time() - t0, n_features


def torch_sigmoid(t):
    import torch
    return torch.sigmoid(t).cpu().numpy().astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", default="std,raw")
    parser.add_argument("--out", default=str(ROOT / "results" / "preprocess_comparison.csv"))
    parser.add_argument("--pca-solver", default="full", choices=("full", "randomized"))
    parser.add_argument("--seed", type=int, default=42, help="training seed only; preprocessing seed stays 42")
    parser.add_argument(
        "--folds-file",
        default="data/processed/folds_drug_group.csv",
        help="CSV with round_0..round_4 roles; rows must follow the scored target order",
    )
    args = parser.parse_args()
    global PCA_SOLVER, TRAIN_SEED
    PCA_SOLVER = args.pca_solver
    TRAIN_SEED = args.seed

    data = load_raw(args.folds_file)
    device = common.get_device()
    cfg = common.TrainConfig(
        epochs=80, batch_size=512, lr=1e-3, weight_decay=1e-4, patience=10,
        scheduler="plateau", dropout=0.2, hidden=512, n_layers=3,
    )
    rows = []
    for name in [v.strip() for v in args.variants.split(",") if v.strip()]:
        oof, fl, secs, nf = run_variant(name, data, cfg, device)
        ll = common.oof_logloss(oof, data[1])
        rows.append({
            "variant": name, "train_seed": TRAIN_SEED, "n_features": int(nf),
            "oof_logloss": ll, "fold_mean": float(np.mean(fl)), "fold_std": float(np.std(fl)),
            "fold_losses": json.dumps([round(v, 6) for v in fl]), "seconds": round(secs, 1),
        })
        print(f"[{name:28s}] OOF={ll:.6f} folds={[round(v,5) for v in fl]} ({secs:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()

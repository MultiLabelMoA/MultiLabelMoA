#!/usr/bin/env python3
"""Audit the raw MoA features and save the facts used by the HTML report.

Outputs
-------
results/data_feature_audit.json
results/figures/data_features_overview.png

Everything is computed from the raw CSV files; no model is trained here.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "lish-moa"
RES = ROOT / "results"


def q(values, probs):
    return [float(v) for v in np.quantile(values, probs)]


def main() -> int:
    tr = pd.read_csv(RAW / "train_features.csv")
    te = pd.read_csv(RAW / "test_features.csv")
    drug = pd.read_csv(RAW / "train_drug.csv")
    scored = pd.read_csv(RAW / "train_targets_scored.csv")
    nonscored = pd.read_csv(RAW / "train_targets_nonscored.csv")

    g_cols = [c for c in tr.columns if c.startswith("g-")]
    c_cols = [c for c in tr.columns if c.startswith("c-")]
    label_cols = [c for c in scored.columns if c != "sig_id"]

    trt = tr["cp_type"].eq("trt_cp").to_numpy()
    te_trt = te["cp_type"].eq("trt_cp").to_numpy()
    y = scored[label_cols].to_numpy(np.int8)

    A_g = tr.loc[trt, g_cols].to_numpy(np.float64)
    A_c = tr.loc[trt, c_cols].to_numpy(np.float64)
    B_g = te.loc[te_trt, g_cols].to_numpy(np.float64)
    B_c = te.loc[te_trt, c_cols].to_numpy(np.float64)

    def group_stats(A, B):
        skew = stats.skew(A, axis=0)
        kurt = stats.kurtosis(A, axis=0)
        corr = np.corrcoef(A.T)
        off = corr[np.triu_indices_from(corr, 1)]
        return {
            "global_mean": float(A.mean()),
            "global_std": float(A.std()),
            "global_min": float(A.min()),
            "global_max": float(A.max()),
            "feature_mean_quantiles": q(A.mean(0), [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]),
            "feature_std_quantiles": q(A.std(0), [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]),
            "skew_quantiles": q(skew, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]),
            "kurtosis_quantiles": q(kurt, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]),
            "frac_abs_skew_gt_1": float(np.mean(np.abs(skew) > 1)),
            "frac_kurtosis_gt_3": float(np.mean(kurt > 3)),
            "frac_abs_gt_5": float(np.mean(np.abs(A) > 5)),
            "frac_at_neg10": float(np.mean(A <= -9.999)),
            "frac_at_pos10": float(np.mean(A >= 9.999)),
            "frac_abs_corr_gt_09": float(np.mean(np.abs(off) > 0.9)),
            "pairwise_corr_quantiles": q(off, [0, 0.05, 0.5, 0.95, 1]),
            "train_test_mean_abs_diff_quantiles": q(
                np.abs(A.mean(0) - B.mean(0)), [0.5, 0.9, 0.99, 1]
            ),
            "train_test_std_ratio_quantiles": q(
                B.std(0) / np.maximum(A.std(0), 1e-9), [0, 0.01, 0.5, 0.99, 1]
            ),
        }

    g_stats = group_stats(A_g, B_g)
    c_stats = group_stats(A_c, B_c)

    # PCA on the training treatment rows only.
    def pca_curve(A, ks):
        Z = (A - A.mean(0)) / np.maximum(A.std(0), 1e-9)
        pca = PCA(svd_solver="full").fit(Z)
        cum = np.cumsum(pca.explained_variance_ratio_)
        out = {f"top_{k}": float(cum[k - 1]) for k in ks if k <= len(cum)}
        n95 = int(np.searchsorted(cum, 0.95) + 1) if cum[-1] >= 0.95 else None
        return out, n95

    g_pca, g_n95 = pca_curve(A_g, [10, 20, 50, 100, 200, 400])
    c_pca, c_n95 = pca_curve(A_c, [10, 20, 50, 100])

    # Condition effect: PC1/PC2 means and per-feature eta^2 on g-.
    Zg = (A_g - A_g.mean(0)) / np.maximum(A_g.std(0), 1e-9)
    pcs = PCA(n_components=2, svd_solver="full").fit_transform(Zg)
    cond = tr.loc[trt, "cp_time"].astype(str) + "_" + tr.loc[trt, "cp_dose"].astype(str)
    pc_means = {
        str(name): {
            "pc1": float(pcs[cond.eq(name), 0].mean()),
            "pc2": float(pcs[cond.eq(name), 1].mean()),
            "n": int(cond.eq(name).sum()),
        }
        for name in sorted(cond.unique())
    }
    grand = A_g.mean(0)
    ss_total = ((A_g - grand) ** 2).sum(0)
    ss_between = np.zeros(A_g.shape[1])
    for name in cond.unique():
        idx = cond.eq(name).to_numpy()
        ss_between += idx.sum() * (A_g[idx].mean(0) - grand) ** 2
    eta2_g = ss_between / np.maximum(ss_total, 1e-12)
    eta2_c = np.zeros(A_c.shape[1])
    grand_c = A_c.mean(0)
    ss_total_c = ((A_c - grand_c) ** 2).sum(0)
    ss_between_c = np.zeros(A_c.shape[1])
    for name in cond.unique():
        idx = cond.eq(name).to_numpy()
        ss_between_c += idx.sum() * (A_c[idx].mean(0) - grand_c) ** 2
    eta2_c = ss_between_c / np.maximum(ss_total_c, 1e-12)

    # Label and drug structure.
    y_trt = y[trt]
    # Align drug_id to the treatment rows by sig_id (order of train_drug matches train_features).
    assert np.array_equal(drug["sig_id"].to_numpy(), tr["sig_id"].to_numpy())
    drug_trt = drug.loc[trt, "drug_id"].to_numpy()
    sizes = pd.Series(drug_trt).value_counts()
    inconsistent = 0
    for _, idx in pd.Series(np.arange(len(y_trt))).groupby(drug_trt):
        if len(np.unique(y_trt[idx.to_numpy()], axis=0)) > 1:
            inconsistent += 1
    positives = y_trt.sum(0)

    # Exact duplicate rows on all g+c features: train trt vs test trt.
    key_tr = {row.tobytes() for row in np.ascontiguousarray(tr.loc[trt, g_cols + c_cols].to_numpy(np.float32))}
    test_keys = [row.tobytes() for row in np.ascontiguousarray(te.loc[te_trt, g_cols + c_cols].to_numpy(np.float32))]
    exact_dup = sum(1 for k in test_keys if k in key_tr)

    audit = {
        "rows": {
            "train_total": int(len(tr)),
            "train_trt": int(trt.sum()),
            "train_ctl": int((~trt).sum()),
            "test_total": int(len(te)),
            "test_trt": int(te_trt.sum()),
            "test_ctl": int((~te_trt).sum()),
        },
        "feature_groups": {
            "g": len(g_cols),
            "c": len(c_cols),
            "condition": 4,
            "scored_labels": len(label_cols),
            "nonscored_labels": int(nonscored.shape[1] - 1),
        },
        "conditions": {
            "cp_time_train": {str(k): int(v) for k, v in tr["cp_time"].value_counts().sort_index().items()},
            "cp_dose_train": {str(k): int(v) for k, v in tr["cp_dose"].value_counts().items()},
            "cp_type_train": {str(k): int(v) for k, v in tr["cp_type"].value_counts().items()},
            "cp_time_test": {str(k): int(v) for k, v in te["cp_time"].value_counts().sort_index().items()},
            "cp_dose_test": {str(k): int(v) for k, v in te["cp_dose"].value_counts().items()},
            "cp_type_test": {str(k): int(v) for k, v in te["cp_type"].value_counts().items()},
        },
        "g": g_stats,
        "c": c_stats,
        "pca": {
            "g": g_pca,
            "c": c_pca,
            "g_n95": g_n95,
            "c_n95": c_n95,
        },
        "condition_effect": {
            "pc_means": pc_means,
            "g_eta2_quantiles": q(eta2_g, [0.5, 0.9, 0.99, 1]),
            "g_frac_eta2_gt_005": float(np.mean(eta2_g > 0.05)),
            "c_eta2_quantiles": q(eta2_c, [0.5, 0.9, 0.99, 1]),
            "c_frac_eta2_gt_005": float(np.mean(eta2_c > 0.05)),
        },
        "labels": {
            "all_zero_rows": int((y_trt.sum(1) == 0).sum()),
            "all_zero_fraction": float((y_trt.sum(1) == 0).mean()),
            "positive_min": int(positives.min()),
            "positive_median": float(np.median(positives)),
            "positive_max": int(positives.max()),
            "labels_with_one_positive": int((positives == 1).sum()),
            "drugs": int(len(sizes)),
            "drug_size_min": int(sizes.min()),
            "drug_size_median": float(sizes.median()),
            "drug_size_mean": float(sizes.mean()),
            "drug_size_max": int(sizes.max()),
            "drugs_with_inconsistent_labels": int(inconsistent),
        },
        "train_test": {
            "exact_duplicate_trt_rows": int(exact_dup),
            "test_trt_rows": int(te_trt.sum()),
        },
    }

    RES.mkdir(exist_ok=True)
    (RES / "data_feature_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---------- overview figure ----------
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))

    ax = axes[0, 0]
    ax.hist(A_g.std(0), bins=35, alpha=0.65, label="g-（772 维）", color="#2b6cb0")
    ax.hist(A_c.std(0), bins=35, alpha=0.65, label="c-（100 维）", color="#c05621")
    ax.axvline(1.0, color="#555", ls="--", lw=1, label="标准差 = 1")
    ax.set_title("逐特征标准差：g- 接近 1，c- 整体更大")
    ax.set_xlabel("每个特征在训练集上的标准差")
    ax.set_ylabel("特征数")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.hist(stats.skew(A_g, axis=0), bins=45, alpha=0.65, label="g-", color="#2b6cb0")
    ax.hist(stats.skew(A_c, axis=0), bins=45, alpha=0.65, label="c-", color="#c05621")
    ax.axvline(0, color="#555", ls="--", lw=1)
    ax.set_title("逐特征偏度：g- 重尾，c- 强烈左偏")
    ax.set_xlabel("偏度（skewness）")
    ax.set_ylabel("特征数")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    corr_c = np.corrcoef(A_c.T)
    im = ax.imshow(corr_c, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    ax.set_title("c- 两两相关系数：中位数 0.84，高度共线")
    ax.set_xlabel("c- 特征编号")
    ax.set_ylabel("c- 特征编号")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 1]
    ax.hist(np.abs(A_g.mean(0) - B_g.mean(0)), bins=40, alpha=0.65, label="g-", color="#2b6cb0")
    ax.hist(np.abs(A_c.mean(0) - B_c.mean(0)), bins=40, alpha=0.65, label="c-", color="#c05621")
    ax.set_title("训练 vs 测试：逐特征均值绝对差（分布接近）")
    ax.set_xlabel("|训练均值 − 测试均值|")
    ax.set_ylabel("特征数")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.suptitle("MoA 原始特征概览（训练集 trt_cp：21,948 条；测试集 trt_cp：3,624 条）", fontsize=13)
    fig.tight_layout()
    fig.savefig(RES / "figures" / "data_features_overview.png", dpi=150)
    plt.close(fig)

    print("saved", RES / "data_feature_audit.json")
    print("saved", RES / "figures" / "data_features_overview.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

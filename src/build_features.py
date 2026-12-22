"""B 模块: 特征工程与输入构造。

按 ``folds_drug_group.csv`` 的每一轮 (round_0~round_4) 在 **fit 集**上拟合全部
变换器, 再 transform 其余角色与测试集, 产出后续训练可直接读取的缓存:

    results/features/round_{k}_trt.npz    处理组样本的 6 类特征分量
    results/features/round_{k}_test.npz   测试集样本的同类分量 + is_trt 掩码
    results/transformers/fold_{k}_transformers.pkl
    results/feature_configs.json          6 组特征配置清单 + PCA 方差数组
    results/figures/pca_explained_variance.png
    results/tables/pca_variance_table.csv

特征分量 (每个 split 一组):
    g       772 个基因特征, fit 集 StandardScaler
    c       100 个细胞特征, fit 集 StandardScaler
    cond    处理条件 one-hot: cp_time(24/48/72) + cp_dose(D1/D2 -> 0/1)
    pca_g   g 的 50 个主成分 (fit 集 PCA, 主成分得分再标准化)
    pca_c   c 的 15 个主成分 (同上)
    stats   行级统计: g/c 各自的 mean, std, min, max, skew, kurtosis (fit 集标准化)
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import common
from common import PATHS, log

G_PCA = 50
C_PCA = 15
STAT_NAMES = ("mean", "std", "min", "max", "skew", "kurtosis")
TIME_LEVELS = (24, 48, 72)


def encode_conditions(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """cp_time one-hot (3) + cp_dose (1) -> (n, 4) 数值特征。"""
    time_values = frame["cp_time"].to_numpy()
    cols = [np.isclose(time_values, t).astype(np.float32) for t in TIME_LEVELS]
    dose = (frame["cp_dose"].astype(str) == "D2").to_numpy(np.float32)
    matrix = np.column_stack([*cols, dose]).astype(np.float32)
    names = [f"cond_time_{t}" for t in TIME_LEVELS] + ["cond_dose_D2"]
    return matrix, names


def row_statistics(matrix: np.ndarray, prefix: str) -> tuple[np.ndarray, list[str]]:
    """按行计算 mean/std/min/max/skew/kurtosis, 常量行产生的 NaN 置 0。"""
    values = matrix.astype(np.float64, copy=False)
    feats = [
        values.mean(axis=1),
        values.std(axis=1),
        values.min(axis=1),
        values.max(axis=1),
        stats.skew(values, axis=1),
        stats.kurtosis(values, axis=1),
    ]
    out = np.column_stack(feats).astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out, [f"stats_{prefix}_{name}" for name in STAT_NAMES]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="B 模块: 按折构造特征")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    common.configure(args.results_dir, quick=args.quick)
    common.setup_matplotlib()
    t_start = time.time()
    common.banner("B 模块 | 特征工程 (build_features.py)")

    raw = common.resolve_raw_dir()
    folds = common.load_folds("drug_group")
    log(f"[input] 原始数据: {raw}")
    log(f"[input] 划分: {len(folds):,} 条处理组样本, 5 轮")

    train_feat = pd.read_csv(raw / "train_features.csv")
    test_feat = pd.read_csv(raw / "test_features.csv")
    g_cols = [c for c in train_feat.columns if c.startswith("g-")]
    c_cols = [c for c in train_feat.columns if c.startswith("c-")]
    assert len(g_cols) == 772, f"g- 特征应为 772 列, 实际 {len(g_cols)}"
    assert len(c_cols) == 100, f"c- 特征应为 100 列, 实际 {len(c_cols)}"
    log(f"[input] g- 特征 {len(g_cols)} 列, c- 特征 {len(c_cols)} 列")

    # 处理组按 folds 的 sig_id 顺序对齐
    train_idx = train_feat.set_index("sig_id")
    missing = set(folds["sig_id"]) - set(train_idx.index)
    assert not missing, f"划分文件中有 {len(missing)} 个 sig_id 不在特征表中"
    trt = train_idx.loc[folds["sig_id"]].reset_index()
    assert np.array_equal(trt["sig_id"].to_numpy(), folds["sig_id"].to_numpy())
    assert (trt["cp_type"] == "trt_cp").all(), "训练样本中出现非 trt_cp 记录"

    trt_g = trt[g_cols].to_numpy(np.float32)
    trt_c = trt[c_cols].to_numpy(np.float32)
    trt_cond, cond_names = encode_conditions(trt)
    test_g = test_feat[g_cols].to_numpy(np.float32)
    test_c = test_feat[c_cols].to_numpy(np.float32)
    test_cond, _ = encode_conditions(test_feat)
    test_is_trt = (test_feat["cp_type"].astype(str) == "trt_cp").to_numpy()
    log(
        f"[input] 处理组 {trt_g.shape[0]:,} 条 / 测试集 {test_g.shape[0]:,} 条 "
        f"(其中 trt_cp {int(test_is_trt.sum()):,} 条)"
    )

    # 行级统计特征 (与折无关, 但标准化参数按折在 fit 集上拟合)
    trt_stats_g, stats_g_names = row_statistics(trt_g, "g")
    trt_stats_c, stats_c_names = row_statistics(trt_c, "c")
    test_stats_g, _ = row_statistics(test_g, "g")
    test_stats_c, _ = row_statistics(test_c, "c")
    trt_stats = np.concatenate([trt_stats_g, trt_stats_c], axis=1)
    test_stats = np.concatenate([test_stats_g, test_stats_c], axis=1)
    stats_names = stats_g_names + stats_c_names
    log(f"[stats] 行级统计特征 {trt_stats.shape[1]} 列")

    pca_curves: dict[str, list[list[float]]] = {"g": [], "c": []}
    config_manifest: dict[str, object] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": common.SEED,
        "n_trt": int(trt_g.shape[0]),
        "n_test": int(test_g.shape[0]),
        "n_test_trt": int(test_is_trt.sum()),
        "g_columns": len(g_cols),
        "c_columns": len(c_cols),
        "condition_columns": cond_names,
        "stats_columns": stats_names,
        "pca": {"g_components": G_PCA, "c_components": C_PCA},
        "configs": {},
        "transformers": {},
        "pca_variance": {},
    }

    for k in common.ROUNDS:
        t0 = time.time()
        fit_mask = (folds[f"round_{k}"] == "fit").to_numpy()
        log(f"[round_{k}] fit 样本 {int(fit_mask.sum()):,} 条 -> 拟合 StandardScaler / PCA")

        scaler_g = StandardScaler().fit(trt_g[fit_mask])
        scaler_c = StandardScaler().fit(trt_c[fit_mask])
        trt_g_s = scaler_g.transform(trt_g).astype(np.float32)
        test_g_s = scaler_g.transform(test_g).astype(np.float32)
        trt_c_s = scaler_c.transform(trt_c).astype(np.float32)
        test_c_s = scaler_c.transform(test_c).astype(np.float32)

        # 精确 full SVD: 需要完整解释方差谱才能标出 95% 截断点 (g- 需 549 个分量)。
        # 注意: 各折方差谱确实不同 (g@50 在 0.55~0.65 之间), 这是药物分组的固有差异 ——
        # 折 0 含 718 条样本的大药物组 87d714366, 该组转录组方差远高于其余样本;
        # 因此 fit 集是否包含折 0 会明显改变前 50 个主成分的累计解释比例。
        pca_g = PCA(svd_solver="full", random_state=common.SEED)
        pca_g.fit(trt_g_s[fit_mask])
        pca_c = PCA(svd_solver="full", random_state=common.SEED)
        pca_c.fit(trt_c_s[fit_mask])
        pca_curves["g"].append(pca_g.explained_variance_ratio_.tolist())
        pca_curves["c"].append(pca_c.explained_variance_ratio_.tolist())

        trt_pg = pca_g.transform(trt_g_s)[:, :G_PCA].astype(np.float32)
        test_pg = pca_g.transform(test_g_s)[:, :G_PCA].astype(np.float32)
        trt_pc = pca_c.transform(trt_c_s)[:, :C_PCA].astype(np.float32)
        test_pc = pca_c.transform(test_c_s)[:, :C_PCA].astype(np.float32)

        # 主成分得分量纲差异大, 再按 fit 集标准化, 便于线性/MLP 共享同一输入
        scaler_pg = StandardScaler().fit(trt_pg[fit_mask])
        scaler_pc = StandardScaler().fit(trt_pc[fit_mask])
        trt_pg = scaler_pg.transform(trt_pg).astype(np.float32)
        test_pg = scaler_pg.transform(test_pg).astype(np.float32)
        trt_pc = scaler_pc.transform(trt_pc).astype(np.float32)
        test_pc = scaler_pc.transform(test_pc).astype(np.float32)

        scaler_stats = StandardScaler().fit(trt_stats[fit_mask])
        trt_stats_s = scaler_stats.transform(trt_stats).astype(np.float32)
        test_stats_s = scaler_stats.transform(test_stats).astype(np.float32)

        np.savez(
            PATHS.features / f"round_{k}_trt.npz",
            g=trt_g_s,
            c=trt_c_s,
            cond=trt_cond,
            pca_g=trt_pg,
            pca_c=trt_pc,
            stats=trt_stats_s,
            sig_id=folds["sig_id"].to_numpy().astype(str),
        )
        np.savez(
            PATHS.features / f"round_{k}_test.npz",
            g=test_g_s,
            c=test_c_s,
            cond=test_cond,
            pca_g=test_pg,
            pca_c=test_pc,
            stats=test_stats_s,
            sig_id=test_feat["sig_id"].to_numpy().astype(str),
            is_trt=test_is_trt,
        )

        payload = {
            "round": k,
            "scaler_g": scaler_g,
            "scaler_c": scaler_c,
            "pca_g": pca_g,
            "pca_c": pca_c,
            "scaler_pca_g": scaler_pg,
            "scaler_pca_c": scaler_pc,
            "scaler_stats": scaler_stats,
            "g_cols": g_cols,
            "c_cols": c_cols,
            "cond_cols": cond_names,
            "stats_cols": stats_names,
            "fit_mask": fit_mask,
        }
        with (PATHS.transformers / f"fold_{k}_transformers.pkl").open("wb") as fh:
            pickle.dump(payload, fh)
        config_manifest["transformers"][f"fold_{k}"] = f"transformers/fold_{k}_transformers.pkl"

        log(
            f"[round_{k}] 完成 ({time.time() - t0:.1f}s): g_pca 前 {G_PCA} 主成分累计解释方差 "
            f"{pca_g.explained_variance_ratio_[:G_PCA].sum():.4f}, "
            f"c_pca 前 {C_PCA} 累计 {pca_c.explained_variance_ratio_[:C_PCA].sum():.4f}"
        )

    # ---- PCA 完整解释方差谱 (取 round_0; 各折用同一份数据的不同 60% 子集拟合) ----
    g_ratio = np.asarray(pca_curves["g"][0])
    c_ratio = np.asarray(pca_curves["c"][0])
    log(f"[pca] round_0 完整方差谱: g {len(g_ratio)} 个分量, c {len(c_ratio)} 个分量")

    g_cum = np.cumsum(g_ratio)
    c_cum = np.cumsum(c_ratio)
    g_n95 = int(np.searchsorted(g_cum, 0.95) + 1) if g_cum[-1] >= 0.95 else -1
    c_n95 = int(np.searchsorted(c_cum, 0.95) + 1) if c_cum[-1] >= 0.95 else -1
    log(
        f"[pca] 达到 95% 解释方差所需主成分: g={g_n95} (共 {len(g_ratio)}), "
        f"c={c_n95} (共 {len(c_ratio)})"
    )

    table_rows = max(len(g_ratio), len(c_ratio))
    padded_g = np.full(table_rows, np.nan)
    padded_c = np.full(table_rows, np.nan)
    padded_g[: len(g_ratio)] = g_ratio
    padded_c[: len(c_ratio)] = c_ratio
    pd.DataFrame(
        {
            "component": np.arange(1, table_rows + 1),
            "g_explained_ratio": padded_g,
            "g_cumulative": np.nancumsum(padded_g),
            "c_explained_ratio": padded_c,
            "c_cumulative": np.nancumsum(padded_c),
        }
    ).to_csv(PATHS.tables / "pca_variance_table.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, ratio, cum, n_used, n95, label, color in (
        (axes[0], g_ratio, g_cum, G_PCA, g_n95, "g- 基因特征 (772)", "#2b6cb0"),
        (axes[1], c_ratio, c_cum, C_PCA, c_n95, "c- 细胞特征 (100)", "#c05621"),
    ):
        x = np.arange(1, len(ratio) + 1)
        ax.plot(x, cum, color=color, lw=2, label="累计解释方差")
        ax.bar(x, ratio, color=color, alpha=0.25, width=0.9, label="单个主成分")
        ax.axhline(0.95, color="#888", ls="--", lw=1, label="95% 阈值")
        ax.axvline(n_used, color="#d93025", ls=":", lw=1.6, label=f"采用 {n_used} 个主成分")
        if n95 > 0:
            ax.axvline(n95, color="#1e8e3e", ls="-.", lw=1.2, label=f"95% 需 {n95} 个")
        ax.set_xlabel("主成分序号")
        ax.set_ylabel("累计解释方差比例")
        ax.set_title(label)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("PCA 累计解释方差 (round_0 fit 集)", fontsize=12)
    fig.tight_layout()
    fig.savefig(PATHS.figures / "pca_explained_variance.png", dpi=150)
    plt.close(fig)

    config_manifest["pca_variance"] = {
        "source": "round_0 fit set",
        "g_explained_variance_ratio": g_ratio.tolist(),
        "g_cumulative": g_cum.tolist(),
        "c_explained_variance_ratio": c_ratio.tolist(),
        "c_cumulative": c_cum.tolist(),
        "g_n_components_for_95pct": g_n95,
        "c_n_components_for_95pct": c_n95,
        "g_cumulative_at_50": float(g_cum[G_PCA - 1]),
        "c_cumulative_at_15": float(c_cum[C_PCA - 1]),
        "per_round_g": pca_curves["g"],
        "per_round_c": pca_curves["c"],
    }

    # ---- 6 组特征配置 ----
    name_groups = {
        "g": g_cols,
        "c": c_cols,
        "cond": cond_names,
        "pca_g": [f"pca_g_{i}" for i in range(G_PCA)],
        "pca_c": [f"pca_c_{i}" for i in range(C_PCA)],
        "stats": stats_names,
    }
    for config_name, parts in common.CONFIG_SPECS.items():
        columns: list[str] = []
        for part in parts:
            columns.extend(name_groups[part])
        config_manifest["configs"][config_name] = {
            "parts": parts,
            "n_features": len(columns),
            "columns": columns,
        }
    (PATHS.root / "feature_configs.json").write_text(
        json.dumps(config_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for name, spec in config_manifest["configs"].items():
        log(f"[config] {name:<15} {spec['n_features']:>4} 维  <- {' + '.join(spec['parts'])}")
    log(f"[done] 特征缓存与配置已写入 {PATHS.root} (耗时 {time.time() - t_start:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

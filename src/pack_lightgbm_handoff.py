#!/usr/bin/env python3
"""打包 LightGBM 交付数据: handoff/lightgbm/

产出一个 **自包含** 目录, 队友只需要 numpy + pandas + lightgbm, 不需要本仓库的
代码、不需要原始 156 MB 的 train_features.csv, 也不会踩到特征/标签对不齐的坑:

    handoff/lightgbm/
      folds.csv                 五折划分 (与 data/processed/folds_drug_group.csv 逐字节等价)
      targets_scored.csv        206 维评分标签 (行序与 folds.csv 一致)
      targets_nonscored.csv     402 维辅助标签 (可选, 多任务/辅助目标用)
      features_trt.npz          g / c / cond / stats / sig_id / 特征名
      features_test.npz         同结构 + is_trt (测试集, 用于出预测/提交)
      manifest.json             形状、列名、sha256, 便于核对

为什么是原始特征而不是按折标准化后的缓存:
* 树模型对单调变换不敏感, 标准化对 LightGBM 没有收益, 却会把交付体积从
  78 MB 放大到 420 MB (5 轮 × 84 MB);
* PCA 分量只能在每轮 fit 集上拟合 (见 build_features.py), 无法"一次性"导出而不
  泄漏; 需要 PCA 的队友应直接读 results/features/round_{k}_trt.npz。
* cond / stats 是逐行确定性计算, 与折无关, 因此可以安全地一次性导出。

用法:
    python src/pack_lightgbm_handoff.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUT_DIR = ROOT / "handoff" / "lightgbm"

TIME_LEVELS = (24, 48, 72)
STAT_NAMES = ("mean", "std", "min", "max", "skew", "kurtosis")


def encode_conditions(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """与 build_features.encode_conditions 完全一致: cp_time one-hot(3) + cp_dose(1)。"""
    time_values = frame["cp_time"].to_numpy()
    cols = [np.isclose(time_values, t).astype(np.float32) for t in TIME_LEVELS]
    dose = (frame["cp_dose"].astype(str) == "D2").to_numpy(np.float32)
    matrix = np.column_stack([*cols, dose]).astype(np.float32)
    names = [f"cond_time_{t}" for t in TIME_LEVELS] + ["cond_dose_D2"]
    return matrix, names


def row_statistics(matrix: np.ndarray, prefix: str) -> tuple[np.ndarray, list[str]]:
    """与 build_features.row_statistics 完全一致 (常量行 NaN 置 0)。"""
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


def sha256_head(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    folds = pd.read_csv(PROCESSED / "folds_drug_group.csv")
    # pandas 3.x 的字符串列 to_numpy() 会得到 object 数组, npz 里无法用 allow_pickle=False 读回,
    # 因此统一转成定长 Unicode 数组。
    sig_order = np.asarray(folds["sig_id"].tolist(), dtype="U12")
    n_trt = len(folds)
    print(f"[input] 划分 {n_trt:,} 行, 折分布 {folds['outer_fold'].value_counts().sort_index().to_dict()}")

    raw = ROOT / "lish-moa"
    train_feat = pd.read_csv(raw / "train_features.csv")
    test_feat = pd.read_csv(raw / "test_features.csv")
    g_cols = [c for c in train_feat.columns if c.startswith("g-")]
    c_cols = [c for c in train_feat.columns if c.startswith("c-")]
    assert len(g_cols) == 772 and len(c_cols) == 100, (len(g_cols), len(c_cols))

    # 处理组按 folds 的 sig_id 顺序对齐 (下游标签文件本来就是这个顺序)
    trt = train_feat.set_index("sig_id").loc[sig_order].reset_index()
    assert np.array_equal(trt["sig_id"].to_numpy(), sig_order)
    assert (trt["cp_type"] == "trt_cp").all()

    g = trt[g_cols].to_numpy(np.float32)
    c = trt[c_cols].to_numpy(np.float32)
    cond, cond_names = encode_conditions(trt)
    stat_g, stat_g_names = row_statistics(g, "g")
    stat_c, stat_c_names = row_statistics(c, "c")
    stat_names = stat_g_names + stat_c_names
    stat = np.concatenate([stat_g, stat_c], axis=1)

    tg = test_feat[g_cols].to_numpy(np.float32)
    tc = test_feat[c_cols].to_numpy(np.float32)
    tcond, _ = encode_conditions(test_feat)
    tstat = np.concatenate([row_statistics(tg, "g")[0], row_statistics(tc, "c")[0]], axis=1)
    is_trt = (test_feat["cp_type"].astype(str) == "trt_cp").to_numpy(bool)

    np.savez_compressed(
        OUT_DIR / "features_trt.npz",
        g=g, c=c, cond=cond, stats=stat,
        sig_id=np.asarray(trt["sig_id"].tolist(), dtype="U12"),
        g_names=np.asarray(g_cols), c_names=np.asarray(c_cols),
        cond_names=np.asarray(cond_names), stats_names=np.asarray(stat_names),
    )
    np.savez_compressed(
        OUT_DIR / "features_test.npz",
        g=tg, c=tc, cond=tcond, stats=tstat,
        sig_id=np.asarray(test_feat["sig_id"].tolist(), dtype="U12"),
        is_trt=is_trt,
        g_names=np.asarray(g_cols), c_names=np.asarray(c_cols),
        cond_names=np.asarray(cond_names), stats_names=np.asarray(stat_names),
    )

    shutil.copy2(PROCESSED / "folds_drug_group.csv", OUT_DIR / "folds.csv")
    shutil.copy2(PROCESSED / "trt_targets_scored.csv", OUT_DIR / "targets_scored.csv")
    shutil.copy2(PROCESSED / "trt_targets_nonscored.csv", OUT_DIR / "targets_nonscored.csv")

    scored = pd.read_csv(OUT_DIR / "targets_scored.csv")
    label_names = [c for c in scored.columns if c != "sig_id"]
    assert np.array_equal(scored["sig_id"].to_numpy(), sig_order)
    assert len(label_names) == 206

    # 回读自检: 队友端 np.load 默认 allow_pickle=False, 任何 object 数组都会直接报错
    with np.load(OUT_DIR / "features_trt.npz", allow_pickle=False) as chk:
        for key in chk.files:
            assert chk[key].dtype != object, f"features_trt.npz[{key}] 是 object 数组"
        assert chk["g"].shape == (n_trt, 772) and chk["stats"].shape == (n_trt, 12)
        assert chk["sig_id"].shape == (n_trt,)
    with np.load(OUT_DIR / "features_test.npz", allow_pickle=False) as chk:
        for key in chk.files:
            assert chk[key].dtype != object, f"features_test.npz[{key}] 是 object 数组"
        assert chk["is_trt"].dtype == np.bool_ and int(chk["is_trt"].sum()) == int(is_trt.sum())

    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_folds": "data/processed/folds_drug_group.csv",
        "n_trt": int(n_trt),
        "n_test": int(len(test_feat)),
        "n_test_trt": int(is_trt.sum()),
        "n_labels_scored": len(label_names),
        "n_labels_nonscored": int(len(pd.read_csv(OUT_DIR / "targets_nonscored.csv").columns) - 1),
        "n_features": {
            "g": int(g.shape[1]), "c": int(c.shape[1]),
            "cond": int(cond.shape[1]), "stats": int(stat.shape[1]),
            "base": int(g.shape[1] + c.shape[1] + cond.shape[1]),
            "base_stats": int(g.shape[1] + c.shape[1] + cond.shape[1] + stat.shape[1]),
        },
        "folds": {str(k): int(v) for k, v in folds["outer_fold"].value_counts().sort_index().items()},
        "files": {
            p.name: {"bytes": p.stat().st_size, "sha256_16": sha256_head(p)}
            for p in sorted(OUT_DIR.iterdir()) if p.is_file()
        },
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    total = sum(v["bytes"] for v in manifest["files"].values())
    print(f"[done] {OUT_DIR}  ({total / 1e6:.1f} MB, {time.time() - t0:.1f}s)")
    for name, info in manifest["files"].items():
        print(f"  {name:24s} {info['bytes'] / 1e6:8.1f} MB  sha256:{info['sha256_16']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

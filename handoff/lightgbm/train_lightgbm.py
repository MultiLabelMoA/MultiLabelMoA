#!/usr/bin/env python3
"""LightGBM 五折基线 (自包含: 只依赖 numpy / pandas / lightgbm)。

用法
----
    pip install lightgbm
    python train_lightgbm.py                          # 全量 5 折 × 206 标签
    python train_lightgbm.py --quick                  # 30 秒冒烟测试
    python train_lightgbm.py --feature-set base_stats # 换特征组合
    python train_lightgbm.py --out-dir runs/lgb_v2    # 换输出目录

输入 (与本脚本同目录, 由 src/pack_lightgbm_handoff.py 生成)
-----------------------------------------------------------
    folds.csv             sig_id, drug_id, cp_time, cp_dose, outer_fold, round_0..round_4
    targets_scored.csv    206 维评分标签, 行序与 folds.csv 完全一致
    features_trt.npz      g(772) / c(100) / cond(4) / stats(12) / sig_id / 各分量列名
    features_test.npz     同结构 + is_trt (3982 行, 其中 trt_cp 3624 行)

评估协议 (必须与仓库其余模型一致, 否则结果不可比、也无法做 OOF 集成)
------------------------------------------------------------------
* 只评 206 个评分标签的 **列平均** 二元交叉熵: 先按标签算 BCE, 再对 206 列取平均。
* 每轮 round_k: fit=3 折, internal_val=1 折 (只用于早停), outer_val=1 折 (只用于打分)。
* 五折 outer 损失取均值 ± 标准差; OOF 是 21,948 × 206, 行序 = folds.csv 行序。
* 测试集预测 = 5 折模型概率均值, 且 ctl_vehicle 行 (358 条) 强制置 0。

本脚本刻意 **不使用 drug_id 作为特征**: 外层折按 drug_id 整组隔离, 验证集里的药物
在 fit 集中从未出现, drug_id 对模型无信息量; 而在随机划分下它会变成泄漏源。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

N_SCORED = 206
CONFIGS: dict[str, tuple[str, ...]] = {
    "base": ("g", "c", "cond"),
    "base_stats": ("g", "c", "cond", "stats"),
    "only_g": ("g", "cond"),
    "only_c": ("c", "cond"),
}


def columnwise_logloss(y_true: np.ndarray, prob: np.ndarray, eps: float = 1e-15) -> float:
    p = np.clip(prob.astype(np.float64), eps, 1.0 - eps)
    y = y_true.astype(np.float64)
    return float((-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))).mean(axis=0).mean())


def label_drug_share(folds: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """每个标签的阳性中, 最大药物组所占比例 (用于诊断, 不参与训练)。"""
    drug = folds["drug_id"].to_numpy()
    pos = y.sum(axis=0)
    shares = np.zeros(len(pos), dtype=np.float64)
    for j in range(len(pos)):
        if pos[j] > 0:
            shares[j] = float(pd.Series(y[:, j]).groupby(drug).sum().max() / pos[j])
    return shares


def dominant_labels(
    labels: list[str],
    shares: np.ndarray,
    positives: np.ndarray,
    threshold: float = 0.8,
    min_positives: int = 200,
):
    """找出"阳性样本被单个 drug_id 主导"的标签。

    分组划分下这类标签在 fit 集里几乎没有阳性: 例如 proteasome_inhibitor 的 726 个阳性
    有 718 个来自同一个药物组, 而该组整体落在同一折。任何诚实模型都只能预测接近 0,
    这一列的 BCE 因此由"概率下限有多深"决定, 而不是模型能力: GBDT 的叶子均值可以到
    1e-4, NN 的 sigmoid 通常停在 1e-3, 单这一列就能让列平均 BCE 相差 0.02 以上。
    而且哪一列"爆掉"随折而变 (哪个折恰好装着那个药物组), 逐折损失因此不可比。

    所以除官方 206 列指标外, 再报告一次剔除这些标签的指标, 供跨模型族比较。
    判定规则固定为: 最大药物组占阳性 >= threshold 且 阳性总数 >= min_positives。
    """
    return [
        (name, float(shares[j]))
        for j, name in enumerate(labels)
        if positives[j] >= min_positives and shares[j] >= threshold
    ]


def load_bundle(data_dir: Path, feature_set: str):
    folds = pd.read_csv(data_dir / "folds.csv")
    scored = pd.read_csv(data_dir / "targets_scored.csv")
    if not np.array_equal(folds["sig_id"].to_numpy(), scored["sig_id"].to_numpy()):
        raise ValueError("folds.csv 与 targets_scored.csv 的 sig_id 顺序不一致")
    labels = [c for c in scored.columns if c != "sig_id"]
    assert len(labels) == N_SCORED, f"评分标签应为 {N_SCORED} 列, 实际 {len(labels)}"
    y = scored[labels].to_numpy(np.float32)

    with np.load(data_dir / "features_trt.npz") as d:
        comps = {k: d[k] for k in ("g", "c", "cond", "stats")}
        names = np.concatenate([d[f"{k}_names"] for k in ("g", "c", "cond", "stats")])
        trt_sig = d["sig_id"]
    with np.load(data_dir / "features_test.npz") as d:
        test_comps = {k: d[k] for k in ("g", "c", "cond", "stats")}
        test_is_trt = d["is_trt"].astype(bool)
        test_sig = d["sig_id"]

    if not np.array_equal(trt_sig, folds["sig_id"].to_numpy()):
        raise ValueError("features_trt.npz 与 folds.csv 的 sig_id 顺序不一致")

    parts, name_parts, idx = [], [], 0
    for key in ("g", "c", "cond", "stats"):
        n = comps[key].shape[1]
        if key in CONFIGS[feature_set]:
            parts.append(comps[key])
            name_parts.append(names[idx : idx + n])
        idx += n
    X = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
    feature_names = np.concatenate(name_parts).tolist()

    parts, idx = [], 0
    for key in ("g", "c", "cond", "stats"):
        n = test_comps[key].shape[1]
        if key in CONFIGS[feature_set]:
            parts.append(test_comps[key])
        idx += n
    X_test = np.concatenate(parts, axis=1).astype(np.float32, copy=False)

    return folds, y, labels, X, feature_names, X_test, test_is_trt, test_sig


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="LightGBM 五折基线 (Kaggle MoA, 206 标签)")
    parser.add_argument("--data-dir", default=str(here))
    parser.add_argument("--out-dir", default=str(here / "lightgbm_results"))
    parser.add_argument("--feature-set", default="base_stats", choices=sorted(CONFIGS))
    parser.add_argument("--rounds", default="0,1,2,3,4", help="逗号分隔的轮次, 例如 0 或 0,1")
    parser.add_argument("--label-limit", type=int, default=0, help="只训练前 N 个标签 (0=全部, 调试用)")
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--feature-fraction", type=float, default=0.3)
    parser.add_argument("--bagging-fraction", type=float, default=0.8)
    parser.add_argument("--min-data-in-leaf", type=int, default=20)
    parser.add_argument("--lambda-l2", type=float, default=1.0)
    parser.add_argument("--max-bin", type=int, default=255)
    parser.add_argument("--num-boost-round", type=int, default=2000)
    parser.add_argument("--early-stopping", type=int, default=40)
    parser.add_argument("--threads", type=int, default=0, help="0 = 让 LightGBM 自己决定")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="1 折 / 5 标签 / 30 轮, 验证链路")
    args = parser.parse_args(argv)

    if args.quick:
        args.rounds = "0"
        args.label_limit = args.label_limit or 5
        args.num_boost_round = 30
        args.early_stopping = 10

    rounds = tuple(int(r) for r in args.rounds.split(",") if r.strip() != "")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    folds, y, labels, X, feature_names, X_test, test_is_trt, test_sig = load_bundle(
        Path(args.data_dir), args.feature_set
    )
    n_trt, n_test = X.shape[0], X_test.shape[0]
    n_labels_used = args.label_limit if args.label_limit > 0 else len(labels)
    drug_shares = label_drug_share(folds, y)
    dominant = dominant_labels(labels, drug_shares, y.sum(axis=0))
    dominant_names = {name for name, _ in dominant}
    keep_idx = np.array([j for j, name in enumerate(labels) if name not in dominant_names], dtype=int)
    print(
        f"[data] X={X.shape} ({args.feature_set})  X_test={X_test.shape}  "
        f"标签={n_labels_used}/206  轮次={rounds}"
    )
    if dominant:
        print("[warn] 单药物主导标签 (官方指标包含它们, 但跨模型族比较时建议同时看剔除后指标):")
        for name, share in dominant:
            print(f"       - {name}: 最大药物组占阳性 {share:.1%}")

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": args.lr,
        "num_leaves": args.num_leaves,
        "min_data_in_leaf": args.min_data_in_leaf,
        "feature_fraction": args.feature_fraction,
        "bagging_fraction": args.bagging_fraction,
        "bagging_freq": 1,
        "lambda_l2": args.lambda_l2,
        "max_bin": args.max_bin,
        "num_threads": args.threads,
        "verbosity": -1,
        "seed": args.seed,
        "deterministic": True,
        "force_row_wise": True,
    }

    oof = np.zeros((n_trt, len(labels)), dtype=np.float32)
    oof_mask = np.zeros(n_trt, dtype=bool)
    test_prob_sum = np.zeros((n_test, len(labels)), dtype=np.float32)
    fold_losses: list[float] = []
    fold_excl: list[float] = []
    fold_rows: list[dict] = []
    per_label = np.full((len(rounds), len(labels)), np.nan, dtype=np.float64)
    n_const = 0

    t_start = time.time()
    for fold_pos, k in enumerate(rounds):
        t_fold = time.time()
        role = folds[f"round_{k}"].to_numpy()
        m_fit, m_int, m_out = role == "fit", role == "internal_val", role == "outer_val"
        X_fit, X_int, X_out = X[m_fit], X[m_int], X[m_out]
        y_fit_all, y_int_all, y_out_all = y[m_fit], y[m_int], y[m_out]

        dtrain = lgb.Dataset(
            X_fit, label=y_fit_all[:, 0], feature_name=feature_names,
            free_raw_data=False, params=params,
        )
        dtrain.construct()
        dvalid = lgb.Dataset(
            X_int, label=y_int_all[:, 0], reference=dtrain,
            free_raw_data=False, params=params,
        )
        dvalid.construct()

        fold_pred = np.zeros((int(m_out.sum()), len(labels)), dtype=np.float32)
        fold_test = np.zeros((n_test, len(labels)), dtype=np.float32)
        best_iters = np.zeros(len(labels), dtype=np.int32)

        for j in range(n_labels_used):
            yf = y_fit_all[:, j]
            pos = float(yf.sum())
            if pos < 2:  # fit 集里几乎没有阳性: 用 fit 均值做常数预测, 不训练
                const = float(yf.mean())
                fold_pred[:, j] = const
                fold_test[:, j] = const
                n_const += 1
                continue
            dtrain.set_label(yf)
            dvalid.set_label(y_int_all[:, j])
            booster = lgb.train(
                params, dtrain, num_boost_round=args.num_boost_round,
                valid_sets=[dvalid],
                callbacks=[lgb.early_stopping(args.early_stopping, verbose=False)],
            )
            best = int(booster.best_iteration or args.num_boost_round)
            best_iters[j] = best
            fold_pred[:, j] = booster.predict(X_out, num_iteration=best)
            fold_test[:, j] = booster.predict(X_test, num_iteration=best)

        if n_labels_used < len(labels):
            fold_pred[:, n_labels_used:] = 0.0
            fold_test[:, n_labels_used:] = 0.0
        else:
            oof[m_out] = fold_pred
            oof_mask[m_out] = True
            test_prob_sum += fold_test

        fold_loss = columnwise_logloss(y_out_all[:, :n_labels_used], fold_pred[:, :n_labels_used])
        fold_losses.append(fold_loss)
        excl_idx = keep_idx[keep_idx < n_labels_used]
        fold_loss_excl = (
            columnwise_logloss(y_out_all[:, excl_idx], fold_pred[:, excl_idx])
            if len(excl_idx) else float("nan")
        )
        fold_excl.append(fold_loss_excl)
        for j in range(n_labels_used):
            per_label[fold_pos, j] = columnwise_logloss(y_out_all[:, j], fold_pred[:, j])
        fold_rows.append({
            "round": k,
            "outer_logloss": fold_loss,
            "outer_logloss_excl_dominant": fold_loss_excl,
            "n_fit": int(m_fit.sum()), "n_internal": int(m_int.sum()), "n_outer": int(m_out.sum()),
            "median_best_iteration": float(np.median(best_iters[:n_labels_used])),
            "seconds": time.time() - t_fold,
        })
        print(
            f"[round_{k}] outer={fold_loss:.6f}  excl_dominant={fold_loss_excl:.6f}  "
            f"best_iter_median={np.median(best_iters[:n_labels_used]):.0f}  {time.time() - t_fold:.0f}s"
        )

    elapsed = time.time() - t_start
    metrics: dict[str, object] = {
        "model": "lightgbm",
        "feature_set": args.feature_set,
        "n_features": int(X.shape[1]),
        "rounds": list(rounds),
        "params": {k: v for k, v in params.items() if k not in ("verbosity",)},
        "num_boost_round": args.num_boost_round,
        "early_stopping": args.early_stopping,
        "fold_logloss": fold_losses,
        "fold_logloss_mean": float(np.mean(fold_losses)),
        "fold_logloss_std": float(np.std(fold_losses)),
        "fold_logloss_excl_dominant": fold_excl,
        "fold_logloss_excl_dominant_mean": float(np.nanmean(fold_excl)),
        "dominant_labels": [{"label": n, "max_drug_share": round(s, 4)} for n, s in dominant],
        "seconds": elapsed,
        "n_constant_labels": int(n_const),
    }

    if oof_mask.all():
        metrics["oof_logloss"] = columnwise_logloss(y, oof)
        if len(keep_idx):
            metrics["oof_logloss_excl_dominant"] = columnwise_logloss(y[:, keep_idx], oof[:, keep_idx])
        np.save(out_dir / "oof_lightgbm.npy", oof)
        test_mean = test_prob_sum / len(rounds)
        test_mean[~test_is_trt] = 0.0  # ctl_vehicle 行按仓库约定置 0
        np.save(out_dir / "test_lightgbm.npy", test_mean)
        np.save(out_dir / "test_sig_id.npy", test_sig)
        print(f"[done] OOF logloss = {metrics['oof_logloss']:.6f} (官方口径: 206 列平均 BCE)")
        if len(keep_idx):
            print(
                f"[done] OOF logloss = {metrics['oof_logloss_excl_dominant']:.6f} "
                f"(剔除 {len(dominant)} 个单药物主导标签, {len(keep_idx)} 列)"
            )

    pd.DataFrame(fold_rows).to_csv(out_dir / "fold_metrics.csv", index=False)
    label_cols: dict[str, object] = {
        "label": labels[:n_labels_used],
        "positives_total": y[:, :n_labels_used].sum(axis=0).astype(int),
        "max_drug_share": drug_shares[:n_labels_used].round(4),
        "is_dominant": [name in dominant_names for name in labels[:n_labels_used]],
    }
    for i, k in enumerate(rounds):
        label_cols[f"round_{k}"] = per_label[i, :n_labels_used]
    pd.DataFrame(label_cols).to_csv(out_dir / "label_metrics.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[summary] {len(rounds)} 折均值 {metrics['fold_logloss_mean']:.6f} ± {metrics['fold_logloss_std']:.6f}"
        f"  剔除单药物主导标签后 {metrics['fold_logloss_excl_dominant_mean']:.6f}"
        f"  总耗时 {elapsed / 60:.1f} min  输出目录 {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

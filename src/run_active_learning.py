"""模块 4: 按药物分批的主动学习模拟。

场景固定为 ``folds_drug_group.csv`` 的 ``round_0``:
    * ``outer_val`` (4,389 条) 作为固定考场, 全程不参与训练/早停;
    * ``internal_val`` (4,390 条) 作为固定早停集, 不进入未标注药物池;
    * ``fit`` 集 (13,169 条) 的药物视为未标注药物池, 按 drug_id 整组加入训练集。

预算节点: 初始随机抽取 10% 药物, 之后每轮 +5%, 直到 70% —— 共 13 个节点。
三种查询策略 (各重复 3 个随机种子, 汇报均值±标准差):

    random       随机挑选下一批药物
    uncertainty  用当前模型的平均二元信息熵给候选药物打分, 取最高者
    diversity    在第 0 折 PCA 特征空间做药物级 K-Center 贪心最远点采样
"""

from __future__ import annotations

import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist

import common
from common import N_SCORED, PATHS, SEED, TrainConfig, log

STRATEGIES = ("random", "uncertainty", "diversity")
BUDGET_FRACTIONS = tuple(np.round(np.arange(0.10, 0.7001, 0.05), 2))
AL_SEEDS = (SEED, SEED + 1, SEED + 2)
LIGHT_CFG = dict(
    epochs=40,
    batch_size=256,
    lr=1e-3,
    weight_decay=1e-4,
    patience=6,
    scheduler="plateau",
    dropout=0.2,
    hidden=256,
    n_layers=2,
)


def entropy_scores(prob: np.ndarray) -> np.ndarray:
    """样本级平均二元信息熵: -(1/206) Σ [p log p + (1-p) log(1-p)]。"""
    p = np.clip(prob.astype(np.float64), 1e-7, 1.0 - 1e-7)
    ent = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    return ent.mean(axis=1)


def aggregate_by_drug(scores: np.ndarray, drug_index: np.ndarray, n_drugs: int) -> np.ndarray:
    """把样本级分数按药物取均值。"""
    total = np.bincount(drug_index, weights=scores, minlength=n_drugs)
    count = np.bincount(drug_index, minlength=n_drugs)
    return total / np.maximum(count, 1)


def select_uncertainty(
    model,
    X_pool: np.ndarray,
    drug_index: np.ndarray,
    n_drugs: int,
    candidates: np.ndarray,
    n_new: int,
    device,
) -> np.ndarray:
    logits = common.predict_logits(model, torch.as_tensor(X_pool, device=device))
    prob = torch.sigmoid(logits).cpu().numpy()
    drug_scores = aggregate_by_drug(entropy_scores(prob), drug_index, n_drugs)
    order = candidates[np.argsort(-drug_scores[candidates], kind="stable")]
    return order[:n_new]


def select_diversity(
    centroids: np.ndarray, labeled: np.ndarray, candidates: np.ndarray, n_new: int
) -> np.ndarray:
    """K-Center 贪心: 每次挑与已标注药物质心距离最远的候选药物。"""
    dist = cdist(centroids[candidates], centroids[labeled]).min(axis=1)
    picked: list[int] = []
    cand_list = candidates.copy()
    for _ in range(n_new):
        best_pos = int(np.argmax(dist))
        chosen = int(cand_list[best_pos])
        picked.append(chosen)
        new_dist = np.linalg.norm(centroids[candidates] - centroids[chosen], axis=1)
        dist = np.minimum(dist, new_dist)
        dist[best_pos] = -np.inf
    return np.asarray(picked, dtype=int)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="主动学习模拟")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seeds", type=int, default=None, help="重复的随机种子个数")
    args = parser.parse_args(argv)

    common.configure(args.results_dir, quick=args.quick)
    common.setup_matplotlib()
    t_start = time.time()
    common.banner("模块 4 | 主动学习模拟 (run_active_learning.py)")

    device = common.get_device()
    folds = common.load_folds("drug_group")
    y_scored, _, _ = common.load_targets()

    cfg = TrainConfig(**LIGHT_CFG)
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.quick:
        cfg.epochs = 2
        cfg.patience = 1
    fractions = (0.10, 0.30, 0.70) if args.quick else BUDGET_FRACTIONS
    seeds = (SEED,) if args.quick else AL_SEEDS
    if args.seeds:
        seeds = tuple(SEED + i for i in range(args.seeds))

    role = folds["round_0"].to_numpy()
    pool_mask = role == "fit"
    early_mask = role == "internal_val"
    exam_mask = role == "outer_val"
    assert (pool_mask | early_mask | exam_mask).all(), "三种角色没有覆盖全部记录"
    assert not (
        (pool_mask & early_mask) | (pool_mask & exam_mask) | (early_mask & exam_mask)
    ).any(), "药物池、早停集与考场必须互斥"
    log(
        f"[input] 未标注药物池: {int(pool_mask.sum()):,} 条样本, "
        f"早停 internal_val: {int(early_mask.sum()):,} 条, "
        f"考场 outer_val: {int(exam_mask.sum()):,} 条"
    )

    comps = common.load_round_components(0, "trt")
    X_all = common.assemble(comps, "base")
    X_pool = X_all[pool_mask]
    X_early = X_all[early_mask]
    X_exam = X_all[exam_mask]
    y_pool = y_scored[pool_mask]
    y_early = y_scored[early_mask]
    y_exam = y_scored[exam_mask]

    pool_drugs = folds.loc[pool_mask, "drug_id"].to_numpy()
    unique_drugs, drug_index = np.unique(pool_drugs, return_inverse=True)
    n_drugs = len(unique_drugs)
    log(f"[input] 药物池共 {n_drugs:,} 个 drug_id, 预算节点 {len(fractions)} 个: {list(fractions)}")

    # 多样性策略使用的药物质心 (第 0 折 PCA 特征)
    pca_space = np.concatenate([comps["pca_g"], comps["pca_c"]], axis=1)[pool_mask]
    centroids = np.zeros((n_drugs, pca_space.shape[1]), dtype=np.float64)
    np.add.at(centroids, drug_index, pca_space)
    centroids /= np.maximum(np.bincount(drug_index, minlength=n_drugs), 1)[:, None]

    targets = [int(round(frac * n_drugs)) for frac in fractions]
    targets = [int(v) for v in np.maximum.accumulate(targets)]
    log(f"[budget] 各节点目标药物数: {targets}")

    records: list[dict] = []
    for strategy in STRATEGIES:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            order = rng.permutation(n_drugs)
            labeled = np.zeros(n_drugs, dtype=bool)
            labeled[order[: targets[0]]] = True
            n_samples = int(labeled[drug_index].sum())
            log(f"  [{strategy} seed={seed}] 初始 {targets[0]} 个药物 / {n_samples:,} 条样本")

            for node, (frac, target) in enumerate(zip(fractions, targets)):
                if node > 0:
                    n_new = target - int(labeled.sum())
                    candidates = np.flatnonzero(~labeled)
                    if n_new > 0:
                        if strategy == "random":
                            picked = rng.choice(candidates, size=n_new, replace=False)
                        elif strategy == "uncertainty":
                            picked = select_uncertainty(
                                model, X_pool, drug_index, n_drugs, candidates, n_new, device
                            )
                        else:
                            picked = select_diversity(centroids, np.flatnonzero(labeled), candidates, n_new)
                        labeled[np.asarray(picked, dtype=int)] = True

                row_mask = labeled[drug_index]
                t_train = time.time()
                common.set_seed(seed)  # 建模型前固定种子, 保证同一 (策略, 种子) 可复现
                model = common.make_model("mlp", X_pool.shape[1], cfg)
                model, _, _, _ = common.train_model(
                    model,
                    X_pool[row_mask],
                    y_pool[row_mask],
                    X_early,
                    y_early,
                    cfg,
                    device,
                    n_eval_cols=N_SCORED,
                    seed=seed,
                )
                exam_logits = common.predict_logits(model, torch.as_tensor(X_exam, device=device))
                exam_prob = torch.sigmoid(exam_logits).cpu().numpy()
                exam_ll = common.columnwise_logloss(y_exam, exam_prob)
                train_seconds = time.time() - t_train
                records.append(
                    {
                        "strategy": strategy,
                        "seed": seed,
                        "node": node,
                        "budget_fraction": float(frac),
                        "n_drugs_labeled": int(labeled.sum()),
                        "n_samples": int(row_mask.sum()),
                        "outer_logloss": exam_ll,
                        "train_seconds": round(train_seconds, 3),
                    }
                )
                log(
                    f"    node={node} budget={frac:.0%} drugs={int(labeled.sum())} "
                    f"samples={int(row_mask.sum()):,} outer_logloss={exam_ll:.6f}"
                )
                # 保留 model: 下一个节点的不确定性查询要用它给候选池打分
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Full-budget reference: all fit-pool drugs (same model/early-stop/exam).
    full_rows: list[dict] = []
    for seed in seeds:
        common.set_seed(seed)
        t_full = time.time()
        model = common.make_model("mlp", X_pool.shape[1], cfg)
        model, _, _, _ = common.train_model(
            model,
            X_pool,
            y_pool,
            X_early,
            y_early,
            cfg,
            device,
            n_eval_cols=N_SCORED,
            seed=seed,
        )
        exam_logits = common.predict_logits(model, torch.as_tensor(X_exam, device=device))
        exam_prob = torch.sigmoid(exam_logits).cpu().numpy()
        exam_ll = common.columnwise_logloss(y_exam, exam_prob)
        full_rows.append(
            {
                "seed": seed,
                "n_drugs_labeled": int(n_drugs),
                "n_samples": int(len(X_pool)),
                "outer_logloss": float(exam_ll),
                "train_seconds": round(time.time() - t_full, 3),
            }
        )
        log(f"  [full budget seed={seed}] outer_logloss={exam_ll:.6f} time={time.time() - t_full:.2f}s")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    full_table = pd.DataFrame(full_rows)
    full_table.to_csv(PATHS.tables / "active_learning_full_budget.csv", index=False)
    log(f"[save] {PATHS.tables / 'active_learning_full_budget.csv'} ({len(full_table)} 行)")

    table = pd.DataFrame(records)
    table.to_csv(PATHS.tables / "active_learning_curve.csv", index=False)
    log(f"[save] {PATHS.tables / 'active_learning_curve.csv'} ({len(table)} 行)")

    # 学习曲线图
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    palette = {"random": "#718096", "uncertainty": "#2b6cb0", "diversity": "#c05621"}
    for strategy in STRATEGIES:
        sub = table[table["strategy"] == strategy]
        agg = sub.groupby("budget_fraction")["outer_logloss"].agg(["mean", "std"]).reset_index()
        ax.plot(agg["budget_fraction"], agg["mean"], marker="o", lw=2, color=palette[strategy], label=strategy)
        ax.fill_between(
            agg["budget_fraction"],
            agg["mean"] - agg["std"].fillna(0),
            agg["mean"] + agg["std"].fillna(0),
            color=palette[strategy],
            alpha=0.18,
        )
    full_mean = float(full_table["outer_logloss"].mean()) if len(full_table) else float("nan")
    if np.isfinite(full_mean):
        ax.axhline(
            full_mean,
            color="#2f855a",
            ls="--",
            lw=1.5,
            label=f"full budget ({full_mean:.5f})",
        )
    ax.set_xlabel("已标注药物比例")
    ax.set_ylabel("outer_val Log Loss (越低越好)")
    ax.set_title(f"主动学习模拟: 三种查询策略 ({len(seeds)} 个随机种子均值±标准差)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PATHS.figures / "active_learning_curve.png", dpi=150)
    plt.close(fig)
    log(f"[save] {PATHS.figures / 'active_learning_curve.png'}")

    pivot = table.groupby(["strategy", "budget_fraction"])["outer_logloss"].mean().unstack()
    log("[summary] 各策略平均 outer Log Loss:")
    for strategy in STRATEGIES:
        if strategy in pivot.index:
            vals = " ".join(f"{f:.0%}:{v:.5f}" for f, v in pivot.loc[strategy].items())
            log(f"  {strategy:<12} {vals}")

    log(f"[done] 主动学习模拟完成, 耗时 {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

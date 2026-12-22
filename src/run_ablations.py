"""三类控制变量消融实验。

1. 特征组合消融: 6 组特征配置 × 5 折 (folds_drug_group, 普通 mlp)。
2. 分折策略对照: folds_random vs folds_drug_group (base 特征, 普通 mlp)。
3. 多任务辅助标签消融: 仅 206 评分标签 vs 206 评分 + 402 非评分联合 BCE。

所有实验固定普通 mlp 的最优超参 (从 ``main_models_comparison.csv`` 读取, 缺失时用默认值)。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common
from common import N_SCORED, PATHS, TrainConfig, log

FEATURE_CONFIGS = ("base", "only_g", "only_c", "base_pca", "base_stats", "base_pca_stats")


def load_best_mlp_cfg(epochs: int, patience: int) -> tuple[TrainConfig, dict]:
    """从主实验表格中读取 mlp 的最优超参, 读不到则回退默认。"""
    overrides = {"lr": 1e-3, "dropout": 0.3, "hidden": 1024}
    path = PATHS.tables / "main_models_comparison.csv"
    if path.is_file():
        table = pd.read_csv(path)
        row = table[table["model"] == "mlp"]
        if len(row):
            try:
                overrides.update(json.loads(row.iloc[0]["best_params"]))
                log(f"[cfg] 采用主实验 mlp 最优超参: {overrides}")
            except Exception as exc:  # noqa: BLE001
                log(f"[warn] 解析 mlp 最优超参失败, 使用默认值: {exc}")
    else:
        log("[warn] 未找到 main_models_comparison.csv, 使用默认 mlp 超参")
    params = {"epochs": epochs, "batch_size": 512, "patience": patience, "scheduler": "plateau"}
    params.update(overrides)
    params.setdefault("weight_decay", 1e-4)
    return TrainConfig(**params), overrides


def ablation_features(folds, y_scored, cfg, device) -> pd.DataFrame:
    common.banner("消融 1 | 特征组合 (6 组配置 × 5 折)")
    rows = []
    base_oof = None
    for config in FEATURE_CONFIGS:
        t0 = time.time()
        result = common.run_cv(
            "mlp", cfg, config, folds, y_scored, device=device, collect_test=False, tag=f"feat:{config}"
        )
        oof_ll = common.oof_logloss(result["oof"], y_scored)
        if config == "base":
            base_oof = oof_ll
        rows.append(
            {
                "feature_config": config,
                "n_features": _n_features(config),
                "fold_logloss_mean": float(np.mean(result["fold_losses"])),
                "fold_logloss_std": float(np.std(result["fold_losses"])),
                "oof_logloss": oof_ll,
                "seconds": time.time() - t0,
            }
        )
        log(f"[feat] {config:<15} OOF={oof_ll:.6f} ({time.time() - t0:.0f}s)")

    table = pd.DataFrame(rows)
    table["delta_vs_base"] = table["oof_logloss"] - float(table.loc[table["feature_config"] == "base", "oof_logloss"].iloc[0])
    table = table.sort_values("delta_vs_base").reset_index(drop=True)
    table.to_csv(PATHS.tables / "ablation_features.csv", index=False)
    log(f"[save] {PATHS.tables / 'ablation_features.csv'}")
    return table


_N_FEATURE_CACHE: dict[str, int] = {}


def _n_features(config: str) -> int:
    if not _N_FEATURE_CACHE:
        manifest = common.load_config_manifest()
        for name, spec in manifest["configs"].items():
            _N_FEATURE_CACHE[name] = int(spec["n_features"])
    return _N_FEATURE_CACHE.get(config, -1)


FEATURE_LABELS = {
    "base": "base (876d)\ng- + c- + cond",
    "only_g": "only_g (776d)\ng- + cond",
    "only_c": "only_c (104d)\nc- + cond",
    "base_pca": "base_pca (941d)\ng- + c- + cond + PCA(50+15)",
    "base_stats": "base_stats (888d)\ng- + c- + cond + 12 行统计",
    "base_pca_stats": "base_pca_stats (953d)\ng- + c- + cond + PCA(50+15) + 12 行统计",
}

FEATURE_NOTE = (
    "注：cond = cp_time 3 列 one-hot + cp_dose D2；PCA(50+15) 指 g- 50 维 + c- 15 维；"
    "12 行统计 = g-/c- 的 mean/std/min/max/skew/kurtosis。"
)


def _feature_plot_data(table: pd.DataFrame):
    ordered = table.sort_values("oof_logloss").reset_index(drop=True)
    labels = [FEATURE_LABELS.get(c, c) for c in ordered["feature_config"]]
    return ordered, labels


def _draw_feature_oof(ax, ordered: pd.DataFrame, labels: list[str], show_labels: bool = True) -> None:
    y = np.arange(len(ordered))
    vals = ordered["oof_logloss"].to_numpy(dtype=float)
    base_val = float(ordered.loc[ordered["feature_config"] == "base", "oof_logloss"].iloc[0])
    colors = []
    for i, (cfg, _v) in enumerate(zip(ordered["feature_config"], vals)):
        if cfg == "base":
            colors.append("#a0aec0")
        elif i == 0:
            colors.append("#2f855a")
        else:
            colors.append("#2b6cb0")
    xmin, xmax = 0.02125, 0.02212
    ax.hlines(y, xmin, vals, color=colors, lw=2.4, alpha=0.9)
    ax.scatter(vals, y, s=72, color=colors, zorder=3, edgecolor="white", linewidth=0.8)
    ax.axvline(base_val, color="#718096", ls="--", lw=1.0, zorder=0)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(len(ordered) - 0.5, -0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels if show_labels else [], fontsize=9)
    ax.set_xlabel("OOF Log Loss（x 轴放大；越低越好）", fontsize=10)
    ax.set_title("6 组特征配置的 OOF Log Loss", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    for yi, v in zip(y, vals):
        ax.text(v, yi - 0.24, f"{v:.5f}", va="center", ha="center", fontsize=8.5, color="#1a202c",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.6))


def _draw_feature_delta(ax, ordered: pd.DataFrame, labels: list[str], show_labels: bool = True) -> None:
    y = np.arange(len(ordered))
    deltas = ordered["delta_vs_base"].to_numpy(dtype=float)
    colors = ["#2f855a" if d < 0 else ("#a0aec0" if abs(d) < 1e-12 else "#c53030") for d in deltas]
    ax.barh(y, deltas, color=colors, height=0.55, alpha=0.9)
    ax.axvline(0, color="#4a5568", lw=1)
    ax.set_xlim(-0.00078, 0.00010)
    ax.set_ylim(len(ordered) - 0.5, -0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels if show_labels else [], fontsize=9)
    ax.set_xlabel("相对 base 的 Δ（负值 = 更好）", fontsize=10)
    ax.set_title("特征组合消融：Δ vs base", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    for yi, v in zip(y, deltas):
        if v < 0:
            ax.text(v - 0.000015, yi, f"{v:+.5f}", va="center", ha="right", fontsize=8.5, color="#1a202c")
        else:
            ax.text(v + 0.000015, yi, f"{v:+.5f}", va="center", ha="left", fontsize=8.5, color="#1a202c")


def plot_feature_ablation(table: pd.DataFrame, path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ordered, labels = _feature_plot_data(table)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Combined two-panel figure (kept for compatibility).
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
    _draw_feature_oof(axes[0], ordered, labels, show_labels=True)
    _draw_feature_delta(axes[1], ordered, labels, show_labels=False)
    fig.subplots_adjust(left=0.33, right=0.98, top=0.88, bottom=0.22, wspace=0.08)
    fig.text(0.01, 0.015, FEATURE_NOTE, fontsize=8, color="#4a5568")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Standalone OOF figure.
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    _draw_feature_oof(ax, ordered, labels, show_labels=True)
    fig.subplots_adjust(left=0.38, right=0.98, top=0.90, bottom=0.22)
    fig.text(0.01, 0.015, FEATURE_NOTE, fontsize=8, color="#4a5568")
    fig.savefig(path.parent / "ablation_features_oof.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Standalone delta figure.
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    _draw_feature_delta(ax, ordered, labels, show_labels=True)
    fig.subplots_adjust(left=0.38, right=0.98, top=0.90, bottom=0.22)
    fig.text(0.01, 0.015, FEATURE_NOTE, fontsize=8, color="#4a5568")
    fig.savefig(path.parent / "ablation_features_delta.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def ablation_splits(folds_drug, y_scored, cfg, device) -> pd.DataFrame:
    common.banner("消融 2 | 分折策略 (drug_id 分组 vs 随机)")
    folds_random = common.load_folds("random")
    rows = []
    for name, folds in (("drug_group", folds_drug), ("random", folds_random)):
        t0 = time.time()
        result = common.run_cv(
            "mlp", cfg, "base", folds, y_scored, device=device, collect_test=False, tag=f"split:{name}"
        )
        oof_ll = common.oof_logloss(result["oof"], y_scored)
        if name == "random":
            common.save_npy(PATHS.preds / "mlp_random_split_oof.npy", result["oof"])
            log(f"[save] {PATHS.preds / 'mlp_random_split_oof.npy'}")
        rows.append(
            {
                "split": name,
                "fold_logloss_mean": float(np.mean(result["fold_losses"])),
                "fold_logloss_std": float(np.std(result["fold_losses"])),
                "oof_logloss": oof_ll,
                "fold_logloss": json.dumps([round(v, 6) for v in result["fold_losses"]]),
                "seconds": time.time() - t0,
            }
        )
        log(f"[split] {name:<12} OOF={oof_ll:.6f}")
    table = pd.DataFrame(rows)
    table["delta_vs_drug_group"] = table["oof_logloss"] - float(
        table.loc[table["split"] == "drug_group", "oof_logloss"].iloc[0]
    )
    table.to_csv(PATHS.tables / "ablation_splits.csv", index=False)
    log(f"[save] {PATHS.tables / 'ablation_splits.csv'}")
    return table


def ablation_multitask(folds, y_scored, y_aux, cfg, device) -> pd.DataFrame:
    common.banner("消融 3 | 单任务 vs 多任务辅助标签")
    rows = []
    best_multitask: dict | None = None
    for task in ("scored", "multitask"):
        t0 = time.time()
        result = common.run_cv(
            "mlp",
            cfg,
            "base",
            folds,
            y_scored,
            y_aux=y_aux,
            task=task,
            device=device,
            collect_test=(task == "multitask"),
            tag=f"task:{task}",
        )
        oof_ll = common.oof_logloss(result["oof"], y_scored)
        rows.append(
            {
                "task": "仅 206 评分标签" if task == "scored" else "206 评分 + 402 非评分",
                "n_outputs": N_SCORED if task == "scored" else N_SCORED + y_aux.shape[1],
                "fold_logloss_mean": float(np.mean(result["fold_losses"])),
                "fold_logloss_std": float(np.std(result["fold_losses"])),
                "oof_logloss": oof_ll,
                "seconds": time.time() - t0,
            }
        )
        if task == "multitask":
            best_multitask = {"oof": result["oof"], "test_preds": result["test_preds"]}
        log(f"[task] {task:<10} OOF={oof_ll:.6f}")

    table = pd.DataFrame(rows)
    base_ll = float(table.loc[table["task"] == "仅 206 评分标签", "oof_logloss"].iloc[0])
    table["delta_vs_single"] = table["oof_logloss"] - base_ll
    table.to_csv(PATHS.tables / "ablation_multitask.csv", index=False)
    log(f"[save] {PATHS.tables / 'ablation_multitask.csv'}")

    multi_ll = float(table.loc[table["task"].str.startswith("206 评分 +"), "oof_logloss"].iloc[0])
    if best_multitask is not None and multi_ll < base_ll:
        common.save_npy(PATHS.preds / "mlp_multitask_oof.npy", best_multitask["oof"])
        test_mean = np.mean(np.stack(best_multitask["test_preds"], axis=0), axis=0).astype(np.float32)
        common.save_npy(PATHS.preds / "mlp_multitask_test_mean.npy", test_mean)
        log("[save] 多任务优于单任务, 已保存其 OOF 与测试预测供后续融合")
    else:
        log("[info] 多任务未超过单任务, 不额外保存预测")
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="三类消融实验")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(argv)

    common.configure(args.results_dir, quick=args.quick)
    common.setup_matplotlib()
    t_start = time.time()
    common.banner("模块 3 | 消融实验 (run_ablations.py)")

    epochs = args.epochs if args.epochs is not None else (2 if args.quick else 80)
    patience = 1 if args.quick else 10
    device = common.get_device()
    folds = common.load_folds("drug_group")
    y_scored, y_aux, _ = common.load_targets()
    cfg, _ = load_best_mlp_cfg(epochs, patience)

    feature_table = ablation_features(folds, y_scored, cfg, device)
    plot_feature_ablation(feature_table, PATHS.figures / "ablation_features.png")
    log(f"[save] {PATHS.figures / 'ablation_features.png'}")

    ablation_splits(folds, y_scored, cfg, device)
    ablation_multitask(folds, y_scored, y_aux, cfg, device)

    log(f"[done] 消融实验完成, 耗时 {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

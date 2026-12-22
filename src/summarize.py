"""模块 5: 自动生成验收报告 ``results/OVERNIGHT_SUMMARY.md``。

汇总五部分内容:
    1. 5 个主/对照模型的五折与 OOF 成绩、参数量、训练耗时
    2. 6 组特征消融的分数与相对 base 的差值
    3. 药物分组 vs 随机分折、单任务 vs 多任务辅助标签
    4. 主动学习在 20%/30%/50% 预算下三种策略的得分
    5. 全部 .npy / .pkl / .png / .csv 产物清单与完整性检查
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import common
from common import PATHS, log

AL_FRACTIONS = (0.20, 0.30, 0.50)


def read_table(name: str) -> pd.DataFrame | None:
    path = PATHS.tables / name
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        log(f"[warn] 读取 {name} 失败: {exc}")
        return None


def md_table(frame: pd.DataFrame, float_fmt: str = "{:.6f}") -> list[str]:
    """把 DataFrame 渲染成 Markdown 表格 (数值列按 float_fmt 格式化)。"""
    cols = list(frame.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for col in cols:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                cells.append("—" if np.isnan(value) else float_fmt.format(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def section_main_models(lines: list[str]) -> None:
    lines.append("## 1. 主模型与结构对照 (folds_drug_group, base 特征)")
    lines.append("")
    table = read_table("main_models_comparison.csv")
    if table is None:
        lines.append("_缺少 main_models_comparison.csv_")
        lines.append("")
        return
    table = table.copy()
    if "fold_logloss_mean" in table:
        table["五折 outer (均值±标准差)"] = table.apply(
            lambda r: f"{r['fold_logloss_mean']:.6f} ± {r['fold_logloss_std']:.6f}", axis=1
        )
    view = pd.DataFrame(
        {
            "模型": table["model"],
            "参数量": table["n_params"].map(lambda v: f"{int(v):,}"),
            "五折 outer": table["五折 outer (均值±标准差)"],
            "OOF Log Loss": table["oof_logloss"].astype(float),
            "单折平均耗时(s)": table["mean_train_seconds_per_fold"].astype(float),
            "最优超参": table["best_params"],
        }
    ).sort_values("OOF Log Loss")
    lines.extend(md_table(view))
    lines.append("")
    best = view.iloc[0]
    lines.append(
        f"**最优模型**: `{best['模型']}` (OOF Log Loss = {best['OOF Log Loss']:.6f})。"
    )
    base_row = table[table["model"] == "base_rate"]
    if len(base_row):
        base_ll = float(base_row.iloc[0]["oof_logloss"])
        lines.append("")
        lines.append(
            f"参照: `base_rate` 常数基线 (直接用 fit 集的标签阳性率预测) OOF = {base_ll:.6f}; "
            f"最优模型相对该基线降低 {(base_ll - best['OOF Log Loss']) / base_ll:.1%}。"
        )
    lines.append("")


def section_hparams(lines: list[str]) -> None:
    table = read_table("hparam_tuning.csv")
    if table is None:
        return
    lines.append("### 1.1 超参搜索结果")
    lines.append("")
    grouped = (
        table.dropna(subset=["internal_logloss"])
        .groupby(["model", "config_id", "params"])["internal_logloss"]
        .mean()
        .reset_index()
        .sort_values(["model", "internal_logloss"])
    )
    best_rows = grouped.groupby("model").first().reset_index()
    view = pd.DataFrame(
        {
            "模型": best_rows["model"],
            "最优参数": best_rows["params"],
            "internal Log Loss (5 折均值)": best_rows["internal_logloss"].astype(float),
        }
    )
    lines.extend(md_table(view))
    lines.append("")


def section_feature_ablation(lines: list[str]) -> None:
    lines.append("## 2. 特征组合消融 (普通 mlp)")
    lines.append("")
    table = read_table("ablation_features.csv")
    if table is None:
        lines.append("_缺少 ablation_features.csv_")
        lines.append("")
        return
    view = pd.DataFrame(
        {
            "特征配置": table["feature_config"],
            "维度": table["n_features"].astype(int),
            "五折 outer (均值±标准差)": table.apply(
                lambda r: f"{r['fold_logloss_mean']:.6f} ± {r['fold_logloss_std']:.6f}", axis=1
            ),
            "OOF Log Loss": table["oof_logloss"].astype(float),
            "Δ vs base": table["delta_vs_base"].astype(float),
        }
    ).sort_values("OOF Log Loss")
    lines.extend(md_table(view))
    lines.append("")
    best = view.iloc[0]
    delta = best["Δ vs base"]
    lines.append(
        f"最佳配置 `{best['特征配置']}`: OOF = {best['OOF Log Loss']:.6f} (Δ vs base = {delta:+.6f})。"
    )
    lines.append("")


def section_split_and_multitask(lines: list[str]) -> None:
    lines.append("## 3. 分折策略与多任务辅助标签")
    lines.append("")
    lines.append("### 3.1 药物分组 vs 随机分折")
    lines.append("")
    table = read_table("ablation_splits.csv")
    if table is None:
        lines.append("_缺少 ablation_splits.csv_")
    else:
        view = pd.DataFrame(
            {
                "划分": table["split"],
                "五折 outer (均值±标准差)": table.apply(
                    lambda r: f"{r['fold_logloss_mean']:.6f} ± {r['fold_logloss_std']:.6f}", axis=1
                ),
                "OOF Log Loss": table["oof_logloss"].astype(float),
                "Δ vs drug_group": table["delta_vs_drug_group"].astype(float),
            }
        )
        lines.extend(md_table(view))
        random_row = table[table["split"] == "random"]
        group_row = table[table["split"] == "drug_group"]
        if len(random_row) and len(group_row):
            gap = float(random_row.iloc[0]["oof_logloss"]) - float(group_row.iloc[0]["oof_logloss"])
            lines.append("")
            lines.append(
                f"随机分折的 OOF 比药物分组低 {gap:+.6f}。随机分折会让同一药物的记录同时出现在 "
                "训练与验证集中，该差距应理解为**药物身份泄漏**带来的乐观偏差，而不是更强的泛化能力。"
            )
    lines.append("")
    lines.append("### 3.2 单任务 vs 多任务辅助标签")
    lines.append("")
    table = read_table("ablation_multitask.csv")
    if table is None:
        lines.append("_缺少 ablation_multitask.csv_")
    else:
        view = pd.DataFrame(
            {
                "任务设置": table["task"],
                "输出维度": table["n_outputs"].astype(int),
                "五折 outer (均值±标准差)": table.apply(
                    lambda r: f"{r['fold_logloss_mean']:.6f} ± {r['fold_logloss_std']:.6f}", axis=1
                ),
                "OOF Log Loss": table["oof_logloss"].astype(float),
                "Δ vs 单任务": table["delta_vs_single"].astype(float),
            }
        )
        lines.extend(md_table(view))
    lines.append("")


def section_active_learning(lines: list[str]) -> None:
    lines.append("## 4. 主动学习模拟 (round_0, 考场 = outer_val)")
    lines.append("")
    table = read_table("active_learning_curve.csv")
    if table is None:
        lines.append("_缺少 active_learning_curve.csv_")
        lines.append("")
        return
    rows = []
    for strategy in ("random", "uncertainty", "diversity"):
        sub = table[table["strategy"] == strategy]
        if sub.empty:
            continue
        record: dict[str, object] = {"策略": strategy}
        for frac in AL_FRACTIONS:
            cell = sub[np.isclose(sub["budget_fraction"], frac)]["outer_logloss"]
            record[f"{frac:.0%} 预算"] = (
                f"{cell.mean():.6f} ± {cell.std(ddof=0):.6f}" if len(cell) else "—"
            )
        record["节点数"] = int(sub["node"].nunique())
        record["重复种子"] = int(sub["seed"].nunique())
        rows.append(record)
    lines.extend(md_table(pd.DataFrame(rows)))
    lines.append("")
    sub50 = table[np.isclose(table["budget_fraction"], 0.50)]
    if not sub50.empty:
        means = sub50.groupby("strategy")["outer_logloss"].mean().sort_values()
        best_strategy = means.index[0]
        lines.append(
            f"50% 预算下最优策略为 `{best_strategy}` (平均 Log Loss = {means.iloc[0]:.6f}); "
            f"最差为 `{means.index[-1]}` ({means.iloc[-1]:.6f})。"
        )
        lines.append("")


def inventory(lines: list[str]) -> None:
    lines.append("## 5. 产物清单与完整性检查")
    lines.append("")
    patterns = ("**/*.npy", "**/*.npz", "**/*.pkl", "**/*.png", "**/*.csv", "**/*.json")
    seen: dict[Path, str] = {}
    for pattern in patterns:
        for path in sorted(PATHS.root.glob(pattern)):
            seen[path] = pattern
    rows = []
    n_bad = 0
    for path, pattern in sorted(seen.items()):
        rel = path.relative_to(PATHS.root).as_posix()
        size = path.stat().st_size
        status = "OK"
        detail = ""
        if size == 0:
            status = "EMPTY"
        elif pattern in ("**/*.npy", "**/*.npz"):
            try:
                if pattern == "**/*.npy":
                    arr = np.load(path)
                    detail = f"shape={tuple(arr.shape)}"
                    if arr.size and not np.isfinite(arr).all():
                        status = "NaN/Inf"
                    elif arr.size == 0:
                        status = "EMPTY"
                else:
                    with np.load(path, allow_pickle=False) as data:
                        detail = f"{len(data.files)} 个数组"
            except Exception as exc:  # noqa: BLE001
                status = "UNREADABLE"
                detail = str(exc)[:40]
        elif pattern == "**/*.pkl":
            detail = f"{size / 1e6:.2f} MB"
        elif pattern == "**/*.png":
            detail = f"{size / 1e3:.0f} kB"
        elif pattern == "**/*.csv":
            try:
                detail = f"{len(pd.read_csv(path, usecols=[0]))} 行"
            except Exception:  # noqa: BLE001
                detail = "—"
        if status != "OK":
            n_bad += 1
        rows.append({"文件": f"`{rel}`", "类型": path.suffix, "大小": f"{size / 1e3:.0f} kB", "详情": detail, "状态": status})
    lines.extend(md_table(pd.DataFrame(rows)))
    lines.append("")
    lines.append(f"共 {len(rows)} 个产物, 异常 {n_bad} 个。")
    lines.append("")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成验收报告")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    common.configure(args.results_dir, quick=args.quick)
    common.banner("模块 5 | 汇总报告 (summarize.py)")

    lines: list[str] = []
    lines.append("# MoA 整夜实验流水线 · 验收报告")
    lines.append("")
    lines.append(f"- 生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 结果目录: `{PATHS.root}`")
    lines.append(f"- 全局随机种子: `SEED = {common.SEED}`")
    lines.append(f"- 评估指标: 处理组 206 个评分标签上的列平均二元交叉熵 (Log Loss, 越低越好)")
    try:
        import torch

        device_desc = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        lines.append(f"- 计算设备: {device_desc} (torch {torch.__version__})")
    except Exception:  # noqa: BLE001
        pass
    lines.append("")

    section_main_models(lines)
    section_hparams(lines)
    section_feature_ablation(lines)
    section_split_and_multitask(lines)
    section_active_learning(lines)
    inventory(lines)

    report_path = PATHS.root / "OVERNIGHT_SUMMARY.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"[save] {report_path} ({len(lines)} 行)")
    log(f"[done] 汇总完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

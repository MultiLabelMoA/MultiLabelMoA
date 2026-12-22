#!/usr/bin/env python3
"""Plot the loss-function comparison and calibration diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "figures" / "loss_experiments.png"
LOSSES = ["bce", "label_smoothing", "class_weight", "both"]
LOSS_LABELS = {
    "bce": "普通 BCE",
    "label_smoothing": "标签平滑 ε=0.1",
    "class_weight": "类别加权（sqrt 逆频率）",
    "both": "两者结合",
}
COLORS = {
    "bce": "#2b6cb0",
    "label_smoothing": "#dd6b20",
    "class_weight": "#2f855a",
    "both": "#805ad5",
}
SPLITS = ["drug_group", "Dplus", "E"]
SPLIT_LABELS = {"drug_group": "drug_group", "Dplus": "D+", "E": "E"}


def main() -> int:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    m = pd.read_csv(RES / "loss_experiments" / "summary_mean.csv")
    y = pd.read_csv(ROOT / "data" / "processed" / "trt_targets_scored.csv")
    label_cols = [c for c in y.columns if c != "sig_id"]
    y = y[label_cols].to_numpy(np.float32)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: OOF 206 mean +/- std, grouped by split.
    x = np.arange(len(SPLITS))
    width = 0.2
    for i, loss in enumerate(LOSSES):
        sub = m[m["loss"] == loss].set_index("split").reindex(SPLITS)
        means = sub["oof206_mean"].to_numpy(float)
        stds = sub["oof206_std"].fillna(0).to_numpy(float)
        pos = x + (i - 1.5) * width
        axes[0].bar(pos, means, width, yerr=stds, capsize=3, label=LOSS_LABELS[loss],
                    color=COLORS[loss], alpha=0.88)
        for p, v in zip(pos, means):
            axes[0].text(p, v + 0.0015, f"{v:.4f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([SPLIT_LABELS[s] for s in SPLITS])
    axes[0].set_ylabel("OOF Log Loss（206 列，越低越好）")
    axes[0].set_title("损失函数对照：OOF Log Loss（3 seeds 均值 ± 标准差）", fontsize=11, fontweight="bold")
    axes[0].set_ylim(0, 0.079)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.5, loc="upper left", ncol=2)

    # Right: calibration on drug_group seed 42.
    cal_rows = []
    for loss in LOSSES:
        oof = np.load(RES / "loss_experiments" / "drug_group" / loss / "seed42" / "oof.npy")
        cal_rows.append(
            {
                "loss": loss,
                "pos": float(oof[y == 1].mean()),
                "neg": float(oof[y == 0].mean()),
            }
        )
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(RES / "loss_experiments" / "calibration.csv", index=False)
    x2 = np.arange(len(LOSSES))
    width2 = 0.36
    axes[1].bar(x2 - width2 / 2, cal["pos"], width2, label="阳性样本平均预测概率", color="#c53030", alpha=0.85)
    axes[1].bar(x2 + width2 / 2, cal["neg"], width2, label="阴性样本平均预测概率", color="#718096", alpha=0.85)
    for xi, v in zip(x2 - width2 / 2, cal["pos"]):
        axes[1].text(xi, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    for xi, v in zip(x2 + width2 / 2, cal["neg"]):
        axes[1].text(xi, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([LOSS_LABELS[l] for l in LOSSES], rotation=15, ha="right", fontsize=8)
    axes[1].set_ylabel("平均预测概率")
    axes[1].set_title("校准诊断：drug_group seed 42", fontsize=11, fontweight="bold")
    axes[1].set_ylim(0, 0.18)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

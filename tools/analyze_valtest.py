#!/usr/bin/env python3
"""Analyze the 4-train / 1-val+test protocol against the original 3-role protocol.

Outputs:
  results/valtest_sweep/decomposition.csv
  results/valtest_sweep/decomposition_pivot_206.csv
  results/valtest_sweep/decomposition_pivot_203.csv
  results/figures/valtest_protocol.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
NEW = RES / "valtest_sweep"
MODELS = [
    "lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn",
    "clustered_branch_1dcnn", "deepinsight_2dcnn",
]
EXISTING = {"lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn"}
SPLITS = ["drug_group", "Dplus", "E"]
DOMINANT = ["proteasome_inhibitor", "nfkb_inhibitor", "hmgcr_inhibitor"]


def old_oof_path(split: str, model: str) -> Path:
    if split == "drug_group":
        if model in EXISTING:
            return RES / "preds" / f"{model}_oof.npy"
        return RES / "extra_models" / model / "oof.npy"
    return RES / "split_sweep" / split / model / "oof.npy"


def per_label_loss(y: np.ndarray, prob: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    p = np.clip(prob.astype(np.float64), eps, 1.0 - eps)
    yy = y.astype(np.float64)
    return -(yy * np.log(p) + (1.0 - yy) * np.log(1.0 - p)).mean(axis=0)


def main() -> int:
    y_df = pd.read_csv(ROOT / "data" / "processed" / "trt_targets_scored.csv")
    labels = [c for c in y_df.columns if c != "sig_id"]
    y = y_df[labels].to_numpy(np.float32)
    dom_idx = [labels.index(c) for c in DOMINANT]
    other_mask = np.ones(len(labels), dtype=bool)
    other_mask[dom_idx] = False

    rows = []
    for split in SPLITS:
        for model in MODELS:
            old_path = old_oof_path(split, model)
            new_path = NEW / split / model / "oof.npy"
            if not old_path.is_file() or not new_path.is_file():
                print(f"[skip] {split}/{model}")
                continue
            old = np.load(old_path)
            new = np.load(new_path)
            a = per_label_loss(y, old)
            b = per_label_loss(y, new)
            d = b - a
            rows.append(
                {
                    "split": split,
                    "model": model,
                    "old_206": float(a.mean()),
                    "new_206": float(b.mean()),
                    "delta_206": float(d.mean()),
                    "old_203": float(a[other_mask].mean()),
                    "new_203": float(b[other_mask].mean()),
                    "delta_203": float(d[other_mask].mean()),
                    "old_dom3": float(a[dom_idx].mean()),
                    "new_dom3": float(b[dom_idx].mean()),
                    "delta_dom3": float(d[dom_idx].mean()),
                    "dom3_contrib_to_206_delta": float(d[dom_idx].sum() / len(labels)),
                    "other203_contrib_to_206_delta": float(d[other_mask].sum() / len(labels)),
                    "old_dom_each": " / ".join(f"{labels[i]}={a[i]:.4f}" for i in dom_idx),
                    "new_dom_each": " / ".join(f"{labels[i]}={b[i]:.4f}" for i in dom_idx),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(NEW / "decomposition.csv", index=False)

    for col, tag in (("delta_206", "206"), ("delta_203", "203")):
        pivot = df.pivot(index="model", columns="split", values=col).reindex(MODELS)[SPLITS]
        pivot.to_csv(NEW / f"decomposition_pivot_{tag}.csv")

    print("=== decomposition: new (4-train/1-val+test) minus old (3-role) ===")
    show = df[
        [
            "split", "model", "old_206", "new_206", "delta_206",
            "old_203", "new_203", "delta_203", "delta_dom3",
            "dom3_contrib_to_206_delta", "other203_contrib_to_206_delta",
        ]
    ].sort_values(["split", "model"])
    print(show.to_string(index=False, float_format=lambda v: f"{v:.6f}"))

    # Figure: per-split 206 old vs new + delta decomposition.
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), sharey=True)
    x = np.arange(len(MODELS))
    width = 0.38
    short = {
        "lr": "LR", "mlp": "MLP", "res_mlp": "ResMLP", "proj_1dcnn": "Proj1DCNN",
        "direct_1dcnn": "Direct1DCNN", "clustered_branch_1dcnn": "Cluster1DCNN",
        "deepinsight_2dcnn": "DeepInsight",
    }
    for ax, split in zip(axes, SPLITS):
        sub = df[df["split"] == split].set_index("model").reindex(MODELS)
        ax.bar(x - width / 2, sub["old_206"], width, label="旧：3 训练 / 1 验证 / 1 测试", color="#a0aec0")
        ax.bar(x + width / 2, sub["new_206"], width, label="新：4 训练 / 1 验证+测试", color="#2b6cb0")
        ax.set_xticks(x)
        ax.set_xticklabels([short[m] for m in MODELS], rotation=35, ha="right", fontsize=8)
        ax.set_title({"drug_group": "drug_group", "Dplus": "D+", "E": "E"}[split], fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        if split == "drug_group":
            ax.set_ylabel("OOF Log Loss（206 列，越低越好）")
            ax.legend(fontsize=8)
    fig.suptitle("两种五折协议的 OOF 对比（新协议：4 折训练，1 折同时做验证与测试）", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = RES / "figures" / "valtest_protocol.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[saved] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

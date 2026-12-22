#!/usr/bin/env python3
"""Summarize Muon sweeps: Muon vs AdamW under both protocols, and 3-role vs 4+1."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MUON = RES / "muon_sweep"
MODELS = [
    "lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn",
    "clustered_branch_1dcnn", "deepinsight_2dcnn",
]
SPLITS = ["drug_group", "Dplus", "E"]
SPLIT_SHORT = {"drug_group": "drug_group", "Dplus": "D+", "E": "E"}
SHORT = {
    "lr": "LR", "mlp": "MLP", "res_mlp": "ResMLP", "proj_1dcnn": "Proj1DCNN",
    "direct_1dcnn": "Direct1DCNN", "clustered_branch_1dcnn": "Cluster1DCNN",
    "deepinsight_2dcnn": "DeepInsight",
}


def load_muon(protocol: str) -> pd.DataFrame:
    p = MUON / protocol / "oof_losses_21.csv"
    df = pd.read_csv(p)
    return df[["model", "split", "oof_logloss_206", "oof_logloss_203_excl_dominant"]].rename(
        columns={
            "oof_logloss_206": f"muon_{protocol}_206",
            "oof_logloss_203_excl_dominant": f"muon_{protocol}_203",
        }
    )


def main() -> int:
    three = load_muon("three")
    valtest = load_muon("valtest")
    adam_three = pd.read_csv(RES / "split_sweep" / "oof_losses_21.csv")[
        ["model", "split", "oof_logloss_206", "oof_logloss_203_excl_dominant"]
    ].rename(columns={"oof_logloss_206": "adam_three_206", "oof_logloss_203_excl_dominant": "adam_three_203"})
    adam_valtest = pd.read_csv(RES / "valtest_sweep" / "oof_losses_valtest.csv")[
        ["model", "split", "oof_logloss_206", "oof_logloss_203_excl_dominant"]
    ].rename(columns={"oof_logloss_206": "adam_valtest_206", "oof_logloss_203_excl_dominant": "adam_valtest_203"})

    df = (
        three.merge(valtest, on=["model", "split"])
        .merge(adam_three, on=["model", "split"])
        .merge(adam_valtest, on=["model", "split"])
    )
    df["muon_three_vs_adam_206"] = df["muon_three_206"] - df["adam_three_206"]
    df["muon_three_vs_adam_203"] = df["muon_three_203"] - df["adam_three_203"]
    df["muon_valtest_vs_adam_206"] = df["muon_valtest_206"] - df["adam_valtest_206"]
    df["muon_valtest_vs_adam_203"] = df["muon_valtest_203"] - df["adam_valtest_203"]
    df["valtest_minus_three_muon_206"] = df["muon_valtest_206"] - df["muon_three_206"]
    df["valtest_minus_three_adam_206"] = df["adam_valtest_206"] - df["adam_three_206"]
    df["valtest_minus_three_muon_203"] = df["muon_valtest_203"] - df["muon_three_203"]
    df = df.sort_values(["split", "model"]).reset_index(drop=True)
    df.to_csv(MUON / "combined_21.csv", index=False)

    for col, tag in (
        ("muon_three_206", "muon_three_206"),
        ("muon_valtest_206", "muon_valtest_206"),
        ("muon_three_vs_adam_206", "muon_three_vs_adam_206"),
        ("muon_valtest_vs_adam_206", "muon_valtest_vs_adam_206"),
        ("valtest_minus_three_muon_206", "valtest_minus_three_muon_206"),
    ):
        pivot = df.pivot(index="model", columns="split", values=col).reindex(MODELS)[SPLITS]
        pivot.to_csv(MUON / f"pivot_{tag}.csv")

    print("=== Muon vs AdamW (3-role) ===")
    print(
        df[["split", "model", "adam_three_206", "muon_three_206", "muon_three_vs_adam_206",
            "adam_three_203", "muon_three_203", "muon_three_vs_adam_203"]]
        .to_string(index=False, float_format=lambda v: f"{v:.6f}")
    )
    print("\n=== Muon vs AdamW (4+1) ===")
    print(
        df[["split", "model", "adam_valtest_206", "muon_valtest_206", "muon_valtest_vs_adam_206",
            "adam_valtest_203", "muon_valtest_203", "muon_valtest_vs_adam_203"]]
        .to_string(index=False, float_format=lambda v: f"{v:.6f}")
    )

    summary = pd.DataFrame(
        [
            {
                "protocol": "three",
                "adam_mean_206": df["adam_three_206"].mean(),
                "muon_mean_206": df["muon_three_206"].mean(),
                "delta_206": df["muon_three_vs_adam_206"].mean(),
                "adam_mean_203": df["adam_three_203"].mean(),
                "muon_mean_203": df["muon_three_203"].mean(),
                "delta_203": df["muon_three_vs_adam_203"].mean(),
                "muon_better_206": int((df["muon_three_vs_adam_206"] < 0).sum()),
                "muon_better_203": int((df["muon_three_vs_adam_203"] < 0).sum()),
            },
            {
                "protocol": "valtest",
                "adam_mean_206": df["adam_valtest_206"].mean(),
                "muon_mean_206": df["muon_valtest_206"].mean(),
                "delta_206": df["muon_valtest_vs_adam_206"].mean(),
                "adam_mean_203": df["adam_valtest_203"].mean(),
                "muon_mean_203": df["muon_valtest_203"].mean(),
                "delta_203": df["muon_valtest_vs_adam_203"].mean(),
                "muon_better_206": int((df["muon_valtest_vs_adam_206"] < 0).sum()),
                "muon_better_203": int((df["muon_valtest_vs_adam_203"] < 0).sum()),
            },
        ]
    )
    summary.to_csv(MUON / "summary_muon_vs_adam.csv", index=False)
    print("\n=== summary ===")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.6f}"))

    # Protocol comparison under Muon and AdamW.
    proto = pd.DataFrame(
        [
            {
                "optimizer": "AdamW",
                "three_mean_206": df["adam_three_206"].mean(),
                "valtest_mean_206": df["adam_valtest_206"].mean(),
                "delta_valtest_minus_three": df["valtest_minus_three_adam_206"].mean(),
                "three_mean_203": df["adam_three_203"].mean(),
                "valtest_mean_203": df["adam_valtest_203"].mean(),
            },
            {
                "optimizer": "Muon",
                "three_mean_206": df["muon_three_206"].mean(),
                "valtest_mean_206": df["muon_valtest_206"].mean(),
                "delta_valtest_minus_three": df["valtest_minus_three_muon_206"].mean(),
                "three_mean_203": df["muon_three_203"].mean(),
                "valtest_mean_203": df["muon_valtest_203"].mean(),
            },
        ]
    )
    proto.to_csv(MUON / "protocol_comparison.csv", index=False)
    print("\n=== protocol comparison (4+1 minus 3-role) ===")
    print(proto.to_string(index=False, float_format=lambda v: f"{v:.6f}"))

    # Figure: 3 panels, 4 bars per model.
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8), sharey=True)
    x = np.arange(len(MODELS))
    width = 0.2
    series = [
        ("adam_three_206", "AdamW · 3-role", "#a0aec0"),
        ("muon_three_206", "Muon · 3-role", "#2b6cb0"),
        ("adam_valtest_206", "AdamW · 4+1", "#9ae6b4"),
        ("muon_valtest_206", "Muon · 4+1", "#2f855a"),
    ]
    for ax, split in zip(axes, SPLITS):
        sub = df[df["split"] == split].set_index("model").reindex(MODELS)
        for i, (col, label, color) in enumerate(series):
            ax.bar(x + (i - 1.5) * width, sub[col], width, label=label, color=color, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in MODELS], rotation=35, ha="right", fontsize=8)
        ax.set_title(SPLIT_SHORT[split], fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        if split == "drug_group":
            ax.set_ylabel("OOF Log Loss（206 列，越低越好）")
            ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    fig.suptitle("Muon vs AdamW 与两种五折协议：21 个 OOF（206 列）", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = RES / "figures" / "muon_comparison.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[saved] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

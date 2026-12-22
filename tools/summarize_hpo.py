#!/usr/bin/env python3
"""Summarize hyperparameter search and D+/E verification.

Reads:
    results/hpo/<model>/tuning_results.csv
    results/hpo/<model>/best/metrics.json
    results/hpo/verify/{Dplus,E}/<model>/metrics.json
    results/split_sweep/oof_losses_21.csv   (locked-config baseline)

Writes:
    results/hpo/summary.csv
    results/hpo/oof_losses_best_21.csv
    results/hpo/oof_losses_pivot_best_206.csv
    results/hpo/oof_losses_pivot_best_203.csv
    results/hpo/baseline_vs_tuned_21.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
HPO = RES / "hpo"
MODEL_ORDER = [
    "lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn",
    "clustered_branch_1dcnn", "deepinsight_2dcnn",
]
SPLITS = ["drug_group", "Dplus", "E"]


def main() -> int:
    baseline = pd.read_csv(RES / "split_sweep" / "oof_losses_21.csv")
    baseline = baseline[["model", "split", "oof_logloss_206", "oof_logloss_203_excl_dominant"]].rename(
        columns={"oof_logloss_206": "baseline_206", "oof_logloss_203_excl_dominant": "baseline_203"}
    )
    base_map = baseline.set_index(["model", "split"])

    rows = []
    tuned_rows = []
    for model in MODEL_ORDER:
        model_dir = HPO / model
        tuning_path = model_dir / "tuning_results.csv"
        best_metrics_path = model_dir / "best" / "metrics.json"
        best_config_path = model_dir / "best" / "config.json"
        if not (tuning_path.is_file() and best_metrics_path.is_file() and best_config_path.is_file()):
            print(f"[skip] {model}: missing tuning/best files")
            continue
        tuning = pd.read_csv(tuning_path)
        best_metrics = json.loads(best_metrics_path.read_text(encoding="utf-8"))
        best_config = json.loads(best_config_path.read_text(encoding="utf-8"))
        base_row = tuning[tuning["config_id"].str.endswith("_base")].iloc[0]
        best_row = tuning.loc[tuning["oof_logloss_206"].idxmin()]
        row = {
            "model": model,
            "n_configs": int(len(tuning)),
            "baseline_config": str(base_row["config_id"]),
            "baseline_oof206": float(base_row["oof_logloss_206"]),
            "baseline_oof203": float(base_row["oof_logloss_203_excl_dominant"]),
            "best_config": str(best_config["config_id"]),
            "best_oof206": float(best_metrics["oof_logloss"]),
            "best_oof203": float(best_metrics["oof_logloss_excl_dominant"]),
            "delta_206": float(best_metrics["oof_logloss"]) - float(base_row["oof_logloss_206"]),
            "delta_203": float(best_metrics["oof_logloss_excl_dominant"]) - float(base_row["oof_logloss_203_excl_dominant"]),
            "n_params_best": int(best_metrics["n_params"]),
            "best_total_seconds": float(best_metrics["total_seconds"]),
            "baseline_check_delta": float(base_row["oof_logloss_206"]) - float(base_map.loc[(model, "drug_group"), "baseline_206"]),
        }
        # D+/E verification.
        for split in ("Dplus", "E"):
            vpath = HPO / "verify" / split / model / "metrics.json"
            if vpath.is_file():
                vm = json.loads(vpath.read_text(encoding="utf-8"))
                row[f"{split}_oof206"] = float(vm["oof_logloss"])
                row[f"{split}_oof203"] = float(vm["oof_logloss_excl_dominant"])
                row[f"{split}_delta_206"] = float(vm["oof_logloss"]) - float(base_map.loc[(model, split), "baseline_206"])
                row[f"{split}_delta_203"] = float(vm["oof_logloss_excl_dominant"]) - float(base_map.loc[(model, split), "baseline_203"])
                tuned_rows.append(
                    {
                        "model": model,
                        "split": split,
                        "oof_logloss_206": float(vm["oof_logloss"]),
                        "oof_logloss_203_excl_dominant": float(vm["oof_logloss_excl_dominant"]),
                        "source": str(vpath.relative_to(ROOT)),
                    }
                )
            else:
                row[f"{split}_oof206"] = float("nan")
                row[f"{split}_oof203"] = float("nan")
                row[f"{split}_delta_206"] = float("nan")
                row[f"{split}_delta_203"] = float("nan")
        tuned_rows.append(
            {
                "model": model,
                "split": "drug_group",
                "oof_logloss_206": float(best_metrics["oof_logloss"]),
                "oof_logloss_203_excl_dominant": float(best_metrics["oof_logloss_excl_dominant"]),
                "source": str((model_dir / "best" / "metrics.json").relative_to(ROOT)),
            }
        )
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(HPO / "summary.csv", index=False)
    print("=== HPO summary ===")
    print(
        summary[
            [
                "model", "n_configs", "baseline_oof206", "best_oof206", "delta_206",
                "Dplus_oof206", "Dplus_delta_206", "E_oof206", "E_delta_206",
                "best_config",
            ]
        ].to_string(index=False, float_format=lambda v: f"{v:.6f}"),
        flush=True,
    )

    tuned = pd.DataFrame(tuned_rows)
    tuned.to_csv(HPO / "oof_losses_best_21.csv", index=False)
    for col, tag in (("oof_logloss_206", "206"), ("oof_logloss_203_excl_dominant", "203")):
        pivot = tuned.pivot(index="model", columns="split", values=col).reindex(MODEL_ORDER)[SPLITS]
        pivot.to_csv(HPO / f"oof_losses_pivot_best_{tag}.csv")

    # Baseline vs tuned for all 21 cells.
    merged = tuned.merge(
        baseline.rename(
            columns={
                "oof_logloss_206": "baseline_206",
                "oof_logloss_203_excl_dominant": "baseline_203",
            }
        ),
        on=["model", "split"], how="left",
    )
    merged["delta_206"] = merged["oof_logloss_206"] - merged["baseline_206"]
    merged["delta_203"] = merged["oof_logloss_203_excl_dominant"] - merged["baseline_203"]
    merged.to_csv(HPO / "baseline_vs_tuned_21.csv", index=False)
    print("\n=== best tuned 21 OOF (206) ===")
    print(
        tuned.pivot(index="model", columns="split", values="oof_logloss_206")
        .reindex(MODEL_ORDER)[SPLITS]
        .to_string(float_format=lambda v: f"{v:.6f}"),
        flush=True,
    )
    print(f"\n[saved] {HPO / 'summary.csv'}")

    # Recommended configuration: adopt tuned config only when it transfers to D+/E.
    # res_mlp's best-on-drug_group config did not transfer; proj_1dcnn had no gain.
    recommended = {
        "lr": ("lr_02_lr3e2", "tuned"),
        "mlp": ("mlp_01_h256", "tuned"),
        "res_mlp": ("res_00_base", "baseline"),
        "proj_1dcnn": ("proj_00_base", "baseline"),
        "direct_1dcnn": ("direct_03_drop1", "tuned"),
        "clustered_branch_1dcnn": ("clust_03_drop1", "tuned"),
        "deepinsight_2dcnn": ("deep_07_k5", "tuned"),
    }
    rec_rows = []
    for model in MODEL_ORDER:
        cfg_id, kind = recommended[model]
        for split in SPLITS:
            if kind == "tuned":
                src = (
                    HPO / model / "best" / "metrics.json"
                    if split == "drug_group"
                    else HPO / "verify" / split / model / "metrics.json"
                )
                m = json.loads(src.read_text(encoding="utf-8"))
                row = {
                    "model": model,
                    "split": split,
                    "config_id": cfg_id,
                    "kind": kind,
                    "oof_logloss_206": float(m["oof_logloss"]),
                    "oof_logloss_203_excl_dominant": float(m["oof_logloss_excl_dominant"]),
                    "source": str(src.relative_to(ROOT)),
                }
            else:
                row = {
                    "model": model,
                    "split": split,
                    "config_id": cfg_id,
                    "kind": kind,
                    "oof_logloss_206": float(base_map.loc[(model, split), "baseline_206"]),
                    "oof_logloss_203_excl_dominant": float(base_map.loc[(model, split), "baseline_203"]),
                    "source": "results/split_sweep/oof_losses_21.csv",
                }
            rec_rows.append(row)
    rec = pd.DataFrame(rec_rows)
    rec.to_csv(HPO / "oof_losses_recommended_21.csv", index=False)
    for col, tag in (("oof_logloss_206", "206"), ("oof_logloss_203_excl_dominant", "203")):
        rec.pivot(index="model", columns="split", values=col).reindex(MODEL_ORDER)[SPLITS].to_csv(
            HPO / f"oof_losses_pivot_recommended_{tag}.csv"
        )
    print("\n=== recommended 21 OOF (206) ===")
    print(
        rec.pivot(index="model", columns="split", values="oof_logloss_206")
        .reindex(MODEL_ORDER)[SPLITS]
        .to_string(float_format=lambda v: f"{v:.6f}"),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

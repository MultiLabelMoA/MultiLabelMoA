#!/usr/bin/env python3
"""Read-only numerical checks for the MoA project reassessment.

This script does not fit models, change saved predictions or select a final
calibration rule.  It recomputes the documented probability-floor diagnostics
and checks that the two mean-reduction descriptions of BCE are identical.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FLOORS = (0.0, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3)


def column_losses(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-15, 1 - 1e-15)
    y = y.astype(np.float64, copy=False)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p)).mean(axis=0)


def load_predictions(scored: pd.DataFrame) -> tuple[np.ndarray, list[str], dict[str, np.ndarray]]:
    labels = [column for column in scored if column != "sig_id"]
    y = scored[labels].to_numpy(np.float32)
    preds = {
        name: np.load(ROOT / "results" / "preds" / f"{name}_oof.npy")
        for name in ("base_rate", "mlp", "res_mlp", "proj_1dcnn")
    }
    for name, pred in preds.items():
        if pred.shape != y.shape:
            raise ValueError(f"{name}: prediction shape {pred.shape}, expected {y.shape}")
        if not np.isfinite(pred).all():
            raise ValueError(f"{name}: predictions contain NaN/inf")
        if ((pred < 0) | (pred > 1)).any():
            raise ValueError(f"{name}: prediction outside [0,1]")
    return y, labels, preds


def dominant_mask(folds: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    positives = y.sum(axis=0)
    shares = np.array(
        [
            pd.Series(y[:, j]).groupby(folds["drug_id"].to_numpy()).sum().max()
            / max(positives[j], 1)
            for j in range(y.shape[1])
        ]
    )
    return (positives >= 200) & (shares >= 0.8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "reassessment")
    parser.add_argument("--lightgbm-e-run", type=Path, help="校验 E-V2.3 OOF 并单独报告其指标")
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    scored = pd.read_csv(ROOT / "data" / "processed" / "trt_targets_scored.csv")
    y, labels, preds = load_predictions(scored)
    scored_ids = scored["sig_id"].to_numpy()
    folds = pd.read_csv(ROOT / "data" / "processed" / "folds_drug_group.csv")
    if not np.array_equal(folds["sig_id"].to_numpy(), scored_ids):
        raise ValueError("Folds and target rows do not follow the same sig_id order")
    keep = ~dominant_mask(folds, y)
    if args.lightgbm_e_run is not None:
        sys.path.insert(0, str(ROOT))
        from handoff.lightgbm.moa_lightgbm_e.oof_contract import evaluate_standalone

        lightgbm_e = evaluate_standalone(args.lightgbm_e_run, scored, folds)

    # BCE's two reductions have a different order of operations, not weights.
    p64 = np.clip(preds["mlp"].astype(np.float64), 1e-15, 1 - 1e-15)
    y64 = y.astype(np.float64)
    element_losses = -(y64 * np.log(p64) + (1 - y64) * np.log1p(-p64))
    reduction_difference = abs(element_losses.mean() - element_losses.mean(axis=0).mean())
    if reduction_difference > 1e-12:
        raise AssertionError(f"Unexpected difference in BCE reductions: {reduction_difference}")

    rows = []
    for floor in FLOORS:
        for name, pred in preds.items():
            calibrated = np.clip(pred, floor, 1 - floor) if floor else pred
            per_label = column_losses(y, calibrated)
            rows.append(
                {
                    "model": name,
                    "probability_floor": floor,
                    "n_exact_zero": int((pred == 0).sum()),
                    "n_exact_one": int((pred == 1).sum()),
                    "oof_206": float(per_label.mean()),
                    "oof_203_excl_dominant": float(per_label[keep].mean()),
                }
            )
    diagnostics = pd.DataFrame(rows)
    diagnostics.to_csv(out_dir / "probability_floor_diagnostics.csv", index=False)

    blend_names = ("mlp", "res_mlp", "proj_1dcnn")
    blends = {
        "proj_1dcnn": preds["proj_1dcnn"],
        "three_model_equal": np.mean([preds[name] for name in blend_names], axis=0),
    }
    blend_scores = {name: float(column_losses(y, pred).mean()) for name, pred in blends.items()}

    # Conventional Jeffreys smoothing is a fixed baseline correction, not a
    # searched calibration rule.  It is fitted independently in every round.
    smoothed_baseline = np.zeros_like(y, dtype=np.float64)
    for k in range(5):
        role = folds[f"round_{k}"].to_numpy()
        fit = role == "fit"
        rate = (y[fit].sum(axis=0, dtype=np.float64) + 0.5) / (fit.sum() + 1.0)
        smoothed_baseline[role == "outer_val"] = rate
    smoothed_baseline_score = float(column_losses(y, smoothed_baseline).mean())
    best_model_score = blend_scores["proj_1dcnn"]

    summary = {
        "reduction_mean_absolute_difference": reduction_difference,
        "n_rows": len(y),
        "n_labels": len(labels),
        "excluded_dominant_labels": [name for name, excluded in zip(labels, ~keep) if excluded],
        "probability_floors_are_diagnostics_not_cross_validated": True,
        "blend_oof_206": blend_scores,
        "baseline_oof_206": float(column_losses(y, preds["base_rate"]).mean()),
        "baseline_jeffreys_smoothed_oof_206": smoothed_baseline_score,
        "proj_1dcnn_relative_gain_vs_smoothed_baseline": (
            smoothed_baseline_score - best_model_score
        ) / smoothed_baseline_score,
        "note": (
            "The best floor in this table must not be reported as new validated performance. "
            "Calibration parameters must be selected within the training side of each fold. "
            "These existing matrices use the strict drug-group folds."
        ),
    }
    if args.lightgbm_e_run is not None:
        summary["lightgbm_e_standalone"] = lightgbm_e
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(diagnostics.to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved diagnostics to {out_dir}")


if __name__ == "__main__":
    main()

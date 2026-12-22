#!/usr/bin/env python3
"""Decompose the final-handoff change for proj_1dcnn / mlp into feature and smoothing effects.

2x2 table: feature_config in {base (876), base_pca_stats (953)} x smoothing in {0, 0.001}.
The two corners (base, 0) and (base_pca_stats, 0.001) are read from existing runs;
this script only trains the other two corners.

Output: results/final_handoff/effect_decomposition.csv
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import common
import extra_preprocessing as ep
import models
import train_split_sweep as base
from train_final_handoff import build_cfg, build_feature_matrices
from train_loss_experiments import WeightedSmoothedBCE

OUT = ROOT / "results" / "final_handoff"
MODELS = ["proj_1dcnn", "mlp"]
CONFIGS = ["base", "base_pca_stats"]
SMOOTHINGS = [0.0, 0.001]


def run(model_name: str, feature_config: str, smoothing: float, data: dict, device) -> dict:
    folds = data["folds"]
    y = data["y"]
    keep = base.dominant_keep_mask(folds, y)
    cfg = build_cfg(model_name, "best")
    oof = np.full((len(y), common.N_SCORED), np.nan, dtype=np.float32)
    for k in range(5):
        role = folds[f"round_{k}"].to_numpy()
        fit_mask, int_mask, out_mask = role == "fit", role == "internal_val", role == "outer_val"
        tr = common.load_round_components(k, "trt")
        X = build_feature_matrices(tr, model_name) if feature_config == "base_pca_stats" else common.assemble(tr, feature_config)
        common.set_seed(42)
        model = models.build_model(model_name, X.shape[1], common.N_SCORED, cfg).to(device)
        loss_fn = WeightedSmoothedBCE(pos_weight=None, smoothing=smoothing).to(device) if smoothing > 0 else None
        model, _, _, _ = common.train_model(
            model, X[fit_mask], y[fit_mask], X[int_mask], y[int_mask],
            cfg, device, n_eval_cols=common.N_SCORED, seed=42, loss_fn=loss_fn,
        )
        logits = common.predict_logits(model, torch.as_tensor(X[out_mask], device=device))
        oof[out_mask] = torch.sigmoid(logits[:, :common.N_SCORED]).cpu().numpy()
    return {
        "model": model_name,
        "feature_config": feature_config,
        "n_features": int(X.shape[1]),
        "smoothing": smoothing,
        "oof_logloss_206": float(common.columnwise_logloss(y, oof)),
        "oof_logloss_203": float(common.columnwise_logloss(y[:, keep], oof[:, keep])),
    }


def main() -> int:
    data = ep.load_extra_data(folds_file=ROOT / "data" / "processed" / "folds_drug_group.csv")
    device = base.get_device()
    rows = []
    for m in MODELS:
        # corners already available
        old = np.load(ROOT / "results" / "preds" / f"{m}_oof.npy")
        new = np.load(OUT / m / "oof.npy")
        keep = base.dominant_keep_mask(data["folds"], data["y"])
        rows.append({
            "model": m, "feature_config": "base", "n_features": 876, "smoothing": 0.0,
            "oof_logloss_206": float(common.columnwise_logloss(data["y"], old)),
            "oof_logloss_203": float(common.columnwise_logloss(data["y"][:, keep], old[:, keep])),
            "source": "existing",
        })
        rows.append({
            "model": m, "feature_config": "base_pca_stats", "n_features": 953, "smoothing": 0.001,
            "oof_logloss_206": float(common.columnwise_logloss(data["y"], new)),
            "oof_logloss_203": float(common.columnwise_logloss(data["y"][:, keep], new[:, keep])),
            "source": "final_handoff",
        })
        # missing corners
        for fc, sm in [("base", 0.001), ("base_pca_stats", 0.0)]:
            t0 = time.time()
            r = run(m, fc, sm, data, device)
            r["source"] = "trained_here"
            r["seconds"] = round(time.time() - t0, 1)
            rows.append(r)
            print(r, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "effect_decomposition.csv", index=False)
    for m in MODELS:
        sub = df[df["model"] == m].set_index(["feature_config", "smoothing"])["oof_logloss_206"]
        print(f"\n=== {m}: 2x2 OOF 206 ===")
        print(sub.unstack().round(6).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

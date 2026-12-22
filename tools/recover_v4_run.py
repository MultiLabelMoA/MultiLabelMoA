#!/usr/bin/env python3
"""Recover metrics.json for a v4 run whose OOF/test arrays were saved but whose
final metric-writing step failed (e.g. transient MemoryError).

Usage:
    python tools/recover_v4_run.py --run-dir results/v4/runs/<run_id>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import common  # noqa: E402
import extra_preprocessing as ep  # noqa: E402
import train_split_sweep as base  # noqa: E402

SPLIT_FILES = {
    "drug_group": ROOT / "data" / "processed" / "folds_drug_group.csv",
    "E": ROOT / "MoA_CV_v1_seed42(1)" / "folds_E.csv",
}


def recover(run_dir: Path) -> dict:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    split = config["split"]
    data = ep.load_extra_data(folds_file=SPLIT_FILES[split])
    y = data["y"]
    folds = data["folds"]
    y_keep = base.dominant_keep_mask(folds, y)
    oof = np.load(run_dir / "oof.npy")
    test_mean = np.load(run_dir / "test_mean.npy")
    fold_df = pd.read_csv(run_dir / "fold_metrics.csv")
    fold_losses = fold_df["val_logloss"].astype(float).tolist()
    histories = {}
    for k in range(5):
        hp = run_dir / f"history_fold_{k}.json"
        if hp.is_file():
            histories[k] = json.loads(hp.read_text(encoding="utf-8"))

    oof206 = float(common.columnwise_logloss(y, oof))
    oof203 = float(common.columnwise_logloss(y[:, y_keep], oof[:, y_keep]))
    pd.DataFrame({"label": data["label_names"], "oof_logloss": base.per_label_logloss(y, oof)}).to_csv(
        run_dir / "label_metrics.csv", index=False
    )
    clip = float(config.get("clip", 0.0))
    clipped = None
    if clip > 0:
        oof_c = np.clip(oof, clip, 1.0 - clip)
        clipped = {
            "clip": clip,
            "oof_logloss_206": float(common.columnwise_logloss(y, oof_c)),
            "oof_logloss_203_excl_dominant": float(common.columnwise_logloss(y[:, y_keep], oof_c[:, y_keep])),
        }
    # Best-effort reconstruction of the fields that do not need the model.
    metrics = {
        "run_id": config.get("run_id") or run_dir.name,
        "model": config["model"],
        "display_name": base.MODEL_DISPLAY.get(config["model"], config["model"]),
        "protocol": "valtest_4train_1val_test",
        "split": split,
        "feature": config["feature"],
        "optimizer": config.get("optimizer", "adamw"),
        "seed": int(config.get("seed", 42)),
        "rounds": config.get("rounds", [0, 1, 2, 3, 4]),
        "smoothing": float(config.get("smoothing", 0.001)),
        "ema_decay": float((config.get("ema") or {}).get("decay", 0.0)),
        "aux": config.get("aux", {"mode": "none", "weight": 0.0}),
        "clip": clip,
        "n_features": None,
        "n_params": int(fold_df["n_params"].iloc[0]) if "n_params" in fold_df.columns else None,
        "oof_logloss_206": oof206,
        "oof_logloss_203_excl_dominant": oof203,
        "clipped": clipped,
        "fold_mean": float(np.mean(fold_losses)),
        "fold_std": float(np.std(fold_losses)),
        "fold_logloss": fold_losses,
        "total_seconds": None,
        "recovered": True,
        "config": config,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[recovered] {run_dir.name}: OOF={oof206:.6f} OOF203={oof203:.6f}")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    recover(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

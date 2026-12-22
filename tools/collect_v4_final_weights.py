#!/usr/bin/env python3
"""Collect v4 final-config seed-42 checkpoints into results/v4/final_weights/.

The canonical 14 v4 results are 3-seed averages (seeds 42/43/44) and live in
results/v4/final/summary_14.csv.  The checkpoints collected here are the seed-42
fold models (5 folds per cell) for inspection/deployment.  Seeds 43/44 can be
regenerated with results/v4/configs/final_*.json + save_checkpoints=true.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "v4" / "runs"
DEST = ROOT / "results" / "v4" / "final_weights"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    entries = []
    for run_dir in sorted(RUNS.iterdir()):
        if not run_dir.is_dir():
            continue
        cfg_path = run_dir / "config.json"
        metrics_path = run_dir / "metrics.json"
        if not (cfg_path.is_file() and metrics_path.is_file()):
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("tag") != "final_w" or int(cfg.get("seed", -1)) != 42:
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        split = str(cfg["split"])
        model = str(cfg["model"])
        out_dir = DEST / split / model
        out_dir.mkdir(parents=True, exist_ok=True)
        files = []
        for k in range(5):
            src = run_dir / f"fold_{k}_best.pt"
            if not src.is_file():
                raise FileNotFoundError(f"missing {src}")
            dst = out_dir / f"fold_{k}_best.pt"
            shutil.copy2(src, dst)
            files.append({
                "fold": k,
                "path": str(dst.relative_to(ROOT)),
                "bytes": dst.stat().st_size,
                "sha256": sha256(dst),
            })
        for name in ["config.json", "metrics.json", "fold_metrics.csv", "label_metrics.csv"]:
            src = run_dir / name
            if src.is_file():
                shutil.copy2(src, out_dir / name)
        entries.append({
            "split": split,
            "model": model,
            "run_id": cfg.get("run_id", run_dir.name),
            "seed": int(cfg.get("seed", 42)),
            "feature": cfg.get("feature"),
            "optimizer": cfg.get("optimizer", "adamw"),
            "n_features": int(metrics.get("n_features", 0)),
            "n_params": int(metrics.get("n_params", 0)),
            "oof_logloss_206": float(metrics.get("oof_logloss_206", float("nan"))),
            "oof_logloss_203_excl_dominant": float(metrics.get("oof_logloss_203_excl_dominant", float("nan"))),
            "config": cfg,
            "weights": files,
        })
    entries.sort(key=lambda e: (e["split"], e["model"]))
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": "v4-final-config-seed42-checkpoints",
        "note": (
            "Seed-42 fold checkpoints for the 14 v4 final configurations. "
            "The canonical 14 results in results/v4/final/summary_14.csv are 3-seed "
            "averages (seeds 42/43/44). Seeds 43/44 weights are not included; "
            "regenerate with results/v4/configs/final_*.json and save_checkpoints=true."
        ),
        "n_cells": len(entries),
        "n_files": sum(len(e["weights"]) for e in entries),
        "cells": entries,
    }
    (DEST / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# v4 final weights (seed 42)\n",
        "This directory contains the **seed-42** 5-fold checkpoints for the 14 v4 final configurations.",
        "The canonical 14 results in `results/v4/final/summary_14.csv` are **3-seed averages** (seeds 42/43/44).",
        "Seeds 43/44 weights are not included; they can be regenerated with `results/v4/configs/final_*.json` + `save_checkpoints=true`.",
        "",
        "## Layout",
        "",
        "```",
        "results/v4/final_weights/",
        "  manifest.json                 # run_id, config, metrics, sha256 of every checkpoint",
        "  <split>/<model>/",
        "    fold_{0..4}_best.pt         # torch checkpoint (state_dict + configs)",
        "    config.json / metrics.json  # seed-42 run metadata",
        "```",
        "",
        "## Loading",
        "",
        "Each `.pt` is a dict with: `model`, `split`, `feature`, `optimizer`, `round`, `seed`,",
        "`state_dict`, `model_config`, `train_config`, `muon`, `smoothing`, `ema_decay`, `aux`, `best_epoch`, `best_kind`.",
        "`state_dict` is the best validation state (raw or EMA); it includes buffers such as `g_order`/`c_order`",
        "(clustered) or `pixel_agg` (deepinsight).",
        "",
        "A ready-to-use loader is `tools/load_v4_model.py`; it rebuilds the model from the checkpoint config,",
        "loads the fold's fit-only feature cache and returns test probabilities (ctl rows zeroed).",
        "",
        "```powershell",
        ".\\venv\\Scripts\\python.exe tools\\load_v4_model.py --split E --model mlp --fold 0 --out preds_E_mlp_fold0.npy",
        "```",
        "",
        "## Mapping to results",
        "",
        "| split | model | OOF206 (3-seed avg) | OOF203 | seed-42 checkpoint OOF206 |",
        "|---|---|---:|---:|---:|",
    ]
    for e in entries:
        lines.append(
            f"| {e['split']} | {e['model']} | {e['oof_logloss_206']:.6f} | "
            f"{e['oof_logloss_203_excl_dominant']:.6f} | {e['oof_logloss_206']:.6f} |"
        )
    lines.append("")
    lines.append("> The last column is the seed-42 run's own OOF, for reference; the canonical result is the 3-seed average.")
    (DEST / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"collected {len(entries)} cells, {manifest['n_files']} checkpoints -> {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

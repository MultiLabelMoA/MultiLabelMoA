#!/usr/bin/env python3
"""Analyze v4 partial (fold-screening) and full runs."""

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
import summarize_v4  # noqa: E402


def _canonical(cfg: dict) -> str:
    cfg = dict(cfg)
    for k in ("seed", "run_id", "tag", "save_checkpoints", "save_test_folds", "clip", "rounds"):
        cfg.pop(k, None)
    return json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str)


def collect_partial(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(runs_dir.glob("*/partial_metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        cfg = m.get("config", {}) or {}
        for fm in m.get("fold_metrics", []):
            rows.append(
                {
                    "split": m.get("split"),
                    "model": m.get("model"),
                    "feature": m.get("feature"),
                    "optimizer": m.get("optimizer"),
                    "seed": m.get("seed"),
                    "round": fm.get("round"),
                    "val_logloss": fm.get("val_logloss"),
                    "best_epoch": fm.get("best_epoch"),
                    "epochs_run": fm.get("epochs_run"),
                    "best_kind": fm.get("best_kind"),
                    "tag": cfg.get("tag", ""),
                    "run_id": m.get("run_id"),
                    "key": _canonical(cfg),
                }
            )
    return pd.DataFrame(rows)


def summarize_partial(runs_dir: Path, split: str | None = None, top: int = 40) -> pd.DataFrame:
    df = collect_partial(runs_dir)
    if not len(df):
        print(f"[partial] no partial runs under {runs_dir}")
        return df
    if split:
        df = df[df["split"] == split]
    agg = (
        df.groupby(["split", "model", "feature", "optimizer", "key"], as_index=False)
        .agg(
            folds=("round", lambda s: ",".join(map(str, sorted(set(s))))),
            n_folds=("round", "nunique"),
            mean_val=("val_logloss", "mean"),
            min_val=("val_logloss", "min"),
            max_val=("val_logloss", "max"),
            best_epochs=("best_epoch", lambda s: ",".join(map(str, s))),
            tag=("tag", "first"),
        )
        .sort_values(["split", "model", "mean_val"])
    )
    for s in agg["split"].unique():
        sub = agg[agg["split"] == s]
        print(f"\n=== partial {s} (top {top}) ===")
        print(
            sub.head(top)[
                ["model", "feature", "optimizer", "n_folds", "folds", "mean_val", "min_val", "max_val", "tag"]
            ].to_string(index=False, float_format=lambda v: f"{v:.6f}")
        )
    return agg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="results/v4/runs")
    parser.add_argument("--split", default=None)
    parser.add_argument("--top", type=int, default=40)
    parser.add_argument("--mode", default="partial", choices=("partial", "full", "seedavg"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_absolute():
        runs_dir = ROOT / runs_dir
    if args.mode == "partial":
        agg = summarize_partial(runs_dir, args.split, args.top)
        if args.out:
            agg.to_csv(args.out, index=False)
    elif args.mode == "full":
        df = summarize_v4.write_summary(runs_dir)
        if args.out:
            df.to_csv(args.out, index=False)
    else:
        df = summarize_v4.aggregate_seeds(runs_dir, Path(args.out) if args.out else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

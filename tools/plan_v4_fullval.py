#!/usr/bin/env python3
"""Select top features from fold-0 screen and build full 5-fold validation configs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import v4_configs as vc  # noqa: E402

FAST = {"lr", "mlp", "res_mlp", "proj_1dcnn"}
SLOW = {"direct_1dcnn", "clustered_branch_1dcnn", "deepinsight_2dcnn"}


def collect_partial(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(runs_dir.glob("*/partial_metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if not m.get("partial"):
            continue
        for fm in m.get("fold_metrics", []):
            rows.append(
                {
                    "split": m["split"],
                    "model": m["model"],
                    "feature": m["feature"],
                    "round": fm["round"],
                    "val": fm["val_logloss"],
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="results/v4/runs")
    parser.add_argument("--out", default="results/v4/configs/fullval_top.json")
    parser.add_argument("--top-fast", type=int, default=5)
    parser.add_argument("--top-slow", type=int, default=4)
    args = parser.parse_args(argv)
    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_absolute():
        runs_dir = ROOT / runs_dir
    df = collect_partial(runs_dir)
    if not len(df):
        raise SystemExit("no partial results")
    # Use fold 0 only for ranking (most screen runs have only fold 0).
    df = df[df["round"] == 0]
    agg = df.groupby(["split", "model", "feature"], as_index=False)["val"].mean()
    configs = []
    summary = []
    for (split, model), sub in agg.groupby(["split", "model"]):
        k = args.top_fast if model in FAST else args.top_slow
        sub = sub.sort_values("val")
        chosen = sub.head(k)
        for _, r in chosen.iterrows():
            configs.append(
                vc.make_config(
                    model,
                    split,
                    r["feature"],
                    seed=42,
                    rounds=[0, 1, 2, 3, 4],
                    tag="fv",
                )
            )
        summary.append(
            {
                "split": split,
                "model": model,
                "chosen": ";".join(f"{r.feature}:{r.val:.6f}" for r in chosen.itertuples()),
            }
        )
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    vc.write_configs(configs, out)
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nwrote {len(configs)} configs -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

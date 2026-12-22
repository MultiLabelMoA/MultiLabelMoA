#!/usr/bin/env python3
"""Promote top fold-0 HPO configs to full 5-fold validation configs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import v4_configs as vc  # noqa: E402


def collect(runs_dir: Path, tag_prefix: str) -> pd.DataFrame:
    rows = []
    for p in sorted(runs_dir.glob("*/partial_metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        cfg = m.get("config", {}) or {}
        tag = str(cfg.get("tag", ""))
        if not tag.startswith(tag_prefix):
            continue
        for fm in m.get("fold_metrics", []):
            rows.append(
                {
                    "split": m["split"],
                    "model": m["model"],
                    "feature": m["feature"],
                    "round": fm["round"],
                    "val": fm["val_logloss"],
                    "tag": tag,
                    "run_dir": str(p.parent),
                    "config": cfg,
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="results/v4/runs")
    parser.add_argument("--tag-prefix", required=True)
    parser.add_argument("--top", type=int, default=6)
    parser.add_argument("--out", required=True)
    parser.add_argument("--new-tag", default="fvc")
    parser.add_argument("--exclude-features", default="")
    args = parser.parse_args(argv)
    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_absolute():
        runs_dir = ROOT / runs_dir
    df = collect(runs_dir, args.tag_prefix)
    if not len(df):
        raise SystemExit(f"no partial runs with tag prefix {args.tag_prefix}")
    df = df[df["round"] == 0]
    exclude = {x.strip() for x in args.exclude_features.split(",") if x.strip()}
    configs = []
    for (split, model), sub in df.groupby(["split", "model"]):
        sub = sub.sort_values("val")
        chosen = []
        seen = set()
        for _, r in sub.iterrows():
            key = (r["feature"], r["val"])
            if r["feature"] in exclude:
                continue
            cfg = dict(r["config"])
            # Deduplicate by the config minus seed/tag/run_id.
            key = json.dumps(
                {k: v for k, v in cfg.items() if k not in ("seed", "tag", "run_id", "rounds")},
                sort_keys=True,
                default=str,
            )
            if key in seen:
                continue
            seen.add(key)
            chosen.append((r, cfg))
            if len(chosen) >= args.top:
                break
        for r, cfg in chosen:
            cfg = dict(cfg)
            cfg["rounds"] = [0, 1, 2, 3, 4]
            cfg["tag"] = args.new_tag
            cfg.pop("run_id", None)
            configs.append(cfg)
        print(f"{split:10s} {model:24s} -> " + "; ".join(f"{r['feature']}:{r['val']:.6f}" for r, _ in chosen))
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    vc.write_configs(configs, out)
    print(f"\nwrote {len(configs)} configs -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

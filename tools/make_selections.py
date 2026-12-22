#!/usr/bin/env python3
"""Turn final per-seed config files into a selections JSON for finalize_v4.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    groups: dict[tuple[str, str], dict] = {}
    for path in args.configs:
        cfgs = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(cfgs, dict):
            cfgs = [cfgs]
        for cfg in cfgs:
            key = (cfg["split"], cfg["model"])
            entry = groups.setdefault(
                key,
                {
                    "model": cfg["model"],
                    "split": cfg["split"],
                    "feature": cfg["feature"],
                    "optimizer": cfg.get("optimizer", "adamw"),
                    "train": cfg.get("train", {}),
                    "arch": cfg.get("arch", {}),
                    "smoothing": cfg.get("smoothing", 0.001),
                    "ema": cfg.get("ema", {"decay": 0.0}),
                    "aux": cfg.get("aux", {"mode": "none", "weight": 0.0}),
                    "clip": cfg.get("clip", 0.0),
                    "seeds": [],
                    "tag": "final",
                },
            )
            seed = int(cfg.get("seed", 42))
            if seed not in entry["seeds"]:
                entry["seeds"].append(seed)
            if cfg.get("optimizer") == "muon":
                entry["muon"] = cfg.get("muon", {})
    selections = list(groups.values())
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.write_text(json.dumps(selections, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(selections)} selections -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Summarize v4 runs and aggregate multi-seed predictions."""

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
import train_split_sweep as base  # noqa: E402

SPLIT_FILES = {
    "drug_group": ROOT / "data" / "processed" / "folds_drug_group.csv",
    "E": ROOT / "MoA_CV_v1_seed42(1)" / "folds_E.csv",
}


def load_metrics(out_root: Path) -> list[dict]:
    rows = []
    for p in sorted(Path(out_root).glob("*/metrics.json")):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        m["_dir"] = str(p.parent)
        rows.append(m)
    return rows


def _row_from_metrics(m: dict) -> dict:
    cfg = m.get("config", {}) or {}
    aux = m.get("aux", {}) or {}
    return {
        "run_id": m.get("run_id"),
        "split": m.get("split"),
        "model": m.get("model"),
        "feature": m.get("feature"),
        "optimizer": m.get("optimizer"),
        "seed": m.get("seed"),
        "n_features": m.get("n_features"),
        "n_params": m.get("n_params"),
        "smoothing": m.get("smoothing"),
        "ema_decay": m.get("ema_decay", 0.0),
        "aux_mode": aux.get("mode", "none"),
        "aux_weight": aux.get("weight", 0.0),
        "pretrain_epochs": aux.get("pretrain_epochs", 0),
        "clip": m.get("clip", 0.0),
        "oof_logloss_206": m.get("oof_logloss_206"),
        "oof_logloss_203_excl_dominant": m.get("oof_logloss_203_excl_dominant"),
        "fold_mean": m.get("fold_mean"),
        "fold_std": m.get("fold_std"),
        "total_seconds": m.get("total_seconds"),
        "best_kinds": ",".join(m.get("best_kinds", [])),
        "dir": m.get("_dir"),
        "config": cfg,
    }


def write_summary(out_root: Path) -> pd.DataFrame:
    out_root = Path(out_root)
    rows = [_row_from_metrics(m) for m in load_metrics(out_root)]
    if not rows:
        print(f"[summary] no runs under {out_root}")
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values(["split", "model", "oof_logloss_206", "run_id"])
    # Keep the nested config as JSON text in the CSV for traceability.
    df_out = df.copy()
    df_out["config"] = df_out["config"].apply(lambda v: json.dumps(v, ensure_ascii=False, sort_keys=True))
    df_out.to_csv(out_root / "summary.csv", index=False)
    print(f"[summary] {len(df)} full runs -> {out_root / 'summary.csv'}")
    for split in df["split"].dropna().unique():
        sub = df[df["split"] == split]
        print(f"\n=== {split} (best per model) ===")
        best = sub.sort_values("oof_logloss_206").groupby("model", as_index=False).first()
        cols = [
            "model", "feature", "optimizer", "seed", "n_features",
            "oof_logloss_206", "oof_logloss_203_excl_dominant",
            "ema_decay", "aux_mode", "aux_weight",
        ]
        print(best[cols].to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    return df


def _canonical_config_key(m: dict) -> str:
    """Group runs that differ only by seed / run_id / output paths."""
    cfg = dict(m.get("config", {}) or {})
    for k in ("seed", "run_id", "tag", "save_checkpoints", "save_test_folds", "clip"):
        cfg.pop(k, None)
    return json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str)


def aggregate_seeds(out_root: Path, out_csv: Path | None = None) -> pd.DataFrame:
    """Average OOF/test predictions over seeds for identical configs.

    Returns a table with per-group mean OOF206/203, individual seed scores, and
    the paths of the averaged ``oof.npy`` / ``test_mean.npy`` arrays written next
    to ``out_root / "seed_avg"``.
    """
    out_root = Path(out_root)
    metrics = load_metrics(out_root)
    groups: dict[str, list[dict]] = {}
    for m in metrics:
        groups.setdefault(_canonical_config_key(m), []).append(m)

    y_cache: dict[str, np.ndarray] = {}
    avg_dir = out_root / "seed_avg"
    avg_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, ms in groups.items():
        ms = sorted(ms, key=lambda m: int(m.get("seed", 42)))
        split = ms[0]["split"]
        if split not in y_cache:
            data = __import__("extra_preprocessing").load_extra_data(folds_file=SPLIT_FILES[split])
            y_cache[split] = data["y"]
        y = y_cache[split]
        folds = pd.read_csv(SPLIT_FILES[split])
        keep = base.dominant_keep_mask(folds, y)
        oofs = []
        tests = []
        seeds = []
        for m in ms:
            d = Path(m["_dir"])
            if not (d / "oof.npy").is_file() or not (d / "test_mean.npy").is_file():
                continue
            oofs.append(np.load(d / "oof.npy"))
            tests.append(np.load(d / "test_mean.npy"))
            seeds.append(int(m.get("seed", 42)))
        if not oofs:
            continue
        oof_avg = np.mean(oofs, axis=0).astype(np.float32)
        test_avg = np.mean(tests, axis=0).astype(np.float32)
        # ctl rows are already zero in each test array
        ll206 = float(common.columnwise_logloss(y, oof_avg))
        ll203 = float(common.columnwise_logloss(y[:, keep], oof_avg[:, keep]))
        cfg = ms[0].get("config", {}) or {}
        gid = f"{split}__{ms[0]['model']}__{ms[0]['feature']}__{ms[0].get('optimizer')}__" + str(
            abs(hash(key)) % 10**8
        )
        gdir = avg_dir / gid
        gdir.mkdir(parents=True, exist_ok=True)
        np.save(gdir / "oof.npy", oof_avg)
        np.save(gdir / "test_mean.npy", test_avg)
        (gdir / "group.json").write_text(
            json.dumps(
                {
                    "group_id": gid,
                    "seeds": seeds,
                    "run_ids": [m.get("run_id") for m in ms],
                    "config": cfg,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        rows.append(
            {
                "group_id": gid,
                "split": split,
                "model": ms[0]["model"],
                "feature": ms[0]["feature"],
                "optimizer": ms[0].get("optimizer"),
                "n_seeds": len(seeds),
                "seeds": ",".join(str(s) for s in seeds),
                "seed_oof206": ",".join(f"{float(m['oof_logloss_206']):.6f}" for m in ms),
                "seed_mean_oof206": float(np.mean([float(m["oof_logloss_206"]) for m in ms])),
                "oof_logloss_206": ll206,
                "oof_logloss_203_excl_dominant": ll203,
                "seed_avg_gain_206": ll206 - float(np.mean([float(m["oof_logloss_206"]) for m in ms])),
                "config": json.dumps(cfg, ensure_ascii=False, sort_keys=True),
                "dir": str(gdir),
            }
        )
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["split", "model", "oof_logloss_206"])
    if out_csv is None:
        out_csv = out_root / "seed_avg_summary.csv"
    df.to_csv(out_csv, index=False)
    print(f"[seed_avg] {len(df)} groups -> {out_csv}")
    if len(df):
        for split in df["split"].unique():
            sub = df[df["split"] == split]
            print(f"\n=== seed-averaged {split} (best per model) ===")
            best = sub.sort_values("oof_logloss_206").groupby("model", as_index=False).first()
            print(
                best[["model", "feature", "optimizer", "n_seeds", "oof_logloss_206", "oof_logloss_203_excl_dominant", "seed_avg_gain_206"]]
                .to_string(index=False, float_format=lambda v: f"{v:.6f}")
            )
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize v4 runs")
    parser.add_argument("--out-dir", default="results/v4/runs")
    parser.add_argument("--seed-avg", action="store_true")
    parser.add_argument("--seed-avg-csv", default=None)
    args = parser.parse_args(argv)
    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    write_summary(out_root)
    if args.seed_avg:
        aggregate_seeds(out_root, Path(args.seed_avg_csv) if args.seed_avg_csv else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

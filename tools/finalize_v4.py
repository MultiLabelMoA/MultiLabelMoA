#!/usr/bin/env python3
"""Aggregate final multi-seed v4 runs into the 14 best results (7 models × 2 splits).

Input: ``--selections`` JSON: a list of selection dicts.  Each dict is a full
``train_v4`` config (model, split, feature, optimizer, train, arch, muon,
smoothing, ema, aux, ...) plus ``seeds`` (list, default [42,43,44]).  The script
looks up the per-seed run directories under ``--runs-dir`` (using the same
``run_id_for`` as ``src/train_v4.py``), averages OOF/test predictions, evaluates
clipping, and writes the final table + submission files.

Outputs under ``--out-dir`` (default results/v4/final):
  summary_14.csv / summary_14.md
  <split>/<model>/oof.npy, test_mean.npy, test_mean_clipped.npy,
                    metrics.json, submission.csv, label_metrics.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import common  # noqa: E402
import extra_preprocessing as ep  # noqa: E402
import train_split_sweep as base  # noqa: E402
from train_v4 import N_SCORED, run_id_for  # noqa: E402

SPLIT_FILES = {
    "drug_group": ROOT / "data" / "processed" / "folds_drug_group.csv",
    "E": ROOT / "MoA_CV_v1_seed42(1)" / "folds_E.csv",
}
CLIP_GRID = [0.0, 1e-5, 3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 7e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2]
BASELINE = {
    # Existing selected handoff baselines (E+4+1) and final_4plus1 selected (drug_group).
    "E": {
        "lr": 0.021496,
        "mlp": 0.017847,
        "res_mlp": 0.017998,
        "proj_1dcnn": 0.017942,
        "direct_1dcnn": 0.019121,
        "clustered_branch_1dcnn": 0.017961,
        "deepinsight_2dcnn": 0.017874,
    },
    "drug_group": {
        "lr": 0.023559,
        "mlp": 0.020506,
        "res_mlp": 0.020097,
        "proj_1dcnn": 0.020391,
        "direct_1dcnn": 0.021367,
        "clustered_branch_1dcnn": 0.020287,
        "deepinsight_2dcnn": 0.020099,
    },
}


def _ll(y: np.ndarray, p: np.ndarray, eps: float = 1e-15) -> float:
    return float(common.columnwise_logloss(y, p, eps=eps))


def _clip_best(y: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    best_clip, best_ll = 0.0, _ll(y, p)
    for c in CLIP_GRID[1:]:
        v = _ll(y, np.clip(p, c, 1.0 - c))
        if v < best_ll:
            best_clip, best_ll = c, v
    return best_clip, best_ll, _ll(y, p)


def _seed_runs(selection: dict, runs_dir: Path) -> list[Path]:
    seeds = selection.get("seeds", [42, 43, 44])
    base_cfg = {k: v for k, v in selection.items() if k != "seeds"}
    dirs = []
    for seed in seeds:
        cfg = dict(base_cfg)
        cfg["seed"] = int(seed)
        cfg.setdefault("rounds", [0, 1, 2, 3, 4])
        cfg.setdefault("tag", "final")
        rid = run_id_for(cfg)
        d = runs_dir / rid
        if not (d / "metrics.json").is_file():
            raise FileNotFoundError(f"missing final run {d} (seed={seed})")
        dirs.append(d)
    return dirs


def finalize(selections: list[dict], runs_dir: Path, out_dir: Path) -> pd.DataFrame:
    data_cache: dict[str, dict] = {}
    rows = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for sel in selections:
        split = sel["split"]
        model = sel["model"]
        if split not in data_cache:
            data_cache[split] = ep.load_extra_data(folds_file=SPLIT_FILES[split])
        data = data_cache[split]
        y = data["y"]
        folds = data["folds"]
        y_keep = base.dominant_keep_mask(folds, y)
        run_dirs = _seed_runs(sel, runs_dir)
        oofs = [np.load(d / "oof.npy") for d in run_dirs]
        tests = [np.load(d / "test_mean.npy") for d in run_dirs]
        seeds = [int(json.loads((d / "config.json").read_text(encoding="utf-8"))["seed"]) for d in run_dirs]
        metrics0 = json.loads((run_dirs[0] / "metrics.json").read_text(encoding="utf-8"))

        # probability average and logit average
        oof_prob = np.mean(oofs, axis=0).astype(np.float32)
        test_prob = np.mean(tests, axis=0).astype(np.float32)
        eps = 1e-7
        oof_logit = expit(np.mean([logit(np.clip(p, eps, 1 - eps)) for p in oofs], axis=0)).astype(np.float32)
        test_logit = expit(np.mean([logit(np.clip(p, eps, 1 - eps)) for p in tests], axis=0)).astype(np.float32)

        ll_prob = _ll(y, oof_prob)
        ll_logit = _ll(y, oof_logit)
        if ll_logit < ll_prob:
            avg_kind, oof_avg, test_avg = "logit", oof_logit, test_logit
        else:
            avg_kind, oof_avg, test_avg = "prob", oof_prob, test_prob

        clip, ll_clipped, ll_raw = _clip_best(y, oof_avg)
        oof_clipped = np.clip(oof_avg, clip, 1.0 - clip) if clip > 0 else oof_avg
        test_clipped = np.clip(test_avg, clip, 1.0 - clip) if clip > 0 else test_avg
        # ctl rows are zero in each test array; clipping would make them > 0, so re-zero.
        test_clipped[~data["test_is_trt"]] = 0.0
        test_avg_out = test_avg.copy()
        test_avg_out[~data["test_is_trt"]] = 0.0

        ll203 = _ll(y[:, y_keep], oof_clipped[:, y_keep])
        fold_losses = []
        for k in range(5):
            m = folds["outer_fold"].to_numpy() == k
            fold_losses.append(_ll(y[m], oof_clipped[m]))
        out = out_dir / split / model
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "oof.npy", oof_avg)
        np.save(out / "oof_clipped.npy", oof_clipped)
        np.save(out / "test_mean.npy", test_avg_out)
        np.save(out / "test_mean_clipped.npy", test_clipped)
        np.save(out / "oof_sig_id.npy", np.asarray(data["train_sig_id"], dtype=str))
        np.save(out / "test_sig_id.npy", np.asarray(data["test_sig_id"], dtype=str))
        np.save(out / "test_is_trt.npy", data["test_is_trt"])
        pd.DataFrame({"label": data["label_names"], "oof_logloss": base.per_label_logloss(y, oof_clipped)}).to_csv(
            out / "label_metrics.csv", index=False
        )
        # submission: sample_submission column order
        sub = pd.DataFrame(test_clipped, columns=data["label_names"])
        sub.insert(0, "sig_id", data["test_sig_id"])
        sub.to_csv(out / "submission.csv", index=False)

        base_val = BASELINE.get(split, {}).get(model)
        row = {
            "split": split,
            "model": model,
            "display_name": base.MODEL_DISPLAY.get(model, model),
            "feature": sel["feature"],
            "optimizer": sel.get("optimizer", "adamw"),
            "n_features": metrics0.get("n_features"),
            "n_params": metrics0.get("n_params"),
            "seeds": ",".join(map(str, seeds)),
            "avg_kind": avg_kind,
            "clip": clip,
            "oof_logloss_206": ll_clipped,
            "oof_logloss_206_raw": ll_raw,
            "oof_logloss_203_excl_dominant": ll203,
            "fold_mean": float(np.mean(fold_losses)),
            "fold_std": float(np.std(fold_losses)),
            "baseline_206": base_val,
            "delta_vs_baseline": (ll_clipped - base_val) if base_val is not None else None,
            "ema_decay": float((sel.get("ema") or {}).get("decay", 0.0)),
            "aux_mode": (sel.get("aux") or {}).get("mode", "none"),
            "aux_weight": (sel.get("aux") or {}).get("weight", 0.0),
            "pretrain_epochs": (sel.get("aux") or {}).get("pretrain_epochs", 0),
            "smoothing": sel.get("smoothing", 0.001),
            "seed_oof206": ",".join(f"{float(json.loads((d/'metrics.json').read_text(encoding='utf-8'))['oof_logloss_206']):.6f}" for d in run_dirs),
            "dir": str(out),
            "selection": json.dumps({k: v for k, v in sel.items() if k not in ("seeds", "tag")}, ensure_ascii=False, sort_keys=True),
        }
        rows.append(row)
        (out / "metrics.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[final] {split:10s} {model:24s} feature={sel['feature']:24s} seeds={seeds} "
            f"OOF={ll_clipped:.6f} (raw {ll_raw:.6f}, clip {clip:g}, {avg_kind}-avg) "
            f"delta={row['delta_vs_baseline']:+.6f}"
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(["split", "oof_logloss_206"]).reset_index(drop=True)
    df.to_csv(out_dir / "summary_14.csv", index=False)
    # markdown
    lines = ["# v4 final: 7 models × 2 splits (4+1)", "", "| split | model | feature | opt | seeds | OOF206 | OOF203 | clip | baseline | Δ |", "|---|---|---|---|---|---:|---:|---:|---:|---:|"]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['split']} | {r['model']} | {r['feature']} | {r['optimizer']} | {r['seeds']} | "
            f"{r['oof_logloss_206']:.6f} | {r['oof_logloss_203_excl_dominant']:.6f} | {r['clip']:g} | "
            f"{r['baseline_206']:.6f} | {r['delta_vs_baseline']:+.6f} |"
        )
    (out_dir / "summary_14.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[saved] {out_dir / 'summary_14.csv'} ({len(df)} rows)")
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selections", required=True)
    parser.add_argument("--runs-dir", default="results/v4/runs")
    parser.add_argument("--out-dir", default="results/v4/final")
    args = parser.parse_args(argv)
    selections = json.loads(Path(args.selections).read_text(encoding="utf-8"))
    if isinstance(selections, dict):
        selections = [selections]
    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_absolute():
        runs_dir = ROOT / runs_dir
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    finalize(selections, runs_dir, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

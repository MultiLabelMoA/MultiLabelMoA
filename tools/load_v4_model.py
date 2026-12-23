#!/usr/bin/env python3
"""Load a v4 fold checkpoint (default on this branch: E split, seed 43) and optionally predict test probabilities.

Examples:
  python tools/load_v4_model.py --split E --model mlp --fold 0 --out preds_E_mlp_fold0.npy
  python tools/load_v4_model.py --split E --model mlp --fold 0 --check
  python tools/load_v4_model.py --split E --model mlp --fold 0 --weights-root results/v4/final_weights --check

On this branch the default weights root is results/v4/final_weights_E_seed43/ (E split, seed 43); seed 42 lives in results/v4/final_weights/.
The checkpoint is <weights-root>/<split>/<model>/fold_<k>_best.pt.
It rebuilds the model from the checkpoint config, loads the fold's fit-only
feature cache, and verifies the fold validation loss against fold_metrics.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import common  # noqa: E402
import train_v4  # noqa: E402
from train_v4 import (  # noqa: E402
    build_arch,
    build_cfg,
    build_model,
    get_split_data,
    load_feature_round,
)


def load_checkpoint(
    split: str,
    model: str,
    fold: int,
    weights_root: Path | None = None,
    features_root: Path | None = None,
    mapping_root: Path | None = None,
):
    weights_root = weights_root or (ROOT / "results" / "v4" / "final_weights_E_seed43")
    features_root = features_root or (ROOT / "results" / "v4")
    mapping_root = mapping_root or (ROOT / "results" / "v4" / "mappings")
    ckpt_path = weights_root / split / model / f"fold_{fold}_best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    config = {
        "model": model,
        "split": split,
        "feature": ckpt["feature"],
        "optimizer": ckpt["optimizer"],
        "seed": int(ckpt["seed"]),
        "rounds": [fold],
        "train": ckpt["train_config"],
        "arch": {},
        "muon": ckpt.get("muon") or {},
        "aux": ckpt.get("aux") or {},
        "smoothing": ckpt.get("smoothing", 0.001),
        "ema": {"decay": ckpt.get("ema_decay", 0.0)},
    }
    mc = ckpt["model_config"]
    if mc.get("architecture") in {"clustered_branch_1dcnn", "deepinsight_2dcnn"}:
        skip = {"architecture", "n_features", "n_g", "n_c", "n_cond", "feature", "mapping_rep"}
        config["arch"] = {k: v for k, v in mc.items() if k not in skip}
    cfg = build_cfg(model, config)
    arch = build_arch(model, config)

    data = get_split_data(split)
    fit_mask = data["folds"]["outer_fold"].to_numpy() != fold
    comps = load_feature_round(features_root, split, ckpt["feature"], fold)
    X = np.asarray(comps["X"], dtype=np.float32)
    X_test = np.asarray(comps["X_test"], dtype=np.float32)
    net, model_config = build_model(
        model, X, cfg, arch, common.N_SCORED, fit_mask, int(ckpt["seed"]),
        split, fold, mapping_root, ckpt["feature"],
    )
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, ckpt, data, X, X_test


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["E", "drug_group"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fold", type=int, choices=[0, 1, 2, 3, 4], default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--weights-root", default=str(ROOT / "results" / "v4" / "final_weights_E_seed43"),
                    help="directory with <split>/<model>/fold_<k>_best.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    weights_root = Path(args.weights_root)
    if not weights_root.is_absolute():
        weights_root = ROOT / weights_root
    net, ckpt, data, X, X_test = load_checkpoint(args.split, args.model, args.fold, weights_root=weights_root)
    device = torch.device(args.device)
    net.to(device)
    print(f"loaded {args.split}/{args.model} fold {args.fold}: "
          f"feature={ckpt['feature']} best_epoch={ckpt['best_epoch']} kind={ckpt['best_kind']}")

    if args.check:
        val_mask = data["folds"]["outer_fold"].to_numpy() == args.fold
        with torch.no_grad():
            logits = common.predict_logits(net, common._as_tensor(X[val_mask], device))
        y_val = torch.as_tensor(np.ascontiguousarray(data["y"][val_mask], dtype=np.float32), device=device)
        loss = common.logloss_from_logits(logits, y_val, common.N_SCORED)
        fm = pd.read_csv(weights_root / args.split / args.model / "fold_metrics.csv")
        row = fm[fm["round"] == args.fold]
        ref = float(row["val_logloss"].iloc[0]) if len(row) else float("nan")
        print(f"fold val loss (recomputed) = {float(loss):.8f}  fold_metrics val_logloss = {ref:.8f}")

    if args.out:
        with torch.no_grad():
            logits = common.predict_logits(net, common._as_tensor(X_test, device))
        logits_np = logits.detach().cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-logits_np.astype(np.float64)))
        probs[~data["test_is_trt"]] = 0.0
        out = Path(args.out)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, probs.astype(np.float32))
        print(f"wrote test probabilities {probs.shape} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

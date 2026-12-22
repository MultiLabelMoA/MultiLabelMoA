#!/usr/bin/env python3
"""Reproduce the final handoff test predictions from the saved weights.

Prerequisites:
  * repo checkout with ``src/`` (models, extra_models, common, train_final_handoff);
  * ``results/features/round_{k}_test.npz`` built by ``python src/build_features.py``
    (the cached fit-only 953-dim feature components for each round);
  * raw data under ``lish-moa/`` (only needed if you rebuild features).

Usage (from repo root):
    python handoff/base_models/inference.py
    python handoff/base_models/inference.py --submission handoff/base_models/predictions/submission_res_mlp.csv

Outputs:
  handoff/base_models/predictions/test_<model>.npy     (5-fold mean, ctl rows zeroed)
  handoff/base_models/predictions/test_stack.npy       (7, 3982, 206)
  handoff/base_models/predictions/verification.json    (max abs diff vs handoff test_*.npy)
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

import common  # noqa: E402
import models  # noqa: E402
import train_split_sweep as base  # noqa: E402
from extra_models import ClusteredBranch1DCNN, DeepInsight2DCNN  # noqa: E402
from train_final_handoff import load_components  # noqa: E402

N_SCORED = common.N_SCORED
MODELS = ["lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn",
          "clustered_branch_1dcnn", "deepinsight_2dcnn"]
EXISTING_MODELS = {"lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn"}


def build_features(comps: dict, model: str, feature_config: str) -> np.ndarray:
    """Reproduce the feature order used by the selected candidate."""
    if model in EXISTING_MODELS:
        return common.assemble(comps, feature_config)
    if feature_config == "base":
        return np.concatenate([comps["g"], comps["c"], comps["cond"]], axis=1).astype(np.float32)
    if feature_config == "base_pca_stats":
        return np.concatenate(
            [comps["g"], comps["c"], comps["pca_g"], comps["pca_c"], comps["stats"], comps["cond"]],
            axis=1,
        ).astype(np.float32)
    raise ValueError(f"unsupported feature_config for {model}: {feature_config}")


def _ctor_kwargs(cls, mc: dict) -> dict:
    params = set(inspect.signature(cls.__init__).parameters) - {"self"}
    return {k: v for k, v in mc.items() if k in params}


def build_model_from_checkpoint(ck: dict):
    name = ck["model"]
    if name == "clustered_branch_1dcnn":
        return ClusteredBranch1DCNN(**_ctor_kwargs(ClusteredBranch1DCNN, ck["model_config"]))
    if name == "deepinsight_2dcnn":
        return DeepInsight2DCNN(**_ctor_kwargs(DeepInsight2DCNN, ck["model_config"]))
    fields = set(common.TrainConfig.__dataclass_fields__)
    tc = {k: v for k, v in ck["train_config"].items() if k in fields}
    n_features = int(ck.get("n_features") or ck.get("model_config", {}).get("n_features", 953))
    return models.build_model(name, n_features, N_SCORED, common.TrainConfig(**tc))


def checkpoint_feature_config(ck: dict) -> str:
    """Infer feature config for checkpoints written before the 4+1 package."""
    fc = ck.get("feature_config")
    if fc:
        return str(fc)
    n_features = ck.get("n_features") or ck.get("model_config", {}).get("n_features")
    n_cond = ck.get("model_config", {}).get("n_cond")
    if n_features == 953 or n_cond == 81:
        return "base_pca_stats"
    return "base"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce final handoff test predictions")
    parser.add_argument("--models", default="all")
    parser.add_argument("--device", default=None)
    parser.add_argument("--submission", default=None, help="Optional: write submission CSV")
    parser.add_argument("--submission-model", default="res_mlp", help="Model used for --submission")
    args = parser.parse_args(argv)
    model_names = MODELS if args.models == "all" else [x.strip() for x in args.models.split(",") if x.strip()]
    device = torch.device(args.device) if args.device else base.get_device()

    out_dir = HERE / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    features_dir = ROOT / manifest.get("features_dir", "results/features")
    test_is_trt = np.load(HERE / "test_is_trt.npy").astype(bool)
    test_sig_id = np.load(HERE / "test_sig_id.npy").astype(str)
    verification: dict = {"models": {}, "device": str(device), "features_dir": str(features_dir.relative_to(ROOT))}

    preds: dict[str, np.ndarray] = {}
    for m in model_names:
        fold_preds = []
        for k in range(5):
            ck_path = HERE / "weights" / m / f"fold_{k}_best.pt"
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            model = build_model_from_checkpoint(ck)
            model.load_state_dict(ck["state_dict"])
            model = model.to(device).eval()
            te = load_components(features_dir, k, "test")
            X = build_features(te, m, checkpoint_feature_config(ck))
            with torch.no_grad():
                logits = common.predict_logits(model, torch.as_tensor(X, device=device))
            prob = torch.sigmoid(logits[:, :N_SCORED]).cpu().numpy().astype(np.float32)
            prob[~test_is_trt] = 0.0
            fold_preds.append(prob)
        mean_pred = np.mean(fold_preds, axis=0).astype(np.float32)
        mean_pred[~test_is_trt] = 0.0
        preds[m] = mean_pred
        np.save(out_dir / f"test_{m}.npy", mean_pred)
        ref = np.load(HERE / f"test_{m}.npy")
        max_diff = float(np.max(np.abs(mean_pred - ref)))
        verification["models"][m] = {"max_abs_diff_vs_handoff": max_diff}
        print(f"[ok] {m}: shape={mean_pred.shape} max_abs_diff_vs_handoff={max_diff:.3e}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    np.save(out_dir / "test_stack.npy", np.stack([preds[m] for m in model_names], axis=0).astype(np.float32))
    (out_dir / "verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[saved] {out_dir / 'test_stack.npy'}")

    if args.submission:
        m = args.submission_model if args.submission_model in preds else model_names[0]
        sub = pd.DataFrame(preds[m], columns=pd.read_csv(ROOT / "lish-moa" / "sample_submission.csv").columns[1:])
        sub.insert(0, "sig_id", test_sig_id)
        out_path = Path(args.submission)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sub.to_csv(out_path, index=False)
        print(f"[saved] submission for {m}: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

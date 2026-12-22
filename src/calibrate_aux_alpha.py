"""Calibrate MoA probability fusion on each checkpoint's internal validation set."""

import argparse

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar

from aux_fusion import N_AUX, N_SCORED, attach_fusion_head
from common import TrainConfig, columnwise_logloss, predict_logits
from extra_preprocessing import load_extra_data, standardize_fold
from models import build_model
from train_aux_sweep import ROOT, SPLIT_FILES
from train_split_sweep import get_device


def blend(branches, alpha):
    direct, indirect = branches
    return alpha * direct + (1 - alpha) * indirect


def calibrate_split(split, source, destination, device):
    data = load_extra_data(SPLIT_FILES[split])
    y = data["y"]
    original_oof = np.load(source / "oof.npy")
    original_ids = np.load(source / "oof_sig_id.npy")
    if not np.array_equal(original_ids, data["train_sig_id"]):
        raise ValueError(f"{split}: checkpoint run and labels have different row orders")
    oof = np.full_like(y, np.nan)
    coverage = np.zeros(len(y), dtype=int)
    test_folds = []
    rows = []
    for fold in range(5):
        checkpoint = torch.load(source / f"fold_{fold}_best.pt", map_location="cpu")
        config = checkpoint["model_config"]
        original_alpha = config["fusion_alpha"]
        if checkpoint["model"] != "mlp" or checkpoint["split"] != split or checkpoint["round"] != fold:
            raise ValueError(f"Unexpected checkpoint for {split} fold {fold}")
        model = build_model("mlp", config["n_features"], N_SCORED + N_AUX, TrainConfig(**checkpoint["train_config"]))
        attach_fusion_head(model, original_alpha)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)

        role = data["folds"][f"round_{fold}"].to_numpy()
        inner = role == "internal_val"
        outer = role == "outer_val"
        g, c, g_test, c_test = standardize_fold(
            data["g_train"], data["c_train"], data["g_test"], data["c_test"], role == "fit",
        )
        x = np.column_stack((g, c, data["cond_train"]))
        x_test = np.column_stack((g_test, c_test, data["cond_test"]))

        def branches(features):
            logits = predict_logits(model, torch.as_tensor(features, device=device))
            scores = logits[:, N_SCORED : 3 * N_SCORED].sigmoid().cpu().numpy()
            return np.split(scores, 2, axis=1)

        # Minimizing the Bernoulli loss over this convex probability mixture is one-dimensional.
        inner_branches = branches(x[inner])
        y_inner = y[inner]

        def inner_loss(alpha):
            return columnwise_logloss(y_inner, blend(inner_branches, alpha))

        optimal = minimize_scalar(inner_loss, bounds=(0, 1), method="bounded", options={"xatol": 0.0001})
        if not optimal.success:
            raise RuntimeError(optimal.message)
        alpha = float(min((0.0, 1.0, original_alpha, optimal.x), key=inner_loss))

        outer_branches = branches(x[outer])
        np.testing.assert_allclose(blend(outer_branches, original_alpha), original_oof[outer], atol=2e-6)
        oof[outer] = blend(outer_branches, alpha)
        coverage[outer] += 1
        test_folds.append(blend(branches(x_test), alpha))
        rows.append({
            "fold": fold,
            "original_alpha": original_alpha,
            "calibrated_alpha": alpha,
            "internal_original_logloss": inner_loss(original_alpha),
            "internal_calibrated_logloss": inner_loss(alpha),
            "outer_original_logloss": columnwise_logloss(y[outer], original_oof[outer]),
            "outer_calibrated_logloss": columnwise_logloss(y[outer], oof[outer]),
        })
        print(f"{split} fold {fold}: alpha={alpha:.4f}, outer={rows[-1]['outer_calibrated_logloss']:.6f}", flush=True)

    if not np.all(coverage == 1) or not np.isfinite(oof).all():
        raise ValueError(f"{split}: invalid OOF coverage or values")
    test_mean = np.mean(test_folds, axis=0)
    test_mean[~data["test_is_trt"]] = 0
    if not np.isfinite(test_mean).all():
        raise ValueError(f"{split}: invalid test probabilities")
    submission = pd.DataFrame(test_mean, columns=data["label_names"])
    submission.insert(0, "sig_id", data["test_sig_id"])

    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(destination / "fold_metrics.csv", index=False)
    np.save(destination / "oof.npy", oof)
    np.save(destination / "oof_sig_id.npy", original_ids)
    submission.to_csv(destination / "submission.csv", index=False)
    previous = columnwise_logloss(y, original_oof)
    calibrated = columnwise_logloss(y, oof)
    return {
        "split": split,
        "mean_alpha": np.mean([row["calibrated_alpha"] for row in rows]),
        "original_oof_logloss": previous,
        "calibrated_oof_logloss": calibrated,
        "delta": calibrated - previous,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source = ROOT / "results" / "aux_fusion" / f"seed{args.seed}"
    destination = source / "alpha_calibration"
    device = get_device()
    rows = [
        calibrate_split(split, source / split / "mlp", destination / split, device)
        for split in SPLIT_FILES
    ]
    summary = pd.DataFrame(rows)
    summary.to_csv(destination / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

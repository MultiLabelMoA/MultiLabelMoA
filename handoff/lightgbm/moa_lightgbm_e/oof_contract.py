"""E-V2.3 折外预测的来源、分折和行列校验。"""

import numpy as np
import pandas as pd

from .common import digest, read_frozen, read_json, write_json

PROTOCOL = "E-V2.3/mixed-drug/five-round/206-scored"
OOF = "predictions/v23_oof.parquet"
ROLES = [f"round_{round_number}" for round_number in range(5)]


def publish_oof_contract(run_dir):
    frozen = read_frozen(run_dir)
    write_json(run_dir / "oof_contract.json", {
        "protocol": PROTOCOL,
        "seed": frozen["Seed"],
        "fold_sha256": frozen["Fold_SHA256"],
        "prediction_sha256": digest(run_dir / OOF),
    })


def evaluate_standalone(run_dir, scored, reference_folds):
    """返回独立的 E 指标。reference_folds 仅用于核对对照实验分折。"""
    contract = read_json(run_dir / "oof_contract.json")
    frozen = read_frozen(run_dir)
    fold_path = run_dir / "folds_E.csv"
    prediction_path = run_dir / OOF
    if (contract["protocol"] != PROTOCOL or frozen["Version"] != "E-V2.3"
            or contract["seed"] != frozen["Seed"] or frozen["Seed"] not in (42, 43)
            or digest(fold_path) != frozen["Fold_SHA256"]
            or contract["fold_sha256"] != frozen["Fold_SHA256"]
            or digest(prediction_path) != contract["prediction_sha256"]):
        raise ValueError("LightGBM E 的实验协议、分折或 OOF 文件摘要不符")

    folds = pd.read_csv(fold_path, dtype={"sig_id": str}).set_index("sig_id", verify_integrity=True)
    prediction = pd.read_parquet(prediction_path).set_index("sig_id", verify_integrity=True)
    target = scored.set_index("sig_id", verify_integrity=True)
    reference = reference_folds.set_index("sig_id", verify_integrity=True)
    if (not prediction.index.equals(folds.index) or folds.index.hasnans
            or len(folds) != len(target) or not folds.index.difference(target.index).empty
            or not reference.index.equals(target.index)
            or list(prediction) != frozen["Labels"] or list(target) != frozen["Labels"]):
        raise ValueError("LightGBM E 的 sig_id 或评分标签顺序不符")
    roles = folds[ROLES]
    outer = roles.eq("outer_val")
    if (not roles.isin(("fit", "internal_val", "outer_val")).all().all()
            or not outer.sum(axis=1).eq(1).all() or not outer.any().all()
            or not np.array_equal(outer.to_numpy().argmax(axis=1), folds["outer_fold"].to_numpy())):
        raise ValueError("LightGBM E 的五轮角色或外验覆盖不符")
    p = prediction.to_numpy(dtype=np.float64)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("LightGBM E 的 OOF 概率无效")
    y = target.loc[prediction.index].to_numpy()
    p = np.clip(p, 1e-15, 1 - 1e-15)
    same_folds = roles.loc[reference.index].equals(reference[ROLES])
    return {
        **contract,
        "rows": len(p),
        "labels": p.shape[1],
        "log_loss": float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()),
        "same_fold_roles_as_strict_drug_group": same_folds,
        "same_row_order_as_strict_drug_group": folds.index.equals(reference.index),
        "strict_drug_group_blend": "excluded_protocol_mismatch",
    }

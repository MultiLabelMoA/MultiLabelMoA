#!/usr/bin/env python3
"""导出主实验五个模型的五折权重到 ``results/models/``。

背景
----
``src/train_main.py`` 训练时只保存了 OOF / 测试预测 / 训练曲线, 没有把
PyTorch 权重落盘。本脚本按 ``results/tables/main_models_comparison.csv`` 中
锁定的最优超参与与主实验**完全相同**的训练流程重新训练每个模型 × 每折,
保存最佳权重, 并逐元素核对重建的 OOF / 测试预测与已发布预测一致。

产物
----
    results/models/{model}_fold{k}.pt      每折最佳权重 + 元数据 (state_dict)
    results/models/manifest.json           全部权重的清单 (路径 / 大小 / sha256 / 配置 / 指标)

用法
----
    python src/export_weights.py                  # 导出全部 5 个模型 × 5 折
    python src/export_weights.py --models mlp     # 只导出指定模型
    python src/export_weights.py --force          # 已存在也重新训练
    python src/export_weights.py --verify-only    # 只加载已有权重核对预测

加载示例
--------
    import sys; sys.path.insert(0, "src")
    import common, torch
    ckpt = torch.load("results/models/mlp_fold0.pt", map_location="cpu", weights_only=True)
    cfg = common.TrainConfig(**ckpt["config"])
    model = common.make_model(ckpt["model_name"], ckpt["n_features"], cfg, n_out=ckpt["n_out"])
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    # 输入 = common.assemble(common.load_round_components(0, "trt"), ckpt["feature_config"])
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common
from common import N_SCORED, PATHS, SEED, TrainConfig, log

# 与 src/train_main.py 保持一致的训练预算 (锁定配置见 main_models_comparison.csv)
FIXED = {"epochs": 80, "batch_size": 512, "weight_decay": 1e-4, "patience": 10, "scheduler": "plateau"}
MODEL_BUDGET: dict[str, tuple[int, int]] = {"lr": (150, 25)}
FEATURE_CONFIG = "base"
MODELS = ("lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_cfg(overrides: dict, epochs: int, patience: int) -> TrainConfig:
    params = dict(FIXED)
    params.update(overrides)
    params["epochs"] = epochs
    params["patience"] = patience
    return TrainConfig(**params)


def locked_configs() -> dict[str, tuple[dict, TrainConfig]]:
    """从主结果表读取每个模型锁定的最优超参, 组装成 TrainConfig。"""
    table = pd.read_csv(PATHS.tables / "main_models_comparison.csv")
    out: dict[str, tuple[dict, TrainConfig]] = {}
    for name in MODELS:
        row = table[table["model"] == name]
        if not len(row):
            raise KeyError(f"main_models_comparison.csv 中没有模型 {name}")
        best_params = json.loads(row.iloc[0]["best_params"])
        epochs, patience = MODEL_BUDGET.get(name, (FIXED["epochs"], FIXED["patience"]))
        out[name] = (best_params, make_cfg(best_params, epochs, patience))
    return out


@torch.no_grad()
def predict_probs(model: torch.nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    logits = common.predict_logits(model, common._as_tensor(X, device))
    return torch.sigmoid(logits)[:, :N_SCORED].cpu().numpy().astype(np.float32)


def verify_against_saved(
    model: torch.nn.Module,
    model_name: str,
    fold: int,
    device: torch.device,
    saved_oof: np.ndarray,
    saved_test_fold: np.ndarray | None,
) -> dict[str, float]:
    """用给定权重重建该折 outer_val / 测试集预测, 与已发布预测逐元素比对。"""
    folds = common.load_folds("drug_group")
    role = folds[f"round_{fold}"].to_numpy()
    out_mask = role == "outer_val"
    comps = common.load_round_components(fold, "trt")
    X = common.assemble(comps, FEATURE_CONFIG)
    oof_rows = predict_probs(model, X[out_mask], device)
    oof_diff = float(np.abs(oof_rows - saved_oof[out_mask]).max())
    result = {"oof_max_abs_diff": oof_diff}
    if saved_test_fold is not None:
        test_comps = common.load_round_components(fold, "test")
        X_test = common.assemble(test_comps, FEATURE_CONFIG)
        test_prob = predict_probs(model, X_test, device)
        is_trt = test_comps["is_trt"].astype(bool)
        test_prob[~is_trt] = 0.0
        result["test_fold_max_abs_diff"] = float(np.abs(test_prob - saved_test_fold).max())
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导出主实验模型权重")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--force", action="store_true", help="即使权重已存在也重新训练")
    parser.add_argument("--verify-only", action="store_true", help="不训练, 只加载已有权重核对预测")
    args = parser.parse_args(argv)

    common.configure(args.results_dir)
    common.banner("导出模型权重 (export_weights.py)")

    device = common.get_device()
    models_dir = PATHS.root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    folds = common.load_folds("drug_group")
    y_scored, _, _ = common.load_targets()
    configs = locked_configs()
    requested = [m.strip() for m in args.models.split(",") if m.strip()]

    saved_oof = {
        m: np.load(PATHS.preds / f"{m}_oof.npy") for m in MODELS if (PATHS.preds / f"{m}_oof.npy").is_file()
    }
    saved_test_folds = {}
    for m in MODELS:
        for k in common.ROUNDS:
            p = PATHS.preds / f"{m}_test_fold{k}.npy"
            if p.is_file():
                saved_test_folds[(m, k)] = np.load(p)

    manifest: list[dict] = []
    t_start = time.time()
    for model_name in requested:
        if model_name not in configs:
            log(f"[skip] 未知模型 {model_name}, 可选: {MODELS}")
            continue
        best_params, cfg = configs[model_name]
        for k in common.ROUNDS:
            ckpt_path = models_dir / f"{model_name}_fold{k}.pt"
            role = folds[f"round_{k}"].to_numpy()
            fit_mask, int_mask, out_mask = role == "fit", role == "internal_val", role == "outer_val"
            comps = common.load_round_components(k, "trt")
            X = common.assemble(comps, FEATURE_CONFIG)
            y = y_scored

            if ckpt_path.is_file() and not args.force:
                log(f"[load] {ckpt_path.name} 已存在, 加载并核对")
                payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                model = common.make_model(model_name, payload["n_features"], TrainConfig(**payload["config"]), n_out=payload["n_out"])
                model.load_state_dict(payload["state_dict"])
                model.eval()
                verify = verify_against_saved(
                    model, model_name, k, device, saved_oof.get(model_name), saved_test_folds.get((model_name, k))
                )
                entry = {
                    "model": model_name,
                    "fold": k,
                    "path": f"models/{ckpt_path.name}",
                    "size_bytes": ckpt_path.stat().st_size,
                    "sha256": sha256_of(ckpt_path),
                    "n_params": int(payload["n_params"]),
                    "n_features": int(payload["n_features"]),
                    "n_out": int(payload["n_out"]),
                    "feature_config": payload["feature_config"],
                    "config": payload["config"],
                    "best_params": payload["best_params"],
                    "epochs_run": int(payload["epochs_run"]),
                    "internal_logloss": float(payload["internal_logloss"]),
                    "outer_logloss": float(payload["outer_logloss"]),
                    "verification": verify,
                }
                manifest.append(entry)
                log(f"  {model_name} fold{k}: OOF 最大差 {verify['oof_max_abs_diff']:.2e}"
                    + (f", test 最大差 {verify.get('test_fold_max_abs_diff', float('nan')):.2e}" if "test_fold_max_abs_diff" in verify else ""))
                continue

            if args.verify_only:
                log(f"[warn] {ckpt_path.name} 不存在, 跳过 (--verify-only)")
                continue

            t0 = time.time()
            common.set_seed(SEED)
            model = common.make_model(model_name, X.shape[1], cfg, n_out=y.shape[1])
            n_params = int(sum(p.numel() for p in model.parameters()))
            model, history, best_int, n_ep = common.train_model(
                model,
                X[fit_mask],
                y[fit_mask],
                X[int_mask],
                y[int_mask],
                cfg,
                device,
                n_eval_cols=N_SCORED,
                seed=SEED,
            )
            out_logits = common.predict_logits(model, common._as_tensor(X[out_mask], device))
            outer_ll = common.logloss_from_logits(out_logits, common._as_tensor(y[out_mask], device), N_SCORED)
            model.eval()

            payload = {
                "model_name": model_name,
                "fold": k,
                "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                "n_features": int(X.shape[1]),
                "n_out": int(y.shape[1]),
                "feature_config": FEATURE_CONFIG,
                "config": asdict(cfg),
                "best_params": best_params,
                "seed": SEED,
                "epochs_run": int(n_ep),
                "internal_logloss": float(best_int),
                "outer_logloss": float(outer_ll),
                "n_params": n_params,
                "torch_version": str(torch.__version__),
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "architecture": str(model),
            }
            torch.save(payload, ckpt_path)

            verify = verify_against_saved(
                model, model_name, k, device, saved_oof.get(model_name), saved_test_folds.get((model_name, k))
            )
            entry = {
                "model": model_name,
                "fold": k,
                "path": f"models/{ckpt_path.name}",
                "size_bytes": ckpt_path.stat().st_size,
                "sha256": sha256_of(ckpt_path),
                "n_params": n_params,
                "n_features": int(X.shape[1]),
                "n_out": int(y.shape[1]),
                "feature_config": FEATURE_CONFIG,
                "config": asdict(cfg),
                "best_params": best_params,
                "epochs_run": int(n_ep),
                "internal_logloss": float(best_int),
                "outer_logloss": float(outer_ll),
                "verification": verify,
            }
            manifest.append(entry)
            log(
                f"  {model_name} fold{k}: params={n_params:,} epochs={n_ep} "
                f"outer={outer_ll:.6f} OOF差={verify['oof_max_abs_diff']:.2e} "
                f"test差={verify.get('test_fold_max_abs_diff', float('nan')):.2e} "
                f"({time.time() - t0:.1f}s) -> {ckpt_path.name}"
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    manifest_path = models_dir / "manifest.json"
    if manifest:
        # 合并旧清单, 保留本次未重跑模型的条目
        old: dict[tuple[str, int], dict] = {}
        if manifest_path.is_file():
            for e in json.loads(manifest_path.read_text(encoding="utf-8")).get("checkpoints", []):
                old[(e["model"], int(e["fold"]))] = e
        for e in manifest:
            old[(e["model"], int(e["fold"]))] = e
        ordered = [old[(m, k)] for m in MODELS for k in common.ROUNDS if (m, k) in old]
        doc = {
            "description": "主实验五个模型 × 五折的最佳权重 (PyTorch state_dict) 与元数据",
            "source_script": "src/export_weights.py",
            "training_pipeline": "src/train_main.py (folds_drug_group.csv, feature_config='base', seed=42)",
            "input_columns": "feature_configs.json -> configs.base.columns (876 维: g- 772 + c- 100 + cond 4)",
            "feature_cache": "results/features/round_{k}_trt.npz (键: g, c, cond, pca_g, pca_c, stats)",
            "output": "206 个评分标签的 logits (推理时 sigmoid; 测试集 ctl_vehicle 行需置 0)",
            "load_example": (
                "import sys; sys.path.insert(0, 'src'); import common, torch; "
                "ckpt = torch.load('results/models/mlp_fold0.pt', map_location='cpu', weights_only=True); "
                "model = common.make_model(ckpt['model_name'], ckpt['n_features'], "
                "common.TrainConfig(**ckpt['config']), n_out=ckpt['n_out']); "
                "model.load_state_dict(ckpt['state_dict']); model.eval()"
            ),
            "checkpoints": ordered,
        }
        manifest_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"[save] {manifest_path} ({len(ordered)} 个权重条目)")

    log(f"[done] 权重导出完成, 耗时 {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

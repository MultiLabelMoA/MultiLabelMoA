"""C 模块: 主模型五折训练与小范围超参调优。

流程
----
1. 对 ``mlp`` / ``res_mlp`` / ``proj_1dcnn`` 在 4 组关键超参上做小范围搜索, 每组配置
   跑满 5 轮, 以 ``internal_val`` 的列平均 Log Loss 为选择依据, 同时记录 ``outer_val``
   成绩到 ``results/tables/hparam_tuning.csv``。
2. 用每个模型锁定的最优配置重新跑 5 折 (完整 epoch 预算 + 早停), 保存 OOF 概率矩阵、
   每折测试集预测与五折平均预测。
3. 汇总参数量、单折平均耗时、各折 outer Log Loss、OOF Log Loss 到
   ``results/tables/main_models_comparison.csv``, 并绘制训练曲线。

``lr`` 与 ``direct_1dcnn`` 属于基准/结构对照, 使用固定配置不参与搜索。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common
from common import N_SCORED, PATHS, SEED, TrainConfig, log

MODELS = ("lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn")
TUNED_MODELS = ("mlp", "res_mlp", "proj_1dcnn")

HPARAM_GRID: dict[str, list[dict]] = {
    # 线性基准需要较强 L2 正则与更长的收敛预算, 否则会过拟合到比常数预测更差
    "lr": [{"lr": 1e-2, "weight_decay": 1e-2}],
    "mlp": [
        {"lr": 1e-3, "dropout": 0.2, "hidden": 512},
        {"lr": 1e-3, "dropout": 0.4, "hidden": 1024},
        {"lr": 5e-4, "dropout": 0.2, "hidden": 1024},
        {"lr": 5e-4, "dropout": 0.4, "hidden": 512},
    ],
    "res_mlp": [
        {"lr": 1e-3, "dropout": 0.2, "hidden": 512},
        {"lr": 1e-3, "dropout": 0.4, "hidden": 1024},
        {"lr": 5e-4, "dropout": 0.2, "hidden": 1024},
        {"lr": 5e-4, "dropout": 0.4, "hidden": 512},
    ],
    # proj_1dcnn 没有隐藏层宽度, 用投影规模 channels*length (512 / 1024) 充当 hidden_dim 维度。
    # 4 组构成 lr × dropout × 投影规模 的 2×2×2 部分因子设计 (取 4/8), 覆盖两个水平各两次。
    "proj_1dcnn": [
        {"lr": 1e-3, "dropout": 0.2, "proj_channels": 64, "proj_length": 16},
        {"lr": 1e-3, "dropout": 0.4, "proj_channels": 32, "proj_length": 16},
        {"lr": 5e-4, "dropout": 0.2, "proj_channels": 32, "proj_length": 16},
        {"lr": 5e-4, "dropout": 0.4, "proj_channels": 64, "proj_length": 16},
    ],
    "direct_1dcnn": [{"lr": 1e-3, "dropout": 0.3}],
}

FIXED = {"epochs": 80, "batch_size": 512, "weight_decay": 1e-4, "patience": 10, "scheduler": "plateau"}

# 个别模型需要不同的收敛预算: (epochs, patience)
MODEL_BUDGET: dict[str, tuple[int, int]] = {"lr": (150, 25)}


def make_cfg(overrides: dict, epochs: int, patience: int) -> TrainConfig:
    params = dict(FIXED)
    params.update(overrides)
    params["epochs"] = epochs
    params["patience"] = patience
    return TrainConfig(**params)


def tune_model(
    model_name: str,
    folds: pd.DataFrame,
    y_scored: np.ndarray,
    device,
    epochs: int,
    patience: int,
    quick: bool,
) -> tuple[dict, dict, list[dict]]:
    """小范围超参搜索; 返回 (最优超参 dict, 最优分数, 全部候选记录)。"""
    grid = HPARAM_GRID[model_name]
    if quick and len(grid) > 2:
        grid = grid[:2]
    rounds = common.ROUNDS if not quick else (0, 1)
    records: list[dict] = []
    best: tuple[float, dict, dict] | None = None

    for cfg_id, overrides in enumerate(grid):
        cfg = make_cfg(overrides, epochs=epochs, patience=patience)
        t0 = time.time()
        result = common.run_cv(
            model_name,
            cfg,
            "base",
            folds,
            y_scored,
            device=device,
            rounds=rounds,
            collect_test=False,
            tag=f"{model_name}#cfg{cfg_id}",
        )
        mean_int = float(np.mean(result["internal_losses"]))
        mean_out = float(np.mean(result["fold_losses"]))
        log(
            f"  [tune] {model_name} cfg{cfg_id} {overrides} -> "
            f"internal={mean_int:.6f} outer={mean_out:.6f} ({time.time() - t0:.0f}s)"
        )
        for k, (i_loss, o_loss, n_ep) in enumerate(
            zip(result["internal_losses"], result["fold_losses"], result["epochs_run"])
        ):
            records.append(
                {
                    "model": model_name,
                    "config_id": cfg_id,
                    "params": json.dumps(overrides, ensure_ascii=False),
                    "round": f"round_{rounds[k]}",
                    "internal_logloss": i_loss,
                    "outer_logloss": o_loss,
                    "epochs_run": n_ep,
                }
            )
        if best is None or mean_int < best[0]:
            best = (mean_int, overrides, {"mean_internal": mean_int, "mean_outer": mean_out})

    assert best is not None
    _, best_overrides, best_scores = best
    log(f"  [tune] {model_name} 最优配置: {best_overrides} (internal={best_scores['mean_internal']:.6f})")
    return best_overrides, best_scores, records


def save_history(model_name: str, histories: list[dict], fold_losses: list[float]) -> None:
    """持久化训练曲线, 这样后续只重跑单个模型时仍能画出全部模型的对比图。"""
    path = PATHS.root / "histories"
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{model_name}.json").write_text(
        json.dumps({"histories": histories, "fold_losses": fold_losses}, ensure_ascii=False),
        encoding="utf-8",
    )


def load_histories() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    path = PATHS.root / "histories"
    if path.is_dir():
        for file in sorted(path.glob("*.json")):
            try:
                out[file.stem] = json.loads(file.read_text(encoding="utf-8"))["histories"]
            except Exception:  # noqa: BLE001
                continue
    return out


def locked_params(model_name: str) -> dict | None:
    """从已有主结果表中读取某模型锁定的超参。"""
    path = PATHS.tables / "main_models_comparison.csv"
    if not path.is_file():
        return None
    table = pd.read_csv(path)
    row = table[table["model"] == model_name]
    if not len(row):
        return None
    try:
        return json.loads(row.iloc[0]["best_params"])
    except Exception:  # noqa: BLE001
        return None


def baserate_reference(folds: pd.DataFrame, y_scored: np.ndarray) -> dict:
    """常数基线: 用 fit 集的标签阳性率直接作为预测, 作为"模型是否学到东西"的下界参照。"""
    oof = np.zeros_like(y_scored, dtype=np.float32)
    fold_losses: list[float] = []
    for k in common.ROUNDS:
        role = folds[f"round_{k}"].to_numpy()
        rate = y_scored[role == "fit"].mean(axis=0).astype(np.float32)
        mask = role == "outer_val"
        oof[mask] = rate
        fold_losses.append(
            common.columnwise_logloss(y_scored[mask], np.tile(rate, (int(mask.sum()), 1)))
        )
    common.save_npy(PATHS.preds / "base_rate_oof.npy", oof)
    oof_ll = common.oof_logloss(oof, y_scored)
    log(f"[baseline] 常数基线 (fit 集标签阳性率): OOF={oof_ll:.6f}")
    return {
        "model": "base_rate",
        "n_params": 0,
        "best_params": "{}",
        "fold_logloss_mean": float(np.mean(fold_losses)),
        "fold_logloss_std": float(np.std(fold_losses)),
        "oof_logloss": oof_ll,
        "internal_logloss_mean": float("nan"),
        "mean_train_seconds_per_fold": 0.0,
        "total_seconds": 0.0,
        "epochs_run": "[]",
        "fold_logloss": json.dumps([round(v, 6) for v in fold_losses]),
    }


def plot_training_curves(all_histories: dict[str, list[dict]], path: Path) -> None:
    models = [m for m in MODELS if m in all_histories]
    n = len(models)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows), squeeze=False)
    for idx, model_name in enumerate(models):
        ax = axes[idx // ncols][idx % ncols]
        histories = all_histories[model_name]
        for k, hist in enumerate(histories):
            ax.plot(hist["internal"], color="#2b6cb0", alpha=0.28, lw=1.0)
            ax.plot(hist["train"], color="#c05621", alpha=0.16, lw=0.8, ls="--")
        max_len = max(len(h["internal"]) for h in histories)
        mean_int = np.full(max_len, np.nan)
        mean_train = np.full(max_len, np.nan)
        for i in range(max_len):
            vals = [h["internal"][i] for h in histories if i < len(h["internal"])]
            trs = [h["train"][i] for h in histories if i < len(h["train"])]
            mean_int[i] = float(np.mean(vals))
            mean_train[i] = float(np.mean(trs))
        ax.plot(mean_int, color="#2b6cb0", lw=2.0, label="internal_val (均值)")
        ax.plot(mean_train, color="#c05621", lw=1.6, ls="--", label="train (均值)")
        ax.set_title(model_name, fontsize=10)
        ax.set_xlabel("epoch")
        ax.set_ylabel("Log Loss")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    fig.suptitle("主模型训练/内部验证损失曲线 (细线=各折, 粗线=均值)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="C 模块: 主模型五折训练")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--epochs", type=int, default=None, help="覆盖最终训练的 epoch 上限")
    parser.add_argument("--tune-epochs", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="已存在 OOF 的模型跳过")
    parser.add_argument("--no-tune", action="store_true", help="跳过超参搜索, 直接复用已锁定配置")
    args = parser.parse_args(argv)

    common.configure(args.results_dir, quick=args.quick)
    common.setup_matplotlib()
    t_start = time.time()
    common.banner("C 模块 | 主模型五折训练 (train_main.py)")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    epochs = args.epochs if args.epochs is not None else (2 if args.quick else FIXED["epochs"])
    tune_epochs = args.tune_epochs if args.tune_epochs is not None else (2 if args.quick else 30)
    tune_patience = 1 if args.quick else 5

    device = common.get_device()
    folds = common.load_folds("drug_group")
    y_scored, _y_aux, sig_ids = common.load_targets()
    if len(folds) != len(y_scored):
        raise ValueError(f"划分 {len(folds)} 行与标签 {len(y_scored)} 行不一致")
    log(f"[input] 处理组 {len(folds):,} 条, 评分标签 {y_scored.shape[1]} 个")

    tuning_records: list[dict] = []
    comparison: list[dict] = []
    all_histories: dict[str, list[dict]] = {}

    for model_name in models:
        common.banner(f"模型 {model_name}")
        oof_path = PATHS.preds / f"{model_name}_oof.npy"
        if args.resume and oof_path.is_file():
            log(f"[skip] {model_name}: 已存在 {oof_path.name}")
            continue

        if model_name in TUNED_MODELS and not args.no_tune:
            best_params, _best_scores, records = tune_model(
                model_name, folds, y_scored, device, tune_epochs, tune_patience, args.quick
            )
            tuning_records.extend(records)
            cfg = make_cfg(best_params, epochs=epochs, patience=FIXED["patience"])
        else:
            budget_epochs, budget_patience = MODEL_BUDGET.get(model_name, (epochs, FIXED["patience"]))
            params = (locked_params(model_name) if args.no_tune else None) or HPARAM_GRID[model_name][0]
            cfg = make_cfg(params, epochs=budget_epochs, patience=budget_patience)
            best_params = params
            if model_name not in TUNED_MODELS:
                tuning_records.append(
                    {
                        "model": model_name,
                        "config_id": 0,
                        "params": json.dumps(best_params, ensure_ascii=False),
                        "round": "fixed",
                        "internal_logloss": np.nan,
                        "outer_logloss": np.nan,
                        "epochs_run": 0,
                    }
                )
            log(f"[cfg] {model_name} 复用配置: {best_params}")

        log(f"[fit] {model_name} 开始 5 折训练 (epochs<={epochs})")
        result = common.run_cv(
            model_name,
            cfg,
            "base",
            folds,
            y_scored,
            device=device,
            collect_test=True,
            tag=model_name,
        )
        oof = result["oof"]
        test_preds = result["test_preds"]

        common.save_npy(oof_path, oof)
        for k, pred in enumerate(test_preds):
            common.save_npy(PATHS.preds / f"{model_name}_test_fold{k}.npy", pred)
        test_mean = np.mean(np.stack(test_preds, axis=0), axis=0).astype(np.float32)
        common.save_npy(PATHS.preds / f"{model_name}_test_mean.npy", test_mean)

        oof_ll = common.oof_logloss(oof, y_scored)
        mean_fold = float(np.mean(result["fold_losses"]))
        std_fold = float(np.std(result["fold_losses"]))
        mean_sec = float(np.mean(result["fold_seconds"]))
        all_histories[model_name] = result["histories"]
        save_history(model_name, result["histories"], result["fold_losses"])
        comparison.append(
            {
                "model": model_name,
                "n_params": int(result["n_params"]),
                "best_params": json.dumps(best_params, ensure_ascii=False),
                "fold_logloss_mean": mean_fold,
                "fold_logloss_std": std_fold,
                "oof_logloss": oof_ll,
                "internal_logloss_mean": float(np.mean(result["internal_losses"])),
                "mean_train_seconds_per_fold": mean_sec,
                "total_seconds": float(np.sum(result["fold_seconds"])),
                "epochs_run": json.dumps(result["epochs_run"]),
                "fold_logloss": json.dumps([round(v, 6) for v in result["fold_losses"]]),
            }
        )
        log(
            f"[done] {model_name}: 参数量 {result['n_params']:,}, "
            f"fold 均值 {mean_fold:.6f}±{std_fold:.6f}, OOF {oof_ll:.6f}, "
            f"单折均时 {mean_sec:.1f}s"
        )

    # 常数基线 (无训练), 作为"模型是否真的学到信号"的下界参照
    comparison.append(baserate_reference(folds, y_scored))

    if tuning_records:
        tuning_path = PATHS.tables / "hparam_tuning.csv"
        new_records = pd.DataFrame(tuning_records)
        if tuning_path.is_file():
            old_records = pd.read_csv(tuning_path)
            old_records = old_records[~old_records["model"].isin(new_records["model"].unique())]
            new_records = pd.concat([old_records, new_records], ignore_index=True)
        new_records.to_csv(tuning_path, index=False)
        log(f"[save] {tuning_path} ({len(new_records)} 行)")

    if comparison:
        table_path = PATHS.tables / "main_models_comparison.csv"
        if table_path.is_file():
            old = pd.read_csv(table_path)
            merged = pd.concat([old[~old["model"].isin([r["model"] for r in comparison])], pd.DataFrame(comparison)])
        else:
            merged = pd.DataFrame(comparison)
        merged.to_csv(table_path, index=False)
        log(f"[save] {table_path}")

    if all_histories:
        plot_training_curves(load_histories(), PATHS.figures / "training_curves.png")
        log(f"[save] {PATHS.figures / 'training_curves.png'}")

    log(f"[done] C 模块完成, 耗时 {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

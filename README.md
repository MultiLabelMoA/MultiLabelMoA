# v2 · 辅助标签多任务（seed 44 权重分支）

> 分支：`v2-aux-seed44` · 基于 `v2-aux-multitask` @ `c5a0f8e`（完整 3 种子版本） · 生成：2026-12-23
>
> **本分支内容**：从 `v2-aux-multitask` 中单独取出 **seed 44** 的 105 个多任务权重（7 模型 × 3 划分 × 5 折）及其配置/指标；`seed42` 与 `seed43` 的权重目录已从本分支移除（完整 3 种子见 `v2-aux-multitask`；另一个单种子分支见 `v2-aux-seed43`）。

## 这个分支做什么

v2 的辅助标签多任务实验：把 402 个 non-scored 辅助标签并入训练（输出 608 维），在 7 模型 × 3 划分 × 3 种子（42/43/44）上跑 63 个 OOF，验证辅助标签迁移的收益。**本分支只保留 seed 44 的部分**（21 个 OOF、105 个权重）。

## 代码路径

- `src/train_aux_sweep.py`：608 输出多任务训练（`--seeds` / `--splits` / `--models`）
- `src/common.py`、`src/models.py`、`src/extra_models.py`、`src/extra_preprocessing.py`
- `src/build_features.py`、`src/make_folds.py`

## 配置路径

- `results/aux_sweep/seed44/{split}/{model}/run_config.json`：每次 run 的配置
- `results/aux_sweep/seed44/oof_losses_21.csv`：seed 44 的 21 个 OOF（206 列）
- `results/aux_sweep/seed44/oof_losses_pivot_206.csv`、`oof_losses_pivot_203.csv`：seed 44 的透视表
- `results/aux_sweep/oof_losses_63.csv`、`oof_losses_pivot_206_seed{42,43,44}.csv` 等跨种子汇总（保留作对照）
- `results/feature_configs.json`：876 维 base 特征定义

## 权重路径

- `results/aux_sweep/seed44/{split}/{model}/fold_{k}_best.pt`：7 模型 × 3 划分 × 5 折 = **105** 个（seed 44）
- 注意：输出头是 608 维（206 scored + 402 aux），不是 206 维；推理时取前 206 列。
- 其他种子的权重：`v2-aux-multitask`（seed 42/43/44 全量）或 `v2-aux-seed43`（另一个单种子分支）。

## 结果（seed 44，206 列 OOF）

| model | drug_group | Dplus | E |
|---|---:|---:|---:|
| lr | 0.026226 | 0.026122 | 0.023366 |
| mlp | 0.021884 | 0.021305 | 0.018976 |
| res_mlp | 0.021658 | 0.021120 | 0.018909 |
| proj_1dcnn | 0.021143 | 0.021123 | 0.018666 |
| direct_1dcnn | 0.023289 | 0.023253 | 0.021344 |
| clustered_branch_1dcnn | 0.023468 | 0.023439 | 0.021352 |
| deepinsight_2dcnn | 0.023114 | 0.023129 | 0.021677 |

- 7 模型均值（seed 44）：drug_group = **0.022969**，Dplus = **0.022784**，E = **0.020613**
- 最佳单模型（seed 44）：`proj_1dcnn`（E 0.018666，Dplus 0.021123，drug_group 0.021143）
- 完整 3 种子均值/标准差见 `v2-aux-multitask` 的 README 或 `AUX_SWEEP.md` §5。

## 复现

```powershell
python src/train_aux_sweep.py --seeds 44
```

## 口径与注意

- 3 折角色；多任务整体没有稳定超过单任务，后续版本只在部分模型上保留预训练/辅助迁移。
- 本分支保留 seed 44 的 105 个多任务权重；`oof.npy` / `test_mean.npy` 未入库（由 metrics/CSV 记录结果）。
- 跨种子汇总 CSV（`oof_losses_63.csv` 等）保留；其他种子的权重目录（`seed42/`、`seed43/`）已移除。

## 目录说明

- `src/`、`tools/`：该版本的代码快照；`data/processed/`、`MoA_CV_v1_seed42(1)/`：分折与标签（原始 `lish-moa/` 需从 Kaggle 下载）。
- `results/`：该版本的配置、权重、metrics/summary；为控制分支体积，`oof.npy` / `test_mean.npy` / 特征缓存未入库，可按代码与配置重建。
- `PROJECT_README.md`：原仓库 README（保留项目总览与历史说明）。

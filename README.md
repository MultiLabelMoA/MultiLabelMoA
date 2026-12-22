# v2 · 辅助标签多任务（608 输出，7 模型 × 3 划分 × 3 种子，3 折角色，876 维）

> 分支：`v2-aux-multitask` · 基于 `99174ef`（muon-optimizer @ 99174ef（aux sweep + Muon + 4+1）） · 生成：2026-12-21

## 这个分支做什么

把 402 个 non-scored 辅助标签并入训练（输出 608 维），在 7 模型 × 3 划分 × 3 种子（42/43/44）上跑 63 个 OOF，验证辅助标签迁移的收益。

## 代码路径

- `src/train_aux_sweep.py`：608 输出多任务训练（`--seeds` / `--splits` / `--models`）
- `src/common.py`、`src/models.py`、`src/extra_models.py`、`src/extra_preprocessing.py`
- `src/build_features.py`、`src/make_folds.py`

## 配置路径

- `results/aux_sweep/seed{s}/{split}/{model}/run_config.json`：每次 run 的配置
- `results/aux_sweep/oof_losses_63.csv`：63 个 OOF 全表
- `results/feature_configs.json`：876 维 base 特征定义

## 权重路径

- `results/aux_sweep/seed{42,43,44}/{split}/{model}/fold_{k}_best.pt`：7 模型 × 3 划分 × 3 种子 × 5 折 = **315** 个
- 注意：输出头是 608 维（206 scored + 402 aux），不是 206 维；推理时取前 206 列。

## 结果

| split | model | 206 mean | 206 std | 203 mean |
|---|---|---|---|---|
| Dplus | clustered_branch_1dcnn | 0.023346 | 0.000189 | 0.021183 |
| Dplus | deepinsight_2dcnn | 0.023168 | 0.000059 | 0.021170 |
| Dplus | direct_1dcnn | 0.023209 | 0.000102 | 0.021165 |
| Dplus | lr | 0.026333 | 0.000218 | 0.024814 |
| Dplus | mlp | 0.021252 | 0.000271 | 0.020049 |
| Dplus | proj_1dcnn | 0.021163 | 0.000049 | 0.019375 |
| Dplus | res_mlp | 0.020981 | 0.000146 | 0.019673 |
| E | clustered_branch_1dcnn | 0.021349 | 0.000011 | 0.020423 |
| E | deepinsight_2dcnn | 0.021502 | 0.000155 | 0.020525 |
| E | direct_1dcnn | 0.021518 | 0.000166 | 0.020510 |
| E | lr | 0.023464 | 0.000271 | 0.023093 |
| E | mlp | 0.018941 | 0.000080 | 0.018554 |
| E | proj_1dcnn | 0.018797 | 0.000125 | 0.018237 |
| E | res_mlp | 0.018854 | 0.000062 | 0.018395 |
| drug_group | clustered_branch_1dcnn | 0.023361 | 0.000093 | 0.020953 |
| drug_group | deepinsight_2dcnn | 0.023305 | 0.000166 | 0.020808 |
| drug_group | direct_1dcnn | 0.023303 | 0.000039 | 0.020743 |
| drug_group | lr | 0.026430 | 0.000181 | 0.024330 |
| drug_group | mlp | 0.021837 | 0.000052 | 0.019533 |
| drug_group | proj_1dcnn | 0.021319 | 0.000176 | 0.019206 |
| drug_group | res_mlp | 0.021828 | 0.000154 | 0.019510 |

- 7 模型均值 OOF206：Dplus=0.022779；E=0.020632；drug_group=0.023055
- 最佳单模型：`proj_1dcnn`（E，0.018797）

结果文件：

- `results/aux_sweep/oof_losses_63.csv`
- `results/aux_sweep/oof_losses_pivot_206_mean.csv`、`..._std.csv`
- `results/aux_sweep/aux_vs_single_seed42.csv`

## 复现

```powershell
python src/train_aux_sweep.py
```

## 口径与注意

- 3 折角色；3 seeds 平均用于对比。多任务整体没有稳定超过单任务，后续版本只在部分模型上保留预训练/辅助迁移。
- 本分支保留 315 个多任务权重；`oof.npy` / `test_mean.npy` 未入库（由 metrics/CSV 记录结果）。

## 目录说明

- `src/`、`tools/`：该版本的代码快照；`data/processed/`、`MoA_CV_v1_seed42(1)/`：分折与标签（原始 `lish-moa/` 需从 Kaggle 下载）。
- `results/`：该版本的配置、权重、metrics/summary；为控制分支体积，`oof.npy` / `test_mean.npy` / 特征缓存未入库，可按代码与配置重建。
- `PROJECT_README.md`：原仓库 README（保留项目总览与历史说明）。

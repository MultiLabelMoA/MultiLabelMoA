# v0 · 初始 7 模型 × 3 划分（3 折角色，876 维）

> 分支：`v0-initial-7models` · 基于 `8b414f5`（main @ 8b414f5（初始 5 主模型 + 2 新模型）） · 生成：2026-12-21

## 这个分支做什么

建立 5 个主模型 + 2 个新模型，在 `drug_group` / `D+` / `E` 三套划分上跑 3 折角色协议（3 折训练 / 1 折 internal 早停 / 1 折 outer 打分），产出 21 个 OOF。

## 代码路径

- `src/train_main.py`：5 个主模型（lr / mlp / res_mlp / proj_1dcnn / direct_1dcnn）五折训练
- `src/train_extra_conv.py`：2 个新模型（clustered_branch_1dcnn / deepinsight_2dcnn）
- `src/train_split_sweep.py`：7 模型在 D+ / E 两套划分上的 sweep
- `src/build_features.py`：876 维 base 特征（fit-only scaler/PCA）
- `src/make_folds.py`：划分生成；`src/models.py`、`src/extra_models.py`、`src/extra_preprocessing.py`、`src/common.py`
- `src/export_weights.py`：导出 `results/models/` 的 25 个权重

## 配置路径

- `results/feature_configs.json`：特征列定义（base 876 维）
- `results/models/manifest.json`：5 主模型权重清单、sha256、锁定超参与完整训练配置
- `results/tables/main_models_comparison.csv`：5 主模型 best params / OOF / 每折 Log Loss
- `results/extra_models/<model>/metrics.json`、`results/split_sweep/<split>/<model>/metrics.json`：其余 16 个 OOF 的配置与结果

## 权重路径

- `results/models/{model}_fold{k}.pt`：5 主模型 × 5 折 = **25** 个
- `results/extra_models/{model}/fold_{k}_best.pt`：2 新模型 × 5 折 = **10** 个
- `results/split_sweep/{Dplus,E}/{model}/fold_{k}_best.pt`：7 模型 × 2 划分 × 5 折 = **70** 个
- 合计 **105** 个 `.pt`

## 结果

| split | model | protocol | features | optimizer | OOF206 | OOF203 |
|---|---|---|---|---|---|---|
| drug_group | clustered_branch_1dcnn | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.023606 | 0.021279 |
| Dplus | clustered_branch_1dcnn | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.023614 | 0.021496 |
| E | clustered_branch_1dcnn | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.021627 | 0.020730 |
| drug_group | deepinsight_2dcnn | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.023399 | 0.020635 |
| Dplus | deepinsight_2dcnn | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.022495 | 0.020899 |
| E | deepinsight_2dcnn | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.020404 | 0.019744 |
| drug_group | direct_1dcnn | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.023276 | 0.020589 |
| Dplus | direct_1dcnn | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.023046 | 0.020983 |
| E | direct_1dcnn | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.021269 | 0.020293 |
| drug_group | lr | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.026531 | 0.024406 |
| Dplus | lr | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.026163 | 0.024830 |
| E | lr | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.023809 | 0.023448 |
| drug_group | mlp | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.022019 | 0.019821 |
| Dplus | mlp | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.021330 | 0.020340 |
| E | mlp | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.019010 | 0.018625 |
| drug_group | proj_1dcnn | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.021268 | 0.019317 |
| Dplus | proj_1dcnn | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.021236 | 0.019422 |
| E | proj_1dcnn | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.019016 | 0.018433 |
| drug_group | res_mlp | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.021697 | 0.019469 |
| Dplus | res_mlp | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.020758 | 0.019762 |
| E | res_mlp | 3-role (3 train / 1 internal / 1 outer) | base 876 | AdamW | 0.018799 | 0.018376 |

- 7 模型均值 OOF206：Dplus=0.022663；E=0.020562；drug_group=0.023114
- 最佳单模型：`res_mlp`（E，0.018799）

结果文件：

- `results/split_sweep/oof_losses_21.csv`（7 模型 × 3 划分的 206/203 OOF 全表）
- `results/split_sweep/oof_losses_pivot_206.csv`
- `results/tables/main_models_comparison.csv`
- `results/models/manifest.json`（含每折 OOF 与核对差值）

## 复现

```powershell
python src/make_folds.py
python src/build_features.py
python src/train_main.py --no-tune
python src/train_extra_conv.py
python src/train_split_sweep.py --splits Dplus,E
python src/export_weights.py
```

## 口径与注意

- 3 折角色协议；`drug_group` / `D+` / `E` 三套划分难度不同，不可直接横比。
- 本分支只保留 v0 的代码与 105 个权重；`results/features/` 特征缓存与 `lish-moa/` 原始数据未入库，需按上面命令重建/下载。

## 目录说明

- `src/`、`tools/`：该版本的代码快照；`data/processed/`、`MoA_CV_v1_seed42(1)/`：分折与标签（原始 `lish-moa/` 需从 Kaggle 下载）。
- `results/`：该版本的配置、权重、metrics/summary；为控制分支体积，`oof.npy` / `test_mean.npy` / 特征缓存未入库，可按代码与配置重建。
- `PROJECT_README.md`：原仓库 README（保留项目总览与历史说明）。

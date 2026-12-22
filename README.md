# v6 · Final handoff v1（7 模型，drug_group 3 折角色，953 维 + smoothing 0.001）

> 分支：`v6-handoff-dg-953` · 基于 `a9b49ad`（final-handoff-v1-weights @ a9b49ad） · 生成：2026-12-21

## 这个分支做什么

第一个最终交付版本：7 模型统一用 953 维 `base_pca_stats` + 0.001 label smoothing + HPO final 配置，`drug_group` 3 折角色；配套 baseline check 与 res_mlp 对照。

## 代码路径

- `src/train_final_handoff.py`：`--protocol three --config-set final --smoothing 0.001`
- `tools/check_final_effects.py`：baseline 对照
- `src/build_features.py`：953 维特征

## 配置路径

- `results/final_handoff/selected_best_config.json`：每模型选中的配置
- `results/final_handoff/config_check.csv`：配置核对
- `results/final_handoff/summary.csv`：7 模型 OOF206/203
- `results/final_handoff_baseline_check/summary.csv`、`results/final_handoff_res_base/summary.csv`：对照

## 权重路径

- `results/final_handoff/{model}/fold_{k}_best.pt`：7 × 5 = **35** 个
- `results/final_handoff_baseline_check/{model}/fold_{k}_best.pt`：**25** 个（5 模型 baseline 对照）
- `results/final_handoff_res_base/res_mlp/fold_{k}_best.pt`：**5** 个（res_mlp baseline 对照）
- 合计 **65** 个 `.pt`

## 结果

| split | model | protocol | features | optimizer | OOF206 | OOF203 |
|---|---|---|---|---|---|---|
| drug_group | lr | 3-role | base_pca_stats 953 | AdamW | 0.026149 | 0.023823 |
| drug_group | mlp | 3-role | base_pca_stats 953 | AdamW | 0.021592 | 0.019457 |
| drug_group | res_mlp | 3-role | base_pca_stats 953 | AdamW | 0.021334 | 0.019443 |
| drug_group | proj_1dcnn | 3-role | base_pca_stats 953 | AdamW | 0.021372 | 0.019365 |
| drug_group | direct_1dcnn | 3-role | base_pca_stats 953 | AdamW | 0.023148 | 0.020652 |
| drug_group | clustered_branch_1dcnn | 3-role | base_pca_stats 953 | AdamW | 0.021567 | 0.019134 |
| drug_group | deepinsight_2dcnn | 3-role | base_pca_stats 953 | AdamW | 0.021404 | 0.018979 |

- 7 模型均值 OOF206：drug_group=0.022366
- 最佳单模型：`res_mlp`（drug_group，0.021334）

结果文件：

- `results/final_handoff/summary.csv`
- `results/final_handoff/final_vs_base.csv`、`effect_decomposition.csv`
- `results/final_handoff/selected_best_config.json`

## 复现

```powershell
python src/build_features.py
python src/train_final_handoff.py --protocol three --config-set final --smoothing 0.001
python tools/check_final_effects.py
```

## 口径与注意

- 3 折角色；`drug_group` 无同药重叠。
- v6 是 handoff v1，后来被 v7（4+1 drug_group）和 v8（4+1 E）取代；当前 `handoff/base_models/` 是 v8，不在本分支。

## 目录说明

- `src/`、`tools/`：该版本的代码快照；`data/processed/`、`MoA_CV_v1_seed42(1)/`：分折与标签（原始 `lish-moa/` 需从 Kaggle 下载）。
- `results/`：该版本的配置、权重、metrics/summary；为控制分支体积，`oof.npy` / `test_mean.npy` / 特征缓存未入库，可按代码与配置重建。
- `PROJECT_README.md`：原仓库 README（保留项目总览与历史说明）。

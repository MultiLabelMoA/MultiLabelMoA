# v7 · Final handoff v2（4+1 + drug_group，953 维，AdamW/Muon 候选 + 876 基线）

> 分支：`v7-handoff-4plus1-dg` · 基于 `1bd2a18`（final-handoff-v2-4plus1 @ 1bd2a18） · 生成：2026-12-21

## 这个分支做什么

把最终交付切到 4+1 + `drug_group`；每模型比较 4 个候选（AdamW/Muon × 953 `base_pca_stats`+0.001 / 876 base），按 206 OOF 选最佳。

## 代码路径

- `src/train_final_handoff.py`：`--protocol valtest --optimizer adamw|muon`
- `tools/build_final_4plus1_handoff.py`：候选比较与选中打包
- `tools/check_final_effects.py`

## 配置路径

- `results/final_4plus1/selected_best_config.json`：每模型选中的候选与候选分数
- `results/final_4plus1/selected_summary.csv`：7 模型选中结果
- `results/final_4plus1/adamw/summary.csv`、`muon/summary.csv`：两优化器候选明细

## 权重路径

- `results/final_4plus1/adamw/{model}/fold_{k}_best.pt`：7 × 5 = **35** 个
- `results/final_4plus1/muon/{model}/fold_{k}_best.pt`：7 × 5 = **35** 个
- 合计 **70** 个候选 `.pt`；每模型选中 1 个候选（5 折）

## 结果

| split | model | protocol | features | optimizer | OOF206 | OOF203 |
|---|---|---|---|---|---|---|
| drug_group | lr | 4+1 | base_pca_stats 953 | adamw | 0.023559 | 0.022782 |
| drug_group | mlp | 4+1 | base_pca_stats 953 | adamw | 0.020506 | 0.019107 |
| drug_group | res_mlp | 4+1 | base_pca_stats 953 | adamw | 0.020097 | 0.019145 |
| drug_group | proj_1dcnn | 4+1 | base_pca_stats 953 | muon | 0.020391 | 0.018956 |
| drug_group | direct_1dcnn | 4+1 | base_pca_stats 953 | muon | 0.021367 | 0.020140 |
| drug_group | clustered_branch_1dcnn | 4+1 | base_pca_stats 953 | muon | 0.020287 | 0.019316 |
| drug_group | deepinsight_2dcnn | 4+1 | base_pca_stats 953 | adamw | 0.020099 | 0.018909 |

- 7 模型均值 OOF206：drug_group=0.020901
- 最佳单模型：`res_mlp`（drug_group，0.020097）

结果文件：

- `results/final_4plus1/selected_summary.csv`
- `results/final_4plus1/selected_best_config.json`
- `results/final_4plus1/adamw/summary.csv`、`muon/summary.csv`

## 复现

```powershell
python src/train_final_handoff.py --protocol valtest --optimizer adamw --config-set final --smoothing 0.001
python src/train_final_handoff.py --protocol valtest --optimizer muon --config-set final --smoothing 0.001
python tools/build_final_4plus1_handoff.py
```

## 口径与注意

- 4+1 是乐观口径；`drug_group` 无同药重叠。
- v7 后来被 v8（4+1 E）取代；当前 `handoff/base_models/` 是 v8。

## 目录说明

- `src/`、`tools/`：该版本的代码快照；`data/processed/`、`MoA_CV_v1_seed42(1)/`：分折与标签（原始 `lish-moa/` 需从 Kaggle 下载）。
- `results/`：该版本的配置、权重、metrics/summary；为控制分支体积，`oof.npy` / `test_mean.npy` / 特征缓存未入库，可按代码与配置重建。
- `PROJECT_README.md`：原仓库 README（保留项目总览与历史说明）。

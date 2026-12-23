# v9 · v4 新特征 + 新配方（4+1，7 模型 × 2 划分，3 种子）

> 分支：`v9-v4-seed43-44-e` · 基于 `v9-v4-final` @ `4c91115` · 生成：2026-12-23；更新：2026-12-23（追加 seed 45/46）
>
> **本分支新增**：**E 划分**下 7 模型 × 5 折 × **seed 43/44/45/46** 的权重（每 seed 35 个，合计 **140** 个，`results/v4/final_weights_E_seed{43,44,45,46}/`）及配置（`results/v4/configs/final_E_seed{43,44,45,46}.json`）；协议 4+1（4 折训练 / 1 折验证+测试）。分支名沿用创建时的 `v9-v4-seed43-44-e`，后续追加了 seed 45/46。v9 原有的 seed-42 权重（`results/v4/final_weights/`，14 格）保持不变。

## 这个分支做什么

在 4+1 下对 7 模型 × {drug_group, E} 系统尝试 brainstorm 第 1/2/3 项：raw PCA / raw+stats / cnn_* 特征、预训练+换头微调、EMA、标签平滑、裁剪与 3 种子平均；最终 14 格全部优于旧基线。

## 代码路径

- `src/train_v4.py`：7 模型 + AdamW/Muon + 4+1 + EMA + 平滑 + joint/pretrain + 裁剪评估
- `src/build_features_v4.py`：27 组 fit-only 特征（两套划分）
- `src/probe_v4.py`、`src/summarize_v4.py`：特征探针与汇总
- `tools/v4_configs.py`、`tools/finalize_v4.py`、`tools/make_selections.py`、`tools/analyze_v4.py`
- `tools/load_v4_model.py`：加载 `results/v4/final_weights/` 的 checkpoint 并预测
- `tools/build_extra_nostd_specs.py`、`tools/collect_v4_final_weights.py`、`tools/build_v4_report.py`、`tools/build_model_versions.py`

## 配置路径

- `results/v4/configs/final_fast.json`、`final_lr.json`、`final_slowE.json`、`final_slowDG_direct.json`、`final_slowDG_rest.json`：最终 14 格 × 3 种子的配置
- `results/v4/configs/selections_all.json`：14 格最终选择
- `results/v4/final_weights/<split>/<model>/config.json`、`manifest.json`：seed-42 每格配置
- `results/v4/configs/` 下另有 feature screen / fullval / HPO 配置

## 权重路径

- `results/v4/final_weights_E_seed{43,44,45,46}/{E}/{model}/fold_{0..4}_best.pt`：**E 划分** 7 模型 × 5 折 × 4 种子 = **140** 个（每 seed 35 个；seed 43/44 与追加的 seed 45/46）
- `results/v4/final_weights_E_seed{43,44,45,46}/manifest.json`：每格 run_id、配置、OOF、sha256、重建校验记录
- `results/v4/configs/final_E_seed{43,44,45,46}.json`：各 seed 的 7 个 E 划分配置（`save_checkpoints=true`）
- `results/v4/final_weights/{split}/{model}/fold_{0..4}_best.pt`：14 格 × 5 折 = **70** 个（**seed 42**，沿用 v9）
- 注意：14 个最终结果是 seeds 42/43/44 的 **3 种子平均**；本分支新增的 E 权重由 `src/train_v4.py` 按与 seed-42 E 格相同的配置训练得到。其中 seed 43/44 是原 3 种子 run 的重训（重建的 OOF / 测试预测与 `results/v4/runs/` 中原始 run 逐元素一致，最大绝对差 0）；seed 45/46 为追加的新种子（按相同配置、不同随机种子新训），其 checkpoint 重建的 OOF / 测试预测与自身保存的 OOF / test_mean 一致（最大绝对差 < 1e-6）。其余 seed 43–46 的 drug_group 权重可用 `results/v4/configs/final_*.json` + `save_checkpoints=true` 重训。

## 结果

| split | model | feature | opt | seeds | OOF206 | OOF203 | clip | avg | aux |
|---|---|---|---|---|---|---|---|---|---|
| E | mlp | raw_pca_nostd | adamw | 42,43,44 | 0.017390 | 0.017402 | 0.000100 | logit | none |
| E | proj_1dcnn | raw_pca_nostd | adamw | 42,43,44 | 0.017398 | 0.017404 | 0.000200 | prob | pretrain |
| E | res_mlp | raw_stats | adamw | 42,43,44 | 0.017651 | 0.017657 | 0.000000 | logit | none |
| E | deepinsight_2dcnn | cnn_raw_pca_stats | adamw | 42,43,44 | 0.017663 | 0.017646 | 0.000200 | logit | none |
| E | clustered_branch_1dcnn | cnn_raw_pca_stats | adamw | 42,43,44 | 0.017705 | 0.017681 | 0.000100 | prob | none |
| E | direct_1dcnn | raw_pca_g30_c10 | adamw | 42,43,44 | 0.018224 | 0.018127 | 0.000100 | logit | none |
| E | lr | raw_pca_g30_c10 | adamw | 42,43,44 | 0.018361 | 0.018287 | 0.000700 | logit | pretrain |
| drug_group | proj_1dcnn | raw_pca_stats | adamw | 42,43,44 | 0.019437 | 0.018353 | 0.000500 | prob | pretrain |
| drug_group | mlp | raw_pca_nostd | adamw | 42,43,44 | 0.019556 | 0.018679 | 0.000500 | logit | pretrain |
| drug_group | res_mlp | raw_stats_extra | adamw | 42,43,44 | 0.019701 | 0.018735 | 0.000000 | logit | none |
| drug_group | deepinsight_2dcnn | cnn_rg_pca_stats | adamw | 42,43,44 | 0.019900 | 0.018877 | 0.000300 | prob | none |
| drug_group | clustered_branch_1dcnn | cnn_rg_pca_stats | adamw | 42,43,44 | 0.020120 | 0.018834 | 0.000300 | prob | none |
| drug_group | lr | raw_pca | adamw | 42,43,44 | 0.020152 | 0.019388 | 0.000700 | logit | pretrain |
| drug_group | direct_1dcnn | raw_pca_g30_c10 | muon | 42,43,44 | 0.020589 | 0.019171 | 0.000500 | prob | none |

- 7 模型均值：E **0.017770**、drug_group **0.019922**（旧基线 0.018606 / 0.020901）。

E 划分逐模型 per-seed OOF206（4+1，206 列）：

| model | seed 43 | seed 44 | seed 45 | seed 46 | mean(43–46) |
|---|---:|---:|---:|---:|---:|
| mlp | 0.017478 | 0.017511 | 0.017459 | 0.017472 | 0.017480 |
| proj_1dcnn | 0.017551 | 0.017517 | 0.017538 | 0.017525 | 0.017533 |
| deepinsight_2dcnn | 0.017745 | 0.017750 | 0.017761 | 0.017748 | 0.017751 |
| clustered_branch_1dcnn | 0.017820 | 0.017848 | 0.017832 | 0.017836 | 0.017834 |
| res_mlp | 0.017891 | 0.017907 | 0.017890 | 0.017888 | 0.017894 |
| direct_1dcnn | 0.018346 | 0.018395 | 0.018369 | 0.018384 | 0.018374 |
| lr | 0.018483 | 0.018486 | 0.018485 | 0.018485 | 0.018485 |

- 7 模型均值：seed 43 **0.017902**、seed 44 **0.017916**、seed 45 **0.017905**、seed 46 **0.017905**；4 种子均值 **0.017907**。
- 完整说明见 `results/v4/REPORT.md`；每格指标见 `results/v4/final/<split>/<model>/metrics.json`。

结果文件：

- `results/v4/final/summary_14.csv`（14 格最终结果，含 206/203、baseline、Δ、clip、avg、aux）
- `results/v4/final/summary_14.md`、`results/v4/final/submissions_14.zip`
- `results/v4/final/<split>/<model>/metrics.json`、`label_metrics.csv`（逐格 OOF/203 指标）
- `results/v4/final_weights/<split>/<model>/fold_metrics.csv`（seed-42 每折验证 loss）
- `results/v4/final_weights_E_seed{43,44,45,46}/`（各 35 个 E 划分权重 + `manifest.json` + `README.md`）
- `results/v4/REPORT.md`（完整方法、特征/HPO 发现、14 结果、口径）
- `results/v4_probe/`（特征探针的 summary/pivot，无 `.pt`）

## 复现

```powershell
python src/build_features_v4.py --splits drug_group,E --specs all
python tools/build_extra_nostd_specs.py
python src/train_v4.py --configs results/v4/configs/final_fast.json --out-dir results/v4/runs --features-root results/v4 --mapping-root results/v4/mappings
python src/train_v4.py --configs results/v4/configs/final_lr.json ...
python src/train_v4.py --configs results/v4/configs/final_slowE.json ...
python src/train_v4.py --configs results/v4/configs/final_slowDG_direct.json ...
python src/train_v4.py --configs results/v4/configs/final_slowDG_rest.json ...
python tools/make_selections.py --configs ... --out results/v4/configs/selections_all.json
# 重新生成 seed 43–46 E 划分的 35 个权重（seed 43/44 用全新 out-dir 避开已有同名 run；seed 45/46 为新增种子）
python src/train_v4.py --configs results/v4/configs/final_E_seed43.json --out-dir results/v4/runs_E_seed43 --features-root results/v4 --mapping-root results/v4/mappings
python src/train_v4.py --configs results/v4/configs/final_E_seed44.json --out-dir results/v4/runs_E_seed44 --features-root results/v4 --mapping-root results/v4/mappings
python src/train_v4.py --configs results/v4/configs/final_E_seed45.json --out-dir results/v4/runs_E_seed45 --features-root results/v4 --mapping-root results/v4/mappings
python src/train_v4.py --configs results/v4/configs/final_E_seed46.json --out-dir results/v4/runs_E_seed46 --features-root results/v4 --mapping-root results/v4/mappings
python tools/finalize_v4.py --selections results/v4/configs/selections_all.json --out-dir results/v4/final
```

## 口径与注意

- 4+1 是乐观口径；E 是混合/有泄露划分；14 格在同一 OOF 上按格选最佳，有选择偏差。
- 本分支不包含 17 GB 特征缓存（`results/v4/features_*`）与 4.7 GB 中间 runs；只保留最终权重、配置、metrics、submission 与报告。
- 加载 checkpoint 用 `tools/load_v4_model.py`：默认读 `results/v4/final_weights/`（seed 42 的 14 格）；读本分支新增的 E seed 权重时加 `--weights-root results/v4/final_weights_E_seed43`（或 `_seed44` / `_seed45` / `_seed46`）。已验证 fold val loss 与 `fold_metrics.csv` 完全一致；seed 43/44 权重重建的 OOF 与原始 run 逐元素一致，seed 45/46 权重重建的 OOF / test_mean 与自身保存结果一致（最大绝对差 < 1e-6）。

## 目录说明

- `src/`、`tools/`：该版本的代码快照；`data/processed/`、`MoA_CV_v1_seed42(1)/`：分折与标签（原始 `lish-moa/` 需从 Kaggle 下载）。
- `results/`：该版本的配置、权重、metrics/summary；为控制分支体积，`oof.npy` / `test_mean.npy` / 特征缓存未入库，可按代码与配置重建。
- `PROJECT_README.md`：原仓库 README（保留项目总览与历史说明）。

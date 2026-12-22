# v1 · HPO 调参（7 模型，drug_group 3 折角色，876 维；D+/E 验证）

> 分支：`v1-hpo` · 基于 `8b414f5`（main @ 8b414f5） · 生成：2026-12-21

## 这个分支做什么

对 7 个模型做小范围超参搜索（68 配置 × 5 折），在 `drug_group` 上选 best，再用 best 配置在 `D+` / `E` 上复核。**该版本只保存了 OOF/test 指标与 config，没有保存 `.pt` 权重。**

## 代码路径

- `src/tune_models.py`：HPO 搜索
- `src/verify_tuned.py`：best 配置在 D+ / E 上复核
- `tools/summarize_hpo.py`：汇总表
- `src/train_main.py`、`src/models.py`、`src/extra_models.py`、`src/common.py`：训练与模型

## 配置路径

- `results/hpo/<model>/best/config.json`：每模型 best 配置
- `results/hpo/<model>/configs.json`：搜索空间
- `results/hpo/summary.csv`：baseline / best / D+ / E 汇总

## 权重路径

- **未保存 `.pt`**（0 个权重）；每模型 `results/hpo/<model>/best/` 有 `metrics.json`、`config.json`、`fold_metrics.csv`（OOF/test `.npy` 未入库）。
- 如需权重，按 `results/hpo/<model>/best/config.json` 重训即可。

## 结果

| model | baseline206 | best206 | Δ206 | D+206 | E206 | best_config |
|---|---|---|---|---|---|---|
| lr | 0.026531 | 0.026053 | -0.000477 | 0.025569 | 0.022669 | lr_02_lr3e2 |
| mlp | 0.022019 | 0.021651 | -0.000368 | 0.020880 | 0.018952 | mlp_01_h256 |
| res_mlp | 0.021697 | 0.021586 | -0.000111 | 0.020802 | 0.018977 | res_04_lr1e4 |
| proj_1dcnn | 0.021268 | 0.021268 | 0.000000 | 0.021236 | 0.019016 | proj_00_base |
| direct_1dcnn | 0.023276 | 0.023105 | -0.000171 | 0.022567 | 0.021011 | direct_03_drop1 |
| clustered_branch_1dcnn | 0.023606 | 0.023098 | -0.000507 | 0.022616 | 0.020914 | clust_03_drop1 |
| deepinsight_2dcnn | 0.023076 | 0.022402 | -0.000675 | 0.021750 | 0.019938 | deep_07_k5 |

- 完整 206/203：`results/hpo/summary.csv`、`results/hpo/oof_losses_best_21.csv`。

结果文件：

- `results/hpo/summary.csv`（baseline / best / D+ / E 的 206/203）
- `results/hpo/oof_losses_best_21.csv`、`results/hpo/baseline_vs_tuned_21.csv`
- `results/hpo/oof_losses_pivot_best_206.csv`、`..._203.csv`

## 复现

```powershell
python src/tune_models.py
python src/verify_tuned.py
python tools/summarize_hpo.py
```

## 口径与注意

- HPO best 是按 `drug_group` OOF 选的；`D+` / `E` 列是迁移验证，不是重新选参。
- 该版本没有权重文件，所以分支体积很小。

## 目录说明

- `src/`、`tools/`：该版本的代码快照；`data/processed/`、`MoA_CV_v1_seed42(1)/`：分折与标签（原始 `lish-moa/` 需从 Kaggle 下载）。
- `results/`：该版本的配置、权重、metrics/summary；为控制分支体积，`oof.npy` / `test_mean.npy` / 特征缓存未入库，可按代码与配置重建。
- `PROJECT_README.md`：原仓库 README（保留项目总览与历史说明）。

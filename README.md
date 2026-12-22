# v8 · Final handoff v3（4+1 + E，953 维，AdamW/Muon 候选 + 876 基线；当前 handoff）

> 分支：`v8-handoff-4plus1-e` · 基于 `eae94d9`（final-handoff-v3-E-4plus1 @ eae94d9（当前 HEAD）） · 生成：2026-12-21

## 这个分支做什么

当前最终基模 handoff：4+1 + `E` 划分；每模型比较 4 个候选（AdamW/Muon × 953+0.001 / 876 base），按 206 OOF 选最佳；6/7 选中 953+0.001，`res_mlp` 选中旧 876。

## 代码路径

- `src/build_features_e.py`：E 的 953 维特征
- `src/train_final_handoff.py`：`--protocol valtest --out-dir results/final_E`
- `tools/build_final_e_handoff.py`：选中打包到 `handoff/base_models/`
- `handoff/base_models/inference.py`：handoff 推理脚本

## 配置路径

- `handoff/base_models/best_config.json`：每模型候选分数与最终选择
- `handoff/base_models/configs.json`、`feature_configs.json`、`manifest.json`
- `results/final_E/adamw/summary.csv`、`muon/summary.csv`

## 权重路径

- `results/final_E/adamw/{model}/fold_{k}_best.pt`：**35** 个
- `results/final_E/muon/{model}/fold_{k}_best.pt`：**35** 个
- `handoff/base_models/weights/{model}/fold_{k}_best.pt`：选中的 **35** 个（与 final_E 选中候选重复）
- 候选合计 **70** 个 `.pt`；选中包 35 个

## 结果

| split | model | protocol | features | optimizer | OOF206 | OOF203 |
|---|---|---|---|---|---|---|
| E | lr | 4+1 | base_pca_stats 953 | adamw | 0.021496 | 0.021450 |
| E | mlp | 4+1 | base_pca_stats 953 | adamw | 0.017847 | 0.017848 |
| E | res_mlp | 4+1 | base 876 | adamw | 0.017998 | 0.017991 |
| E | proj_1dcnn | 4+1 | base_pca_stats 953 | muon | 0.017942 | 0.017868 |
| E | direct_1dcnn | 4+1 | base_pca_stats 953 | muon | 0.019121 | 0.018951 |
| E | clustered_branch_1dcnn | 4+1 | base_pca_stats 953 | adamw | 0.017961 | 0.017919 |
| E | deepinsight_2dcnn | 4+1 | base_pca_stats 953 | adamw | 0.017874 | 0.017833 |

- 7 模型均值 OOF206：E=0.018606
- 最佳单模型：`mlp`（E，0.017847）

结果文件：

- `handoff/base_models/best_config.json`
- `handoff/base_models/summary.csv`、`fold_metrics.csv`、`metrics_*.json`
- `results/final_E/adamw/summary.csv`、`muon/summary.csv`
- `handoff/base_models/predictions/submission_res_mlp.csv`（一个示例提交）

## 复现

```powershell
python src/build_features_e.py
python src/train_final_handoff.py --protocol valtest --out-dir results/final_E
python tools/build_final_e_handoff.py
python handoff/base_models/inference.py
```

## 口径与注意

- 4+1 + E 是双重乐观口径（同折早停 + E 有同药重叠：约 7.6% 记录 / 13.1% 阳性）。
- 当前 `handoff/base_models/` 即本分支选中包；v6/v7 的旧 handoff 在各自分支。

## 目录说明

- `src/`、`tools/`：该版本的代码快照；`data/processed/`、`MoA_CV_v1_seed42(1)/`：分折与标签（原始 `lish-moa/` 需从 Kaggle 下载）。
- `results/`：该版本的配置、权重、metrics/summary；为控制分支体积，`oof.npy` / `test_mean.npy` / 特征缓存未入库，可按代码与配置重建。
- `PROJECT_README.md`：原仓库 README（保留项目总览与历史说明）。

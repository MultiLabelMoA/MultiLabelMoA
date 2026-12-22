# v5 · 补充实验：损失函数 / 折加权 / 辅助融合（3 折角色，876 维）

> 分支：`v5-loss-fusion` · 基于 `99174ef`（muon-optimizer @ 99174ef） · 生成：2026-12-21

## 这个分支做什么

三组补充实验：(a) proj_1dcnn 上 4 种损失 × 3 划分 × 3 种子；(b) 5 折测试预测按 n_fit/n_outer 加权；(c) MLP 显式标签关系融合 + α 校准。

## 代码路径

- `src/train_loss_experiments.py`：损失对照（BCE / label smoothing / class weight / both）
- `tools/fold_weighting.py`：折加权
- `src/aux_fusion.py`、`src/calibrate_aux_alpha.py`：辅助融合与 α 校准
- `tools/plot_loss_experiments.py`

## 配置路径

- `results/aux_fusion/seed42/{split}/mlp/metrics.json`（融合实验）
- `results/loss_experiments/{split}/{loss}/seed{s}/metrics.json`
- `results/fold_weighting/weights.csv`
- `results/feature_configs.json`

## 权重路径

- `results/aux_fusion/seed42/{split}/mlp/fold_{k}_best.pt`：3 划分 × 5 折 = **15** 个
- `loss_experiments` / `fold_weighting` **未保存 `.pt`**（只保存 OOF/metrics/submission）

## 结果

**辅助融合（mlp，seed 42，3 折角色）**

| split | model | fused206 | fused203 | direct206 | indirect206 | legacy_aux206 |
|---|---|---|---|---|---|---|
| drug_group | mlp | 0.022293 | 0.020526 | 0.022779 | 0.032270 | 0.021845 |
| Dplus | mlp | 0.021679 | 0.020743 | 0.022623 | 0.031233 | 0.020959 |
| E | mlp | 0.020054 | 0.019630 | 0.020533 | 0.030589 | 0.018849 |

**损失函数对照（proj_1dcnn，3 seeds 均值，OOF206）**

| loss | drug_group | D+ | E |
|---|---|---|---|
| bce | 0.021459 | 0.021271 | 0.019045 |
| both | 0.066639 | 0.065680 | 0.069366 |
| class_weight | 0.026044 | 0.024670 | 0.022694 |
| label_smoothing | 0.061114 | 0.061253 | 0.060456 |

**折加权**：`results/fold_weighting/summary.csv`（21 行；OOF 不变，只改 test 5 折预测加权）。

结果文件：

- `results/aux_fusion/seed42/oof_losses_21.csv`
- `results/loss_experiments/summary_mean.csv`、`summary.csv`
- `results/fold_weighting/summary.csv`

## 复现

```powershell
python src/train_loss_experiments.py
python tools/fold_weighting.py
python src/aux_fusion.py
```

## 口径与注意

- 损失对照中 BCE 最好；标签平滑/类别加权/both 在该设置下明显更差（见 summary_mean.csv）。
- 折加权只影响测试预测，不改变 OOF（OOF 是各折 outer 预测拼起来的）。
- 辅助融合整体不如旧多任务/预训练，未进入最终 14 格。

## 目录说明

- `src/`、`tools/`：该版本的代码快照；`data/processed/`、`MoA_CV_v1_seed42(1)/`：分折与标签（原始 `lish-moa/` 需从 Kaggle 下载）。
- `results/`：该版本的配置、权重、metrics/summary；为控制分支体积，`oof.npy` / `test_mean.npy` / 特征缓存未入库，可按代码与配置重建。
- `PROJECT_README.md`：原仓库 README（保留项目总览与历史说明）。

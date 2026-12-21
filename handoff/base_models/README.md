# 基模 HANDOFF 交付包（最终版）

本目录是**最终基模 HANDOFF 版本**的预测与配置：7 个 PyTorch 基模在 `folds_drug_group` 三角色五折协议下训练，输入为 **953 维 `base_pca_stats`**，训练损失为 **0.001 标签平滑 BCE**，超参按最终设置复核后选择。完整记录见仓库根目录 `FINAL_HANDOFF.md`。

> 一句话：7 模型平均 206 从 0.023114 降到 0.022366（−0.000747）；两个新 CNN 改善约 0.002；但最优单模型仍是原始 `proj_1dcnn` 0.021268，本版最低是 `res_mlp` 0.021334。

## 1. 文件清单

| 文件 | 形状 / 内容 |
|---|---|
| `oof_{model}.npy` | (21,948, 206)，行序 = `folds_drug_group.csv`；每条样本只来自它自己那轮的 `outer_val` |
| `test_{model}.npy` | (3,982, 206)，行序 = `sample_submission.csv`；5 折等权平均；358 条 `ctl_vehicle` 行已置 0 |
| `oof_stack.npy` | (7, 21,948, 206)，顺序 = `stack_order` |
| `test_stack.npy` | (7, 3,982, 206) |
| `oof_sig_id.npy` / `test_sig_id.npy` / `test_is_trt.npy` | 行序与掩码 |
| `summary.csv` | 7 模型 206/203、fold mean/std、参数量、耗时、相对原始锁定版 Δ |
| `fold_metrics.csv` | 35 行逐折明细（val loss、best epoch、n_fit/n_outer） |
| `configs.json` | 每个模型的 train_config / model_config / 特征 / 平滑 |
| `metrics_{model}.json` | 单模型完整指标 |
| `manifest.json` | 版本、协议、形状、文件大小与 sha256 前 16 位 |
| `README.md` | 本文件 |

`stack_order`：`lr`、`mlp`、`res_mlp`、`proj_1dcnn`、`direct_1dcnn`、`clustered_branch_1dcnn`、`deepinsight_2dcnn`。

## 2. 数据与评估契约（务必先读）

1. **折与角色**：`folds_drug_group.csv` 的 `round_k` 是第 k 轮三角色标签；`fit` 3 折训练、`internal_val` 1 折早停、`outer_val` 1 折只打分。OOF 行序严格等于 `folds_drug_group.csv`。
2. **输入**：`base_pca_stats` 953 维 = g- 772 + c- 100 + cond 4 + PCA 50+15 + 行统计 12；每折标准化/PCA/统计/聚类/DeepInsight 映射都只在当折 `fit` 行上拟合。5 个原有模型顺序为 `[g, c, cond, pca_g, pca_c, stats]`；两个新 CNN 为 `[g, c, pca_g, pca_c, stats, cond]`，额外 81 维拼到分类头。
3. **标签平滑**：训练损失 `y' = y(1−ε) + ε/2`，`ε=0.001`；早停、OOF、测试评估仍用硬标签 206 列 BCE。
4. **指标**：206 列列平均 BCE；203 列是剔除 3 个单药物主导标签后的诊断口径，不能替代官方 206。
5. **OOF 只能用于评估/集成权重**：不能再用它早停、调参或做特征选择；任何再训练都必须重新按 `round_k` 做折内预处理。
6. **测试集**：3,982 行（3,624 `trt_cp` + 358 `ctl_vehicle`）；没有测试标签，不能声称最终版比原始版更准。
7. **不可混比**：E 划分（含 7.6% 记录级同药重叠）、4+1 协议（同折早停、80% 训练数据）、Muon、主动学习（单折 + 轻量 MLP）、63 个多任务 OOF 都是不同口径。
8. **单 seed**：本版为 seed 42；推荐配置的 3 种子 + 嵌套 CV 尚未做。

## 3. 结果速查

| 模型 | 原始锁定 206 | 最终 206 | Δ | 原始 203 | 最终 203 |
|---|---:|---:|---:|---:|---:|
| `res_mlp` | 0.021697 | **0.021334** | −0.000363 | 0.019469 | 0.019443 |
| `proj_1dcnn` | 0.021268 | 0.021372 | +0.000103 | 0.019317 | 0.019365 |
| `deepinsight_2dcnn` | 0.023399 | **0.021404** | −0.001995 | 0.020635 | 0.018979 |
| `clustered_branch_1dcnn` | 0.023606 | **0.021567** | −0.002039 | 0.021279 | 0.019134 |
| `mlp` | 0.022019 | **0.021592** | −0.000427 | 0.019821 | 0.019457 |
| `direct_1dcnn` | 0.023276 | **0.023148** | −0.000128 | 0.020589 | 0.020652 |
| `lr` | 0.026531 | **0.026149** | −0.000382 | 0.024406 | 0.023823 |
| **均值** | **0.023114** | **0.022366** | **−0.000747** | **0.020788** | **0.020122** |

## 4. 使用示例

```python
import numpy as np

models = ["lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn",
          "clustered_branch_1dcnn", "deepinsight_2dcnn"]
oof = np.load("handoff/base_models/oof_stack.npy")     # (7, 21948, 206)
test = np.load("handoff/base_models/test_stack.npy")   # (7, 3982, 206)
oof_sig = np.load("handoff/base_models/oof_sig_id.npy")
test_sig = np.load("handoff/base_models/test_sig_id.npy")
is_trt = np.load("handoff/base_models/test_is_trt.npy")

# 例：等权集成
p_oof = oof.mean(axis=0)
p_test = test.mean(axis=0)
```

提交时按 `test_sig_id.npy` 与 `sample_submission.csv` 对齐；`test_*.npy` 的 `ctl_vehicle` 行已是 0。

## 5. 复现

```bash
python src/train_final_handoff.py --models all --config-set final --smoothing 0.001 \
    --out-dir results/final_handoff --handoff-dir handoff/base_models
```

配置复核与 2×2 分解见 `FINAL_HANDOFF.md` 第 3、5 节。

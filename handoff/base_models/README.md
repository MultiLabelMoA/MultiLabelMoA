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
| `manifest.json` | 版本、协议、形状、文件大小与 sha256 前 16 位（含权重与 transformers） |
| `README.md` | 本文件 |
| `weights/<model>/fold_{0..4}_best.pt` | **35 个模型权重**（7 模型 × 5 折）；checkpoint 内含 `state_dict`、`model_config`、`train_config`、`feature_config`、`smoothing` |
| `transformers/fold_{0..4}_transformers.pkl` | 每折 fit-only 的 `StandardScaler` / PCA / 行统计标准化器，用于从原始特征重建 953 维 |
| `feature_configs.json` | 953 维 `base_pca_stats` 的列定义（来自 `src/build_features.py`） |
| `best_config.json` | **最终配置方案**：每模型选 baseline 还是 HPO best、对应 206/203、train_config / model_config、权重路径 |
| `inference.py` | 从权重 + 特征缓存复现测试预测的脚本（已验证与 `test_*.npy` 逐元素一致） |
| `predictions/` | `inference.py` 的输出（本地生成；`test_stack.npy`、`submission_res_mlp.csv`） |

`stack_order`：`lr`、`mlp`、`res_mlp`、`proj_1dcnn`、`direct_1dcnn`、`clustered_branch_1dcnn`、`deepinsight_2dcnn`。

> **入库说明**：权重（约 172.5 MB，35 个 `.pt`）与 transformers（约 11.9 MB，5 个 `.pkl`）**已提交进代码仓**；`oof_*.npy` / `test_*.npy` / `*_stack.npy` 等约 300 MB 预测数组在本地保留并 gitignore，可用 `inference.py`（测试）或 `src/train_final_handoff.py`（训练/ OOF）重建。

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

## 5. 权重与推理

`weights/<model>/fold_{0..4}_best.pt` 是最终 7 个基模的 35 个 checkpoint；每个 checkpoint 自带 `model_config`、`train_config`、`feature_config`、`smoothing`，可直接重建模型并 `load_state_dict`。`transformers/` 是每折 fit-only 的特征变换器，配合 `feature_configs.json` 可从原始 `train_features.csv` / `test_features.csv` 重建 953 维输入（先运行 `python src/build_features.py` 生成 `results/features/`）。

**一键复现测试预测**（已验证 7 个模型与 `test_<model>.npy` 的最大绝对差为 0）：

```bash
# 先确保 results/features/round_{k}_test.npz 存在（否则 python src/build_features.py）
python handoff/base_models/inference.py \
    --submission handoff/base_models/predictions/submission_res_mlp.csv
```

输出：`predictions/test_<model>.npy`、`predictions/test_stack.npy`、`predictions/verification.json`，以及 `--submission` 指定的提交 CSV（默认用 `res_mlp`，可用 `--submission-model` 换模型）。

## 6. 复现训练与配置复核

```bash
python src/train_final_handoff.py --models all --config-set final --smoothing 0.001 \
    --out-dir results/final_handoff --handoff-dir handoff/base_models
```

配置复核与 2×2 分解见 `FINAL_HANDOFF.md` 第 3、5 节；`best_config.json` 记录了每模型最终选择与 baseline/HPO 对照数字。

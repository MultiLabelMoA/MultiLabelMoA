# MoA 整夜实验流水线 · 验收报告

- 生成时间: 2026-12-15 06:01:10
- 结果目录: `E:\Desktop\大三上\ML\MultiLabelsMoA\results`
- 全局随机种子: `SEED = 42`
- 评估指标: 处理组 206 个评分标签上的列平均二元交叉熵 (Log Loss, 越低越好)
- 计算设备: NVIDIA GeForce RTX 4070 Laptop GPU (torch 2.11.0+cu128)

## 1. 主模型与结构对照 (folds_drug_group, base 特征)

| 模型 | 参数量 | 五折 outer | OOF Log Loss | 单折平均耗时(s) | 最优超参 |
|---|---|---|---|---|---|
| proj_1dcnn | 1,001,166 | 0.021269 ± 0.001982 | 0.021268 | 7.105549 | {"lr": 0.001, "dropout": 0.2, "proj_channels": 64, "proj_length": 16} |
| res_mlp | 5,322,958 | 0.021697 ± 0.001985 | 0.021697 | 4.924781 | {"lr": 0.0005, "dropout": 0.2, "hidden": 1024} |
| mlp | 1,084,622 | 0.022019 ± 0.002039 | 0.022019 | 5.506802 | {"lr": 0.001, "dropout": 0.2, "hidden": 512} |
| direct_1dcnn | 62,286 | 0.023276 ± 0.002545 | 0.023276 | 71.822357 | {"lr": 0.001, "dropout": 0.3} |
| lr | 180,662 | 0.026513 ± 0.004612 | 0.026531 | 6.513632 | {"lr": 0.01, "weight_decay": 0.01} |
| base_rate | 0 | 0.028985 ± 0.009768 | 0.028984 | 0.000000 | {} |

**最优模型**: `proj_1dcnn` (OOF Log Loss = 0.021268)。

参照: `base_rate` 常数基线 (直接用 fit 集的标签阳性率预测) OOF = 0.028984; 最优模型相对该基线降低 26.6%。

### 1.1 超参搜索结果

| 模型 | 最优参数 | internal Log Loss (5 折均值) |
|---|---|---|
| mlp | {"lr": 0.001, "dropout": 0.2, "hidden": 512} | 0.021156 |
| proj_1dcnn | {"lr": 0.001, "dropout": 0.2, "proj_channels": 64, "proj_length": 16} | 0.021358 |
| res_mlp | {"lr": 0.0005, "dropout": 0.2, "hidden": 1024} | 0.020739 |

## 2. 特征组合消融 (普通 mlp)

| 特征配置 | 维度 | 五折 outer (均值±标准差) | OOF Log Loss | Δ vs base |
|---|---|---|---|---|
| base_pca_stats | 953 | 0.021369 ± 0.001864 | 0.021368 | -0.000650 |
| base_stats | 888 | 0.021451 ± 0.001902 | 0.021451 | -0.000568 |
| base_pca | 941 | 0.021584 ± 0.001987 | 0.021583 | -0.000435 |
| only_c | 104 | 0.021745 ± 0.002365 | 0.021745 | -0.000274 |
| only_g | 776 | 0.021961 ± 0.002162 | 0.021961 | -0.000058 |
| base | 876 | 0.022019 ± 0.002039 | 0.022019 | 0.000000 |

最佳配置 `base_pca_stats`: OOF = 0.021368 (Δ vs base = -0.000650)。

## 3. 分折策略与多任务辅助标签

### 3.1 药物分组 vs 随机分折

| 划分 | 五折 outer (均值±标准差) | OOF Log Loss | Δ vs drug_group |
|---|---|---|---|
| drug_group | 0.022019 ± 0.002039 | 0.022019 | 0.000000 |
| random | 0.017483 ± 0.000256 | 0.017483 | -0.004536 |

随机分折的 OOF 比药物分组低 -0.004536。随机分折会让同一药物的记录同时出现在 训练与验证集中，该差距应理解为**药物身份泄漏**带来的乐观偏差，而不是更强的泛化能力。

### 3.2 单任务 vs 多任务辅助标签

| 任务设置 | 输出维度 | 五折 outer (均值±标准差) | OOF Log Loss | Δ vs 单任务 |
|---|---|---|---|---|
| 仅 206 评分标签 | 206 | 0.022019 ± 0.002039 | 0.022019 | 0.000000 |
| 206 评分 + 402 非评分 | 608 | 0.021845 ± 0.002262 | 0.021845 | -0.000174 |

## 4. 主动学习模拟 (round_0, 考场 = outer_val)

| 策略 | 20% 预算 | 30% 预算 | 50% 预算 | 节点数 | 重复种子 |
|---|---|---|---|---|---|
| random | 0.028784 ± 0.000614 | 0.028219 ± 0.000878 | 0.027042 ± 0.000700 | 13 | 3 |
| uncertainty | 0.029929 ± 0.000298 | 0.028524 ± 0.000856 | 0.026886 ± 0.000334 | 13 | 3 |
| diversity | 0.026178 ± 0.000363 | 0.025665 ± 0.000235 | 0.025552 ± 0.000094 | 13 | 3 |

50% 预算下最优策略为 `diversity` (平均 Log Loss = 0.025552); 最差为 `random` (0.027042)。

## 5. 产物清单与完整性检查

| 文件 | 类型 | 大小 | 详情 | 状态 |
|---|---|---|---|---|
| `feature_configs.json` | .json | 273 kB |  | OK |
| `features/round_0_test.npz` | .npz | 15376 kB | 8 个数组 | OK |
| `features/round_0_trt.npz` | .npz | 84721 kB | 7 个数组 | OK |
| `features/round_1_test.npz` | .npz | 15376 kB | 8 个数组 | OK |
| `features/round_1_trt.npz` | .npz | 84721 kB | 7 个数组 | OK |
| `features/round_2_test.npz` | .npz | 15376 kB | 8 个数组 | OK |
| `features/round_2_trt.npz` | .npz | 84721 kB | 7 个数组 | OK |
| `features/round_3_test.npz` | .npz | 15376 kB | 8 个数组 | OK |
| `features/round_3_trt.npz` | .npz | 84721 kB | 7 个数组 | OK |
| `features/round_4_test.npz` | .npz | 15376 kB | 8 个数组 | OK |
| `features/round_4_trt.npz` | .npz | 84721 kB | 7 个数组 | OK |
| `figures/ablation_features.png` | .png | 74 kB | 74 kB | OK |
| `figures/active_learning_curve.png` | .png | 131 kB | 131 kB | OK |
| `figures/pca_explained_variance.png` | .png | 105 kB | 105 kB | OK |
| `figures/training_curves.png` | .png | 184 kB | 184 kB | OK |
| `histories/direct_1dcnn.json` | .json | 16 kB |  | OK |
| `histories/lr.json` | .json | 20 kB |  | OK |
| `histories/mlp.json` | .json | 7 kB |  | OK |
| `histories/proj_1dcnn.json` | .json | 10 kB |  | OK |
| `histories/res_mlp.json` | .json | 4 kB |  | OK |
| `preds/base_rate_oof.npy` | .npy | 18085 kB | shape=(21948, 206) | OK |
| `preds/direct_1dcnn_oof.npy` | .npy | 18085 kB | shape=(21948, 206) | OK |
| `preds/direct_1dcnn_test_fold0.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/direct_1dcnn_test_fold1.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/direct_1dcnn_test_fold2.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/direct_1dcnn_test_fold3.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/direct_1dcnn_test_fold4.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/direct_1dcnn_test_mean.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/lr_oof.npy` | .npy | 18085 kB | shape=(21948, 206) | OK |
| `preds/lr_test_fold0.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/lr_test_fold1.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/lr_test_fold2.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/lr_test_fold3.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/lr_test_fold4.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/lr_test_mean.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/mlp_multitask_oof.npy` | .npy | 18085 kB | shape=(21948, 206) | OK |
| `preds/mlp_multitask_test_mean.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/mlp_oof.npy` | .npy | 18085 kB | shape=(21948, 206) | OK |
| `preds/mlp_random_split_oof.npy` | .npy | 18085 kB | shape=(21948, 206) | OK |
| `preds/mlp_test_fold0.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/mlp_test_fold1.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/mlp_test_fold2.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/mlp_test_fold3.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/mlp_test_fold4.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/mlp_test_mean.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/proj_1dcnn_oof.npy` | .npy | 18085 kB | shape=(21948, 206) | OK |
| `preds/proj_1dcnn_test_fold0.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/proj_1dcnn_test_fold1.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/proj_1dcnn_test_fold2.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/proj_1dcnn_test_fold3.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/proj_1dcnn_test_fold4.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/proj_1dcnn_test_mean.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/res_mlp_oof.npy` | .npy | 18085 kB | shape=(21948, 206) | OK |
| `preds/res_mlp_test_fold0.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/res_mlp_test_fold1.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/res_mlp_test_fold2.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/res_mlp_test_fold3.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/res_mlp_test_fold4.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `preds/res_mlp_test_mean.npy` | .npy | 3281 kB | shape=(3982, 206) | OK |
| `stage_status.json` | .json | 1 kB |  | OK |
| `tables/ablation_features.csv` | .csv | 1 kB | 6 行 | OK |
| `tables/ablation_multitask.csv` | .csv | 0 kB | 2 行 | OK |
| `tables/ablation_splits.csv` | .csv | 0 kB | 2 行 | OK |
| `tables/active_learning_curve.csv` | .csv | 6 kB | 117 行 | OK |
| `tables/hparam_tuning.csv` | .csv | 8 kB | 62 行 | OK |
| `tables/main_models_comparison.csv` | .csv | 2 kB | 6 行 | OK |
| `tables/pca_variance_table.csv` | .csv | 53 kB | 772 行 | OK |
| `transformers/fold_0_transformers.pkl` | .pkl | 2492 kB | 2.49 MB | OK |
| `transformers/fold_1_transformers.pkl` | .pkl | 2492 kB | 2.49 MB | OK |
| `transformers/fold_2_transformers.pkl` | .pkl | 2492 kB | 2.49 MB | OK |
| `transformers/fold_3_transformers.pkl` | .pkl | 2492 kB | 2.49 MB | OK |
| `transformers/fold_4_transformers.pkl` | .pkl | 2492 kB | 2.49 MB | OK |

共 72 个产物, 异常 0 个。


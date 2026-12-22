# 最终基模 HANDOFF 版本（4+1 + drug_group）

> **2026-12-21 更新**：最终协议改为 **4+1 + drug_group**（4 折训练 / 1 折同时做验证与测试）。本文件描述当前 `handoff/base_models/` 的 4+1 版本；此前的 3 折版本仍保留在 git 历史与标签 `final-handoff-v1-weights` 中。

本版本在 4+1 + `drug_group` 下，对每个模型比较 4 个候选，按 206 列 OOF 选出最佳权重与配置：

1. `adamw_953_sm`：AdamW + 953 维 `base_pca_stats` + 0.001 标签平滑 + final 配置（新训）；
2. `muon_953_sm`：Muon + 953 维 + 0.001 平滑 + final 配置（新训，Muon lr 按模型、wd=0）；
3. `adamw_876`：AdamW + 876 维 `base` + 无平滑 + baseline（既有 `valtest_sweep`）；
4. `muon_876`：Muon + 876 维 + 无平滑 + baseline arch + Muon lr（既有 `muon_sweep/valtest`）。

> **结论先说**：最终选出的 7 个模型全部是 **953 维 + 0.001 平滑**（说明最终特征/平滑配置在 4+1 下也全面优于 876）；优化器按模型选：`res_mlp`/`deepinsight`/`mlp`/`lr` 用 AdamW，`clustered`/`proj_1dcnn`/`direct` 用 Muon。平均 206 = **0.020901**（203 = 0.019765），比 4+1 AdamW 876 的 0.021814 低 **0.000913**。但 4+1 是**乐观口径**（用评分折早停），不能与 3 折主结果直接混比。

---

## 1. 协议与口径

- 划分：`data/processed/folds_drug_group.csv`（严格药物整组五折）。
- 协议：**4+1**——第 k 轮 `fit` = 其余 4 折（80%），`val+test` = 第 k 折；早停、最佳 epoch、最终打分都用这一折；测试预测 5 折等权平均，358 条 `ctl_vehicle` 置 0。
- 特征：每折 fit-only 的 `StandardScaler` / PCA / 行统计 / 聚类 / DeepInsight 映射；953 维 = g 772 + c 100 + cond 4 + PCA 50+15 + 行统计 12。
- 训练损失：`WeightedSmoothedBCE(smoothing=0.001, pos_weight=None)`；早停/OOF/测试用硬标签 206 列 BCE。
- seed 42；7 模型 × 5 折 = 35 个权重。
- **口径警告**：4+1 用评分折早停，OOF 是乐观上界；本包还在同一 OOF 上为每模型选最佳候选，选择本身也偏乐观。它**不能**与 3 折协议主结果、E 划分、3 折 Muon、主动学习、63 多任务 OOF 直接混比。

## 2. 候选与选择

4 个候选的 206 列 OOF（`drug_group`，4+1）：

| 模型 | `adamw_953_sm` | `muon_953_sm` | `adamw_876` | `muon_876` | 选中 |
|---|---:|---:|---:|---:|---|
| `lr` | **0.023559** | 0.025837 | 0.023667 | 0.025809 | `adamw_953_sm` |
| `mlp` | **0.020506** | 0.020567 | 0.020534 | 0.021624 | `adamw_953_sm` |
| `res_mlp` | **0.020097** | 0.022386 | 0.020211 | 0.022543 | `adamw_953_sm` |
| `proj_1dcnn` | 0.020540 | **0.020391** | 0.020790 | 0.020398 | `muon_953_sm` |
| `direct_1dcnn` | 0.022321 | **0.021367** | 0.022249 | 0.021768 | `muon_953_sm` |
| `clustered_branch_1dcnn` | 0.020328 | **0.020287** | 0.023026 | 0.021976 | `muon_953_sm` |
| `deepinsight_2dcnn` | **0.020099** | 0.020233 | 0.022220 | 0.021034 | `adamw_953_sm` |

观察：

- 7/7 模型的最佳候选都是 **953 维 + 0.001 平滑**；`adamw_876` / `muon_876` 没有在任何模型上胜出。
- 优化器：AdamW 4 个（`lr`、`mlp`、`res_mlp`、`deepinsight`），Muon 3 个（`proj_1dcnn`、`direct_1dcnn`、`clustered_branch_1dcnn`）。
- `proj_1dcnn` 上 Muon 953（0.020391）只比 Muon 876（0.020398）低 7e-6，几乎持平；`clustered` 上 Muon 953（0.020287）与 AdamW 953（0.020328）也只差 4.1e-5。

## 3. 最终结果

| 模型 | 优化器 | 特征 | 平滑 | 最终 206 | 最终 203 |
|---|---|---|---:|---:|---:|
| `res_mlp` | AdamW | 953 | 0.001 | **0.020097** | 0.019145 |
| `deepinsight_2dcnn` | AdamW | 953 | 0.001 | **0.020099** | 0.018909 |
| `clustered_branch_1dcnn` | Muon | 953 | 0.001 | **0.020287** | 0.019316 |
| `proj_1dcnn` | Muon | 953 | 0.001 | **0.020391** | 0.018956 |
| `mlp` | AdamW | 953 | 0.001 | **0.020506** | 0.019107 |
| `direct_1dcnn` | Muon | 953 | 0.001 | **0.021367** | 0.020140 |
| `lr` | AdamW | 953 | 0.001 | **0.023559** | 0.022782 |
| **均值** | — | — | — | **0.020901** | **0.019765** |

同协议对比：

| 版本 | 7 模型均值 206 | 均值 203 | 说明 |
|---|---:|---:|---|
| 4+1 AdamW 876（既有 `valtest_sweep`） | 0.021814 | 0.020339 | 基线 4+1 |
| 4+1 AdamW 953+0.001（final 配置） | 0.021064 | 0.019781 | 仅换特征/平滑 |
| **4+1 最终（按模型选 AdamW/Muon）** | **0.020901** | **0.019765** | 本交付包 |
| 3 折最终（953+0.001，历史） | 0.022366 | 0.020122 | 非 4+1，不可混比 |
| 3 折原始（876，无平滑） | 0.023114 | 0.020788 | 主结果口径 |

- 4+1 最终比 4+1 AdamW 876 低 **0.000913**；其中特征/平滑贡献约 0.000750，按模型选优化器再贡献约 0.000163。
- 4+1 最终比 3 折最终低 **0.001465**；这包含“4+1 协议乐观 + 优化器选择”，不能解释为纯模型提升。

## 4. 超参配置

### 4.1 最终配置（953 维 + 0.001 平滑）

| 模型 | 优化器 | lr | wd | epochs / patience | dropout | 结构 |
|---|---|---:|---:|---:|---:|---|
| `lr` | AdamW | 0.03 | 0.01 | 150 / 25 | 0.3（未用） | Linear(953→206) |
| `mlp` | AdamW | 1e-3 | 1e-4 | 80 / 10 | 0.2 | 3 层 × 256，BN+SiLU，head |
| `res_mlp` | AdamW | 5e-4 | 1e-4 | 80 / 10 | 0.2 | 投影 1024 + 2 残差块 + head |
| `proj_1dcnn` | Muon | Muon lr 0.05 / AdamW lr 1e-3 | 0 | 80 / 10 | 0.2 | 投影 64×16 + Conv1d + head |
| `direct_1dcnn` | Muon | Muon lr 0.005 / AdamW lr 1e-3 | 0 | 80 / 10 | 0.1 | 直接 1D-CNN |
| `clustered_branch_1dcnn` | Muon | Muon lr 0.01 / AdamW lr 1e-3 | 0 | 80 / 10 | 0.2 | g/c 双分支 + 81 维拼接 + head |
| `deepinsight_2dcnn` | AdamW | 1e-3 | 1e-4 | 80 / 10 | 0.2 | 32×32，4 层 Conv2d（k=5）+ 81 维拼接 + head |

- 所有模型 `batch_size=512`、`scheduler=plateau`（`ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5)`）、梯度裁剪 5.0；`lr` 用 150/25，其余 80/10。
- Muon：`momentum=0.95`、`nesterov=True`、`ns_steps=5`、`scope=all`、`wd=0`、`adam_lr=1e-3`；Muon lr：`lr` 0.05、`mlp` 0.02、`res_mlp` 0.001、`proj` 0.05、`direct` 0.005、`clustered` 0.01、`deep` 0.02（其中实际选中 Muon 的只有 `proj`/`direct`/`clustered`）。
- `res_mlp` 用 baseline `lr=5e-4`；`clustered` 用 baseline `dropout=0.2`；`deepinsight` 用 HPO `kernel_size=5`；`direct` 用 HPO `dropout=0.1`；`mlp` 用 HPO `hidden=256`；`lr` 用 HPO `lr=0.03`。
- `configs.json` 中 `train_config.label_smoothing` 是 `TrainConfig` 的遗留占位（0.0）；实际平滑以 `smoothing` 字段与 `WeightedSmoothedBCE` 为准。

### 4.2 953 维输入

- 5 个原有模型：`[g, c, cond, pca_g, pca_c, stats]`；
- 两个新 CNN：`[g, c, pca_g, pca_c, stats, cond]`，g/c 走各自分支，额外 81 维（PCA 65 + 统计 12 + 条件 4）拼到分类头。
- `transformers/fold_{0..4}_transformers.pkl`：每折 fit-only 的 `scaler_g`、`scaler_c`、`pca_g`、`pca_c`、`scaler_pca_g`、`scaler_pca_c`、`scaler_stats`、列名与 `fit_mask`。

## 5. HANDOFF 交付包

目录：`handoff/base_models/`。**35 个权重（约 172.5 MiB）与 5 个 transformers（约 11.9 MiB）已入库**；OOF/test 数组约 300 MB 本地保留并 gitignore，可用 `inference.py` / 重训重建。

| 文件 | 内容 |
|---|---|
| `weights/<model>/fold_{0..4}_best.pt` | 35 个最终权重；checkpoint 内含 `state_dict`、`model_config`、`train_config`、`muon`、`smoothing` 等 |
| `transformers/fold_{0..4}_transformers.pkl` | 每折 fit-only 特征变换器 |
| `feature_configs.json` | 953 维列定义、6 组特征配置、PCA 方差曲线 |
| `best_config.json` | 每模型选中候选、4 候选 206/203 分数、超参、权重路径、乐观口径说明 |
| `configs.json` | 每模型实际 `train_config` / `model_config` / `muon` / 特征 / 平滑 |
| `inference.py` | 从权重 + 特征缓存复现测试预测 |
| `oof_<model>.npy` / `test_<model>.npy` | OOF (21,948×206) / 测试 (3,982×206) |
| `oof_stack.npy` / `test_stack.npy` | (7, 21,948, 206) / (7, 3,982, 206) |
| `oof_sig_id.npy` / `test_sig_id.npy` / `test_is_trt.npy` | 行序与掩码 |
| `summary.csv` / `fold_metrics.csv` | 最终选择与逐折明细 |
| `metrics_<model>.json` | 单模型指标 + 4 候选分数 |
| `manifest.json` | 73 个文件的大小与 sha256（35 权重 + 5 transformers + 19 本地数组 + 配置/文档） |
| `README.md` | 交付契约与使用示例 |

**推理验证**：`python handoff/base_models/inference.py` 已通过，7 个模型与 `test_<model>.npy` 最大绝对差为 0；`predictions/submission_res_mlp.csv` 为 3,982×207，行序/列名与 `sample_submission.csv` 一致，358 条 ctl 行全 0。

## 6. 复现

```bash
# 4+1 最终配置（AdamW / Muon）
python src/train_final_handoff.py --protocol valtest --optimizer adamw --models all \
    --config-set final --smoothing 0.001 --out-dir results/final_4plus1/adamw --skip-handoff
python src/train_final_handoff.py --protocol valtest --optimizer muon --models all \
    --config-set final --smoothing 0.001 \
    --muon-lr-map "lr:0.05,mlp:0.02,res_mlp:0.001,proj_1dcnn:0.05,direct_1dcnn:0.005,clustered_branch_1dcnn:0.01,deepinsight_2dcnn:0.02" \
    --adam-lr 0.001 --weight-decay 0 --out-dir results/final_4plus1/muon --skip-handoff

# 选最佳候选并覆盖 handoff 包
python tools/build_final_4plus1_handoff.py

# 从权重复现测试预测
python handoff/base_models/inference.py --submission handoff/base_models/predictions/submission_res_mlp.csv
```

## 7. 边界与注意

1. **乐观口径**：4+1 用评分折早停；OOF 不能当无偏估计，也不能与 3 折主结果混比。
2. **选择偏差**：每模型在 4 个候选中按同一 OOF 选最佳，选择本身也乐观。
3. **单 seed、只训 `drug_group`**：没有多 seed、嵌套 CV、D+/E 验证。
4. **测试无标签**：不能声称 4+1 版比 3 折版在测试集上更准。
5. **历史版本**：3 折 + 953 + 0.001 的版本在标签 `final-handoff-v1-weights`（提交 `a9b49ad`）；本 4+1 版本为 `final-handoff-v2-4plus1`。`final_handoff` 分支的 `handoff/base_models/` 已被本版本覆盖。

# 最终基模 HANDOFF 版本（E + 4+1）

> **2026-12-21 更新（v3）**：最终协议改为 **E 划分 + 4+1**（4 折训练 / 1 折同时做验证与测试）。本文件描述当前 `handoff/base_models/` 的 E + 4+1 版本；此前的 4+1 + drug_group 版本保留在标签 `final-handoff-v2-4plus1`，3 折 + drug_group 版本保留在 `final-handoff-v1-weights`。

本版本在 **E + 4+1** 下，对每个模型比较 4 个候选，按 206 列 OOF 选出最佳权重与配置：

1. `adamw_953_sm`：AdamW + 953 维 `base_pca_stats` + 0.001 标签平滑 + final 配置（新训）；
2. `muon_953_sm`：Muon + 953 维 + 0.001 平滑 + final 配置（新训，Muon lr 按模型、wd=0）；
3. `adamw_876`：AdamW + 876 维 `base` + 无平滑 + baseline（既有 `valtest_sweep/E`）；
4. `muon_876`：Muon + 876 维 + 无平滑 + baseline arch + Muon lr（既有 `muon_sweep/valtest/E`）。

> **双重口径警告**：E 是混合划分（8 个大药物按记录摊到 5 折；记录级 fit 同药重叠 7.60%、训练池 9.67%；阳性级 fit 13.08%、训练池 17.92%；10/206 个标签受影响），4+1 又用评分折早停。因此本包 OOF 是**双重乐观上界**，不能与 `drug_group` / D+ / 3 折主结果直接混比；本包内“每模型选最佳候选”也用了同一份 OOF，选择本身同样偏乐观。

> **结论先说**：最终 7 模型平均 206 = **0.018606**（203 = 0.018552），比 E + 4+1 AdamW 876 的 0.019242 低 **0.000636**；6/7 模型选中 953+0.001，仅 `res_mlp` 选中旧 876（0.017998 比 953 的 0.018009 低 1.1e-5）。优化器：AdamW 5 个（`lr`、`mlp`、`res_mlp`、`clustered`、`deepinsight`），Muon 2 个（`proj`、`direct`）。最低 206 是 `mlp` **0.017847**，其次 `deepinsight` 0.017874、`proj` 0.017942、`clustered` 0.017961、`res` 0.017998。

---

## 1. 协议与 E 划分

- 划分：`MoA_CV_v1_seed42(1)/folds_E.csv`（E 混合划分；折大小 4,400 / 4,333 / 4,354 / 4,424 / 4,437）。
- E 的构造：3,280 个小药物整组落在一折；8 个大药物按记录摊到 5 折。因此 E 折间更平衡，但带来同药重叠：
  - 记录级：fit 7.60%、训练池 9.67%；
  - 阳性级：fit 13.08%（2,204 / 16,844）、训练池 17.92%；
  - 集中在 10/206 个标签，其余 196 个标签泄露为 0。
- 协议：**4+1**——第 k 轮 `fit` = 其余 4 折（80%），`val+test` = 第 k 折；早停、最佳 epoch、最终打分都用这一折；测试预测 5 折等权平均，358 条 `ctl_vehicle` 置 0。
- 特征：`base_pca_stats` 953 维 = g 772 + c 100 + cond 4 + PCA 50+15 + 行统计 12；E 的每折 scaler/PCA/统计/聚类/DeepInsight 映射都在 E 的 4 折 fit 上拟合（`results/features_E`、`results/transformers_E`），**不是**复用 drug_group 的 953 缓存。
- 训练损失：`WeightedSmoothedBCE(smoothing=0.001)`；早停/OOF/测试用硬标签 206 列 BCE。
- seed 42；7 模型 × 5 折 = 35 个权重。

## 2. 候选与选择

4 个候选的 206 列 OOF（E + 4+1）：

| 模型 | `adamw_953_sm` | `muon_953_sm` | `adamw_876` | `muon_876` | 选中 |
|---|---:|---:|---:|---:|---|
| `lr` | **0.021496** | 0.023363 | 0.021544 | 0.023455 | `adamw_953_sm` |
| `mlp` | **0.017847** | 0.018173 | 0.017886 | 0.018828 | `adamw_953_sm` |
| `res_mlp` | 0.018009 | 0.020060 | **0.017998** | 0.020189 | `adamw_876` |
| `proj_1dcnn` | 0.017968 | **0.017942** | 0.017986 | 0.017944 | `muon_953_sm` |
| `direct_1dcnn` | 0.020145 | **0.019121** | 0.020112 | 0.019477 | `muon_953_sm` |
| `clustered_branch_1dcnn` | **0.017961** | 0.018107 | 0.020690 | 0.019533 | `adamw_953_sm` |
| `deepinsight_2dcnn` | **0.017874** | 0.018142 | 0.018476 | 0.018854 | `adamw_953_sm` |

观察：

- **6/7 模型选中 953 + 0.001 平滑**；只有 `res_mlp` 选中旧 876（0.017998 vs 0.018009，差 1.1e-5）。
- 优化器：AdamW 5 个（`lr`、`mlp`、`res_mlp`、`clustered`、`deepinsight`），Muon 2 个（`proj`、`direct`）。
- `proj_1dcnn` 的 Muon 953（0.017942）只比 Muon 876（0.017944）低 2e-6；`clustered` 的 AdamW 953（0.017961）明显好于旧 876 的 0.020690 / 0.019533。

## 3. 最终结果（E + 4+1）

| 模型 | 优化器 | 特征 | 平滑 | 最终 206 | 最终 203 |
|---|---|---|---:|---:|---:|
| `mlp` | AdamW | 953 | 0.001 | **0.017847** | 0.017848 |
| `deepinsight_2dcnn` | AdamW | 953 | 0.001 | **0.017874** | 0.017833 |
| `proj_1dcnn` | Muon | 953 | 0.001 | **0.017942** | 0.017868 |
| `clustered_branch_1dcnn` | AdamW | 953 | 0.001 | **0.017961** | 0.017919 |
| `res_mlp` | AdamW | 876 | 0.000 | **0.017998** | 0.017991 |
| `direct_1dcnn` | Muon | 953 | 0.001 | **0.019121** | 0.018951 |
| `lr` | AdamW | 953 | 0.001 | **0.021496** | 0.021450 |
| **均值** | — | — | — | **0.018606** | **0.018552** |

同口径对比：

| 版本 | 均值 206 | 均值 203 | 说明 |
|---|---:|---:|---|
| E + 3 折（876，无平滑） | 0.020562 | — | 3 折 E，非 4+1 |
| E + 4+1 AdamW 876 | 0.019242 | — | 4+1 基线 |
| E + 4+1 Muon 876 | 0.019754 | — | 4+1 基线 |
| E + 4+1 AdamW 953+0.001 | 0.018757 | 0.018697 | 仅换特征/平滑 |
| E + 4+1 Muon 953+0.001 | 0.019273 | — | Muon 版本 |
| **E + 4+1 最终（按模型选）** | **0.018606** | **0.018552** | 本交付包 |

- E + 4+1 最终比 E + 4+1 AdamW 876 低 **0.000636**（特征/平滑约 0.000485，优化器选择约 0.000151）；比 E + 3 折低 0.001956，但包含 4+1 协议乐观 + 特征/平滑/优化器选择，不能当纯模型提升。

## 4. 超参配置

- 953 + 0.001 的配置与 drug_group 最终版一致：`lr=0.03`（wd=0.01, 150/25）、`mlp hidden=256`、`res_mlp lr=5e-4`、`proj` 64×16、`direct dropout=0.1`、`clustered dropout=0.2`、`deepinsight k=5`；batch 512、plateau、grad clip 5.0。
- Muon（选中 `proj`/`direct`）：`muon_lr` 0.05 / 0.005，`adam_lr=1e-3`、`momentum=0.95`、`nesterov=True`、`ns_steps=5`、`scope=all`、`wd=0`。
- `res_mlp` 选中旧 876 候选：`lr=5e-4`、`hidden=1024`、`dropout=0.2`、无平滑；其余模型用 953 + 0.001。
- `configs.json` 中 `train_config.label_smoothing` 是 `TrainConfig` 的遗留占位；实际平滑以 `smoothing` 字段与 `WeightedSmoothedBCE` 为准。

## 5. HANDOFF 交付包

目录：`handoff/base_models/`。**35 个权重（约 172.5 MiB）与 5 个 E transformers（约 11.9 MiB）已入库**；OOF/test 数组约 300 MB 本地保留并 gitignore，可用 `inference.py` / 重训重建。

| 文件 | 内容 |
|---|---|
| `weights/<model>/fold_{0..4}_best.pt` | 35 个最终权重（7 模型 × 5 折）；checkpoint 内含 `state_dict`、`model_config`、`train_config`、`muon`、`smoothing` 等 |
| `transformers/fold_{0..4}_transformers.pkl` | E 每折 fit-only 的 StandardScaler / PCA / 行统计标准化器 |
| `feature_configs.json` | 6 组特征配置、953 维列定义、PCA 方差曲线 |
| `feature_manifest.json` | E 特征缓存 manifest：每折 fit/val 大小、PCA 方差、协议说明 |
| `best_config.json` | 每模型选中候选、4 候选分数、超参、权重路径、E/4+1 双重乐观口径说明 |
| `configs.json` | 每模型实际 `train_config` / `model_config` / `muon` / 特征 / 平滑 |
| `inference.py` | 从权重 + E 特征缓存复现测试预测（读取 `manifest.json` 的 `features_dir`） |
| `oof_<model>.npy` / `test_<model>.npy` | OOF (21,948×206) / 测试 (3,982×206)；行序分别为 E folds / submission |
| `oof_stack.npy` / `test_stack.npy` | (7, 21,948, 206) / (7, 3,982, 206) |
| `oof_sig_id.npy` / `test_sig_id.npy` / `test_is_trt.npy` | 行序与掩码 |
| `summary.csv` / `fold_metrics.csv` | 最终选择与逐折明细 |
| `metrics_<model>.json` | 单模型指标 + 4 候选分数 |
| `manifest.json` | 75 个文件的大小与 sha256（含 35 权重 + 5 transformers） |
| `README.md` | 交付契约与使用示例 |

**推理验证**：`python handoff/base_models/inference.py` 已通过，7 个模型与 `test_<model>.npy` 最大绝对差为 0；`predictions/submission_res_mlp.csv` 为 3,982×207，行序/列名与 `sample_submission.csv` 一致，358 条 ctl 行全 0。

## 6. 复现

```bash
# 1) 构建 E 的 4+1 fit-only 953 维特征缓存
python src/build_features_e.py

# 2) 训练 E + 4+1 最终配置（AdamW / Muon）
python src/train_final_handoff.py --protocol valtest --optimizer adamw --models all \
    --config-set final --smoothing 0.001 --skip-handoff \
    --folds-file "MoA_CV_v1_seed42(1)/folds_E.csv" --features-dir results/features_E \
    --eval-split E --out-dir results/final_E/adamw
python src/train_final_handoff.py --protocol valtest --optimizer muon --models all \
    --config-set final --smoothing 0.001 --skip-handoff \
    --muon-lr-map "lr:0.05,mlp:0.02,res_mlp:0.001,proj_1dcnn:0.05,direct_1dcnn:0.005,clustered_branch_1dcnn:0.01,deepinsight_2dcnn:0.02" \
    --adam-lr 0.001 --weight-decay 0 \
    --folds-file "MoA_CV_v1_seed42(1)/folds_E.csv" --features-dir results/features_E \
    --eval-split E --out-dir results/final_E/muon

# 3) 选最佳候选并覆盖 handoff 包
python tools/build_final_e_handoff.py

# 4) 从权重复现测试预测
python handoff/base_models/inference.py --submission handoff/base_models/predictions/submission_res_mlp.csv
```

## 7. 边界与注意

1. **E 是混合/有泄露划分**：7.60% 记录级 / 13.08% 阳性级 fit 同药重叠，10/206 标签受影响；不能当纯新药成绩。
2. **4+1 是乐观口径**：用评分折早停；OOF 不能当无偏估计，也不能与 3 折主结果混比。
3. **选择偏差**：每模型在 4 个候选中按同一 OOF 选最佳，选择本身也乐观。
4. **单 seed、只训 E**：没有多 seed、嵌套 CV、drug_group / D+ 的最终配置验证。
5. **测试无标签**：不能声称 E + 4+1 版在测试集上比 drug_group 版更准。
6. **历史版本**：`final-handoff-v1-weights` = 3 折 + drug_group；`final-handoff-v2-4plus1` = 4+1 + drug_group；本 E + 4+1 版本为 `final-handoff-v3-E-4plus1`。`final_handoff` 分支的 `handoff/base_models/` 已被本版本覆盖。

# 基模 HANDOFF 交付包（最终版：4+1 + drug_group）

本目录是 **最终协议 4+1 + drug_group** 下的基模交付包：每个模型在 4 个候选中按 206 列 OOF 选出最佳，权重、OOF、测试预测与配置已覆盖写入。

> **口径警告**：4+1 协议（4 折训练 / 1 折同时做验证与测试）**用评分折早停**，OOF 是乐观上界，不能与 3 折协议的主结果直接混比；本包内“每模型选最佳候选”也用了同一份 OOF，选择本身同样偏乐观。

## 1. 协议与特征

- 协议：`folds_drug_group.csv` 的 4+1 协议——每轮 `fit` 4 折（80%），`val+test` 1 折；早停、最佳 epoch、最终打分都用这一折；测试预测 5 折等权平均，358 条 `ctl_vehicle` 置 0。
- 特征：每模型可能是 `base`（876 维 = g 772 + c 100 + cond 4）或 `base_pca_stats`（953 维 = 上述 + PCA 50+15 + 行统计 12），见 `best_config.json` / `configs.json`。
- 训练损失：`smoothing=0.001` 的 `WeightedSmoothedBCE` 或普通 BCE（0.0）；早停/OOF/测试始终用硬标签 206 列 BCE。
- 每折标准化/PCA/行统计/聚类/DeepInsight 映射只在当折 `fit` 行拟合；`transformers/` 是同一套 fit-only 特征变换器。
- seed 42；7 模型 × 5 折。
- 注：`configs.json` / checkpoint 的 `train_config.label_smoothing` 是 `TrainConfig` 的遗留占位字段；实际平滑以 `smoothing` 字段和 `WeightedSmoothedBCE` 为准。

## 2. 每模型最终选择

| 模型 | 选择候选 | 优化器 | 特征 | 平滑 | 最终 206 | 最终 203 |
|---|---|---|---|---:|---:|---:|
| `res_mlp` | `adamw_953_sm` | adamw | base_pca_stats (953d) | 0.001 | **0.020097** | 0.019145 |
| `deepinsight_2dcnn` | `adamw_953_sm` | adamw | base_pca_stats (953d) | 0.001 | **0.020099** | 0.018909 |
| `clustered_branch_1dcnn` | `muon_953_sm` | muon | base_pca_stats (953d) | 0.001 | **0.020287** | 0.019316 |
| `proj_1dcnn` | `muon_953_sm` | muon | base_pca_stats (953d) | 0.001 | **0.020391** | 0.018956 |
| `mlp` | `adamw_953_sm` | adamw | base_pca_stats (953d) | 0.001 | **0.020506** | 0.019107 |
| `direct_1dcnn` | `muon_953_sm` | muon | base_pca_stats (953d) | 0.001 | **0.021367** | 0.020140 |
| `lr` | `adamw_953_sm` | adamw | base_pca_stats (953d) | 0.001 | **0.023559** | 0.022782 |

候选定义：

| 候选 | 优化器 | 特征 | 平滑 | 配置 |
|---|---|---|---|---|
| `adamw_953_sm` | AdamW | 953 `base_pca_stats` | 0.001 | `final` |
| `muon_953_sm` | Muon | 953 `base_pca_stats` | 0.001 | `final`（Muon lr map；wd=0） |
| `adamw_876` | AdamW | 876 `base` | 0.0 | baseline（既有 `valtest_sweep`） |
| `muon_876` | Muon | 876 `base` | 0.0 | baseline arch + Muon lr（既有 `muon_sweep/valtest`） |

各候选的 206/203 分数在 `best_config.json` 的 `candidate_scores` 与 `summary.csv` 中。

## 3. 文件清单

| 文件 | 内容 |
|---|---|
| `weights/<model>/fold_{0..4}_best.pt` | 35 个最终权重（7 模型 × 5 折）；checkpoint 内含 `state_dict`、`model_config`、`train_config`、`muon`、`smoothing` 等 |
| `transformers/fold_{0..4}_transformers.pkl` | 每折 fit-only 的 StandardScaler / PCA / 行统计标准化器 |
| `feature_configs.json` | 6 组特征配置、953 维列定义、PCA 方差曲线 |
| `best_config.json` | **最终方案**：每模型选中的候选、4 候选分数、超参、权重路径、乐观口径说明 |
| `configs.json` | 每模型实际使用的 `train_config` / `model_config` / `muon` / 特征 / 平滑 |
| `inference.py` | 从权重 + 特征缓存复现测试预测（见第 5 节） |
| `oof_<model>.npy` / `test_<model>.npy` | OOF (21,948×206) / 测试 (3,982×206)；行序分别为 folds / submission；测试 5 折等权、ctl 置 0 |
| `oof_stack.npy` / `test_stack.npy` | (7, 21,948, 206) / (7, 3,982, 206) |
| `oof_sig_id.npy` / `test_sig_id.npy` / `test_is_trt.npy` | 行序与掩码 |
| `summary.csv` | 7 模型最终选择与 206/203、fold 均值/方差、参数量、耗时、来源 |
| `fold_metrics.csv` | 35 行逐折明细（含候选与模型） |
| `metrics_<model>.json` | 单模型完整指标 + 4 候选分数 |
| `manifest.json` | 文件大小与 sha256（含 35 权重 + 5 transformers） |
| `README.md` | 本文件 |

**入库说明**：35 个权重（约 172.5 MiB）与 5 个 transformers（约 11.9 MiB）**已提交**；`oof_*.npy` / `test_*.npy` / `*_stack.npy` 等约 300 MB 预测数组在本地保留并 gitignore，可由 `inference.py` / 重训重建。`predictions/` 为本地推理输出，不进入 manifest。

## 4. 数据与评估契约

1. OOF 行序严格等于 `data/processed/folds_drug_group.csv`；测试行序严格等于 `lish-moa/sample_submission.csv`。
2. OOF 只能用于评估/集成权重；不能再用它早停、调参或做特征选择。
3. 测试预测是 5 折等权平均；无测试标签，不能声称比 3 折版更准。
4. **4+1 是乐观口径**：不可与 3 折协议主结果、E 划分、Muon 3 折、主动学习、63 多任务 OOF 直接混比。
5. 本包是单 seed（42）；每模型选最佳候选也在同一 OOF 上完成，选择偏乐观。

## 5. 推理

```bash
# 需要 results/features/round_{k}_test.npz（由 python src/build_features.py 生成）
python handoff/base_models/inference.py \
    --submission handoff/base_models/predictions/submission_res_mlp.csv
```

`inference.py` 会按 `best_config.json` 的每模型 `feature_config` / `model_config` / `optimizer` 重建模型并加载权重；已验证 7 个模型与 `test_<model>.npy` 最大绝对差为 0。

## 6. 复现

```bash
# 训练 4+1 最终配置（AdamW / Muon）
python src/train_final_handoff.py --protocol valtest --optimizer adamw --models all \
    --config-set final --smoothing 0.001 --out-dir results/final_4plus1/adamw --skip-handoff
python src/train_final_handoff.py --protocol valtest --optimizer muon --models all \
    --config-set final --smoothing 0.001 \
    --muon-lr-map "lr:0.05,mlp:0.02,res_mlp:0.001,proj_1dcnn:0.05,direct_1dcnn:0.005,clustered_branch_1dcnn:0.01,deepinsight_2dcnn:0.02" \
    --adam-lr 0.001 --weight-decay 0 --out-dir results/final_4plus1/muon --skip-handoff

# 选最佳候选并重建 handoff 包
python tools/build_final_4plus1_handoff.py
```

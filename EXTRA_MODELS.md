# 新增可解释卷积模型：clustered_branch_1dcnn 与 deepinsight_2dcnn

两个模型都接入现有的 `data/processed/folds_drug_group.csv` 五折（`fit` / `internal_val` / `outer_val`）与测试集推断流程。**没有修改**现有 LR / MLP / ResMLP / direct_1dcnn / proj_1dcnn 的代码或 `results/preds/`、`results/tables/` 等输出目录。

## 1. 文件与运行命令

新增代码：

- `src/extra_models.py`：两个模型的定义。
- `src/extra_preprocessing.py`：折内标准化、相关性层次聚类排序、DeepInsight 2D 映射、像素聚合矩阵、可视化保存。
- `src/train_extra_conv.py`：训练/评估/测试推断/落盘/对比驱动；复用 `common.train_model`、`common.columnwise_logloss`、`common.TrainConfig`。

新增输出：

- `results/extra_models/clustered_branch_1dcnn/`
- `results/extra_models/deepinsight_2dcnn/`
- `results/extra_models/comparison.csv`
- 快速验证：`results/extra_models_quick/`（round_0，2 epoch）、`results/extra_models_quick_kpca48/`（kpca + 48px 冒烟测试）

运行命令：

```bash
# 1) round_0 快速端到端验证（2 epoch；只验证链路，不作为最终成绩）
python src/train_extra_conv.py --models both --rounds 0 \
    --epochs 2 --patience 1 --out-dir results/extra_models_quick

# 2) 完整 5 折（本文最终结果）
python src/train_extra_conv.py --models both --out-dir results/extra_models

# 可选：只跑某一个模型
python src/train_extra_conv.py --models clustered_branch_1dcnn --out-dir results/extra_models
python src/train_extra_conv.py --models deepinsight_2dcnn --out-dir results/extra_models

# 可选：kpca 嵌入 + 48px 图像
python src/train_extra_conv.py --models deepinsight_2dcnn \
    --embed-method kpca --img-size 48 --out-dir results/extra_models_kpca48
```

## 2. 严格防泄漏约定

- 训练/验证只用 `cp_type == "trt_cp"` 的 21,948 条样本；测试集 358 条 `ctl_vehicle` 最终预测统一置 0。
- 样本对齐全部按 `sig_id`；`sig_id`、`drug_id`、`cp_type` 不进入模型。模型输入只有：
  `[标准化 g- (772), 标准化 c- (100), 条件 one-hot (4)]`。
- 条件输入只保留 `cp_time`（24/48/72）与 `cp_dose`（D2=1）。
- 每一折的标准化、相关系数矩阵、层次聚类排序、PCA、t-SNE/kPCA、最小外接矩形旋转、像素网格映射，**都只在当折 `fit` 行上拟合**，再应用到 `internal_val`、`outer_val` 和 `test_features.csv`。
- `internal_val` 只用于早停/最佳权重选择；`outer_val` 只用于最终 Log Loss。

## 3. 模型 A：`clustered_branch_1dcnn`

### 折内预处理

1. 用当折 `fit` 集分别标准化 g-、c-。
2. 对标准化后的 g-（772 列）和 c-（100 列）分别计算 Pearson 相关矩阵。
3. `dist = clip(1 - |corr|, 0, 2)`，对角线置 0、对称化；`linkage(squareform(dist), method="average")`；`leaves_list` 得到 `g_order`、`c_order`。
4. 每折保存 `g_order_fold{k}.npy`、`c_order_fold{k}.npy`、`cluster_orders_fold{k}.json`；round_0 额外保存重排前后相关矩阵热力图 `figures/cluster_corr_heatmap_round0.png`。

### 网络

- `g_branch`：`(B,1,772)` → Conv1d(32,k=5) + BN + ReLU + Dropout + MaxPool → Conv1d(64) + BN + ReLU + Dropout + MaxPool → Conv1d(128) + BN + ReLU + Dropout → AdaptiveAvgPool1d → 128 维。
- `c_branch`：`(B,1,100)` → Conv1d(16,k=5) + BN + ReLU + Dropout + MaxPool → Conv1d(32,k=5) + BN + ReLU + Dropout → AdaptiveAvgPool1d → 32 维。
- 拼接 `[g_feat(128), c_feat(32), cond(4)]` → Linear(164→256) + BN + ReLU + Dropout → Linear(256→206)。
- 参数量：**150,238**。
- 可配置：`--g-channels`、`--c-channels`、`--kernel-size`、`--dropout`、`--head-hidden`、`--lr`、`--weight-decay`、`--batch-size`、`--epochs`、`--patience`。

## 4. 模型 B：`deepinsight_2dcnn`

### 折内预处理

1. 取当折 `fit` 集标准化后的 872 维 `[g-, c-]`，转置为 `(872, n_fit)`。
2. 对样本维做 PCA（默认 50 维，`--pca-components`），再对 872 个特征做 2D 嵌入：
   - 默认 `--embed-method tsne`，`--tsne-metric cosine`（可选 `euclidean`），`random_state=42`；
   - 可选 `--embed-method kpca`（KernelPCA，cosine kernel）。
3. 用凸包 + 旋转最小外接矩形确定方向，再线性映射到 `(H, W)` 网格（`--img-size`，默认 32，可选 48）。
4. 多个特征落到同一像素时，记录 `pixel_index`；构建聚合矩阵 `agg`（每个特征权重 = 1 / 该像素特征数），成像时取平均。
5. 每折保存：`coords_fold{k}.npy`、`pixel_table_fold{k}.csv`（含 feature_name / feature_type / row / col / pixel_index）、`pixel_agg_fold{k}.npy`、`mapping_meta_fold{k}.json`。
6. 额外保存 round_0 示例图：`figures/feature_map_example_round0.png`（g-/c- 2D 分布）、`figures/sample_image_example_round0.png`（outer_val 样本成像）。

### 高效成像

不缓存全部 4D 图像；模型 forward 中按 batch 用矩阵聚合实时生成图像：

```python
img = torch.matmul(x_feat, self.pixel_agg.t()).view(-1, 1, H, W)
```

`pixel_agg` 作为模型 buffer 随最佳权重一起保存。round_0 的 32×32 映射中，872 个特征落在 477 个像素上，254 个像素有冲突（最多 7 个特征共享一个像素）。

### 网络

- 4 个 `Conv2d(3×3) + BN + ReLU` 块，通道 `(32, 64, 128, 128)`；前 3 个块后接 `MaxPool2d(2)` + `Dropout2d`；末端 `AdaptiveAvgPool2d(1)` → 128 维。
- 拼接 `cond(4)` → Linear(132→256) + BN + ReLU + Dropout → Linear(256→206)。
- 参数量：**328,110**。
- 可配置：`--channels`、`--deep-kernel-size`、`--dropout`、`--head-hidden`、`--img-size`、`--pca-components`、`--embed-method`、`--tsne-metric`、`--perplexity`、`--lr`、`--weight-decay`、`--batch-size`、`--epochs`、`--patience`。

## 5. 结果（drug_group 五折，206 列 OOF Log Loss）

| 模型 | 参数量 | 5 折总耗时 | 预处理 / 训练 / 推理 | OOF 206 | 五折均值 ± 标准差 |
|---|---:|---:|---|---:|---:|
| **clustered_branch_1dcnn** | 150,238 | 84.2 s | 4.7 / 78.2 / 0.7 s | **0.023606** | 0.023606 ± 0.001802 |
| **deepinsight_2dcnn** | 328,110 | 120.2 s | 18.8 / 100.3 / 0.5 s | **0.023399** | 0.023399 ± 0.002690 |

逐折 `outer_val`：

| 模型 | round_0 | round_1 | round_2 | round_3 | round_4 | 最佳 epoch |
|---|---:|---:|---:|---:|---:|---|
| clustered_branch_1dcnn | 0.026872 | 0.022720 | 0.021708 | 0.024093 | 0.022636 | 8, 13, 12, 13, 22 |
| deepinsight_2dcnn | 0.028615 | 0.021992 | 0.020942 | 0.022868 | 0.022580 | 27, 55, 29, 59, 7 |

## 6. 与现有模型对比（同 `folds_drug_group`）

| 模型 | OOF 206 | OOF 203（剔除 3 个单药物主导标签） | 参数量 |
|---|---:|---:|---:|
| `proj_1dcnn`（现有最优） | **0.021268** | **0.019317** | 1,001,166 |
| `res_mlp` | 0.021697 | 0.019469 | 5,322,958 |
| `mlp` | 0.022019 | 0.019821 | 1,084,622 |
| `direct_1dcnn` | 0.023276 | 0.020589 | 62,286 |
| **`deepinsight_2dcnn`** | 0.023399 | 0.020635 | 328,110 |
| **`clustered_branch_1dcnn`** | 0.023606 | 0.021279 | 150,238 |
| `lr` | 0.026531 | 0.024406 | 180,662 |
| `lightgbm` | 0.027475 | 0.020883 | — |
| `base_rate` | 0.028984 | 0.022079 | 0 |

**结论：** 默认轻量配置下，两个新模型都没有超过现有最优单模型 `proj_1dcnn`（0.021268）。`deepinsight_2dcnn` 0.023399，略差于 `direct_1dcnn` 0.023276，但明显好于 `lr`/常数基线；`clustered_branch_1dcnn` 0.023606，介于 `direct_1dcnn` 与 `lr` 之间。两者都远低于 5.3M 参数的 `res_mlp` 的参数量，但可解释性更强：模型 A 的聚类顺序和模型 B 的特征 2D 映射/成像都可直接检查。

可能原因（未做超参搜索）：两个模型都是轻量/默认配置；DeepInsight 的 32×32 映射只有 477 个像素被使用且有 254 个冲突像素；t-SNE 映射是无监督的，未必保留标签判别方向；1D 聚类顺序只利用一阶相关结构。若继续追分，可尝试增大通道/头宽度、`img_size=48`、`--embed-method kpca`、调 `kernel_size`/`dropout`/`lr` 或做多种子集成。

## 7. 输出清单

每个模型目录下：

- `oof.npy`：`(21948, 206)`，对齐 `data/processed/trt_targets_scored.csv` / `folds_drug_group.csv` 行序。
- `test_mean.npy`：`(3982, 206)`，5 折平均，对齐 `sample_submission.csv`；358 条 `ctl_vehicle` 行严格为 0。
- `test_fold_{k}.npy`：每折测试预测（同样对齐 sample_submission，ctl 行置 0）。
- `oof_sig_id.npy`、`test_sig_id.npy`、`test_is_trt.npy`：行序校验。
- `fold_{k}_best.pt`：每折最佳权重（含模型 buffer，如聚类顺序 / 像素聚合矩阵）。
- `history_fold_{k}.json`：train / internal_val 曲线、最佳 epoch。
- `training_curves.png`：训练曲线图。
- `fold_metrics.csv`：逐折 outer/internal、最佳 epoch、预处理/训练/推理耗时、参数量。
- `label_metrics.csv`：逐标签 OOF Log Loss。
- `metrics.json`：总体 OOF、fold mean/std、参数量、总耗时、配置、逐折明细。
- `run_config.json`、`run.log`。
- `preprocessing/cluster/` 或 `preprocessing/deepinsight/`：每折顺序/坐标/像素表/聚合矩阵/映射元数据。
- `figures/`：模型 A 的聚类热力图；模型 B 的特征分布图与样本成像图。

顶层 `results/extra_models/comparison.csv` 并列现有模型与两个新模型的 OOF 对比。

## 8. 验证结果

- round_0 快速验证：两模型均端到端跑通，无 NaN、无维度错误；`test_fold_0.npy` 形状 `(3982,206)`、`ctl_vehicle` 行全 0。
- 完整 5 折：`oof.npy` 形状 `(21948,206)`、每行恰好被覆盖一次；`test_mean.npy` 形状 `(3982,206)`、358 条 ctl 行全 0；`test_sig_id.npy` 与 `sample_submission.csv` 的 `sig_id` 顺序一致；`oof_sig_id.npy` 与 `folds_drug_group.csv` 一致。
- 逐折 outer Log Loss 由 OOF 重算与 `fold_metrics.csv` 一致（差异 < 1e-6）。

> 7 个模型（含本文件两个新模型）在 `drug_group` / `D+` / `E` 三套划分上的 21 个 OOF Log Loss，见 `SPLIT_SWEEP.md` 与 `results/split_sweep/oof_losses_21.csv`。

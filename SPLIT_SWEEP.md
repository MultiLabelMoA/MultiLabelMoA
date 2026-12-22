# 7 模型 × 3 划分：21 个 OOF Log Loss

在原有 `folds_drug_group` 结果基础上，用 `MoA_CV_v1_seed42(1)` 的 **D+** 与 **E** 两套五折，把 7 个模型各再训练一版：

- 7 个模型：`lr`、`mlp`、`res_mlp`、`proj_1dcnn`、`direct_1dcnn`（即需求里的 “cnn”）、`clustered_branch_1dcnn`、`deepinsight_2dcnn`
- 3 个划分：`drug_group`（原项目，已存在）、`Dplus`、`E`
- 共 **7 × 3 = 21 个 OOF Log Loss**（206 列口径）

## 1. 运行命令

```bash
# round_0 快速验证（7 模型 × D+/E，各 2 epoch）
python src/train_split_sweep.py --splits Dplus,E --models all --rounds 0 \
    --epochs-override 2 --patience-override 1 --out-dir results/split_sweep_quick

# 完整 5 折（最终 21 个 OOF）
python src/train_split_sweep.py --splits Dplus,E --models all \
    --out-dir results/split_sweep
```

新增/修改：

- 新增 `src/train_split_sweep.py`：统一驱动 7 个模型在 D+/E 上训练；复用 `common.train_model`、`common.columnwise_logloss`、`common.TrainConfig`、`models.build_model`、`extra_models`、`extra_preprocessing`。
- 修改 `src/extra_preprocessing.py` 的 `load_extra_data(folds_file=None)`：允许传入 `folds_Dplus.csv` / `folds_E.csv`；默认仍读 `folds_drug_group.csv`。
- 新增输出 `results/split_sweep/`。
- **没有修改**现有 5 个模型的代码，也没有改写 `results/preds/`、`results/extra_models/` 等原有输出。

## 2. 21 个 OOF Log Loss（206 列，越低越好）

| 模型 | `drug_group` | `D+` | `E` |
|---|---:|---:|---:|
| `lr` | 0.026531 | 0.026163 | 0.023809 |
| `mlp` | 0.022019 | 0.021330 | 0.019010 |
| `res_mlp` | 0.021697 | 0.020758 | 0.018799 |
| `proj_1dcnn` | 0.021268 | 0.021236 | 0.019016 |
| `direct_1dcnn`（cnn） | 0.023276 | 0.023046 | 0.021269 |
| `clustered_branch_1dcnn` | 0.023606 | 0.023614 | 0.021627 |
| `deepinsight_2dcnn` | 0.023399 | 0.022495 | 0.020404 |

## 3. 203 列诊断口径（剔除 3 个单药物主导标签）

| 模型 | `drug_group` | `D+` | `E` |
|---|---:|---:|---:|
| `lr` | 0.024406 | 0.024830 | 0.023448 |
| `mlp` | 0.019821 | 0.020340 | 0.018625 |
| `res_mlp` | 0.019469 | 0.019762 | 0.018376 |
| `proj_1dcnn` | 0.019317 | 0.019422 | 0.018433 |
| `direct_1dcnn`（cnn） | 0.020589 | 0.020983 | 0.020293 |
| `clustered_branch_1dcnn` | 0.021279 | 0.021496 | 0.020730 |
| `deepinsight_2dcnn` | 0.020635 | 0.020899 | 0.019744 |

## 4. 读表注意

### 4.1 跨划分比较不能只看数字

- `drug_group`、`D+` 都是**严格药物整组**（外验同药重叠 0）；`E` 是混合划分，外验中约 7.6% 记录（按 fit；按训练池 9.7%）、13.1% 阳性（按 fit；按训练池 17.9%）来自训练中见过的 8 个大药物（且集中在 10 个标签）。
- `E` 的折间平衡更好：D/D+ 把 8 个大药物整组放在一折，`proteasome_inhibitor` / `nfkb_inhibitor` / `hmgcr_inhibitor` 的阳性集中在某一折；E 把它们摊到 5 折，每折都有约 144 / 167 / 56 个阳性，所以折损失更可比、OOF 明显更低。
- 因此 **E 的 OOF 低，不等于模型在新药物上更强**：其中一部分来自折间平衡，一部分来自同药记录重叠。新药物外推应看 `D+`（或原 `drug_group`）；E 作为“折间平衡 + 少量同药”的敏感性口径。

### 4.2 同一划分内的排序

- `drug_group`：`proj_1dcnn` 0.021268 < `res_mlp` 0.021697 < `mlp` 0.022019 < `direct_1dcnn` 0.023276 < `deepinsight_2dcnn` 0.023399 < `clustered_branch_1dcnn` 0.023606 < `lr` 0.026531
- `D+`：`res_mlp` 0.020758 < `proj_1dcnn` 0.021236 < `mlp` 0.021330 < `deepinsight_2dcnn` 0.022495 < `direct_1dcnn` 0.023046 < `clustered_branch_1dcnn` 0.023614 < `lr` 0.026163
- `E`：`res_mlp` 0.018799 < `mlp` 0.019010 < `proj_1dcnn` 0.019016 < `deepinsight_2dcnn` 0.020404 < `direct_1dcnn` 0.021269 < `clustered_branch_1dcnn` 0.021627 < `lr` 0.023809

### 4.3 新模型表现

- `deepinsight_2dcnn` 在三个划分上都优于 `clustered_branch_1dcnn`。
- 相对 `direct_1dcnn`：`deepinsight_2dcnn` 在 D+（0.022495 vs 0.023046）和 E（0.020404 vs 0.021269）更好，在 `drug_group` 略差（0.023399 vs 0.023276）。
- 两个新模型都还没有超过 `proj_1dcnn` / `res_mlp` / `mlp`；它们的价值主要是可解释性（聚类顺序、DeepInsight 2D 映射）和较轻的参数量。

## 5. 实验设置

- 固定 `folds_drug_group.csv` / `folds_Dplus.csv` / `folds_E.csv`；每折使用 `fit` 训练、`internal_val` 早停、`outer_val` 只打分。
- 现有 5 个模型沿用 `results/tables/main_models_comparison.csv` 锁定的超参：
  - `lr`：lr=1e-2，weight_decay=1e-2，epochs=150，patience=25
  - `mlp`：lr=1e-3，dropout=0.2，hidden=512，epochs=80，patience=10
  - `res_mlp`：lr=5e-4，dropout=0.2，hidden=1024，epochs=80，patience=10
  - `proj_1dcnn`：lr=1e-3，dropout=0.2，proj_channels=64，proj_length=16，epochs=80，patience=10
  - `direct_1dcnn`：lr=1e-3，dropout=0.3，epochs=80，patience=10
  - 全部 batch_size=512，scheduler=plateau；除 `lr` 外 weight_decay=1e-4。
- 两个新模型沿用 `EXTRA_MODELS.md` 的默认轻量配置（`clustered_branch_1dcnn`：g/c 分支 32/64/128 + 16/32，k=5，head=256；`deepinsight_2dcnn`：32×32，t-SNE cosine，PCA 50，4 个 Conv2d 块 32/64/128/128，head=256）。
- 每折标准化、聚类顺序、PCA、t-SNE、像素映射都只在当折 `fit` 上拟合；D+/E 没有复用 `drug_group` 的预处理缓存。
- 测试集推断仍对齐 `sample_submission.csv`，358 条 `ctl_vehicle` 行置 0。

## 6. 输出与校验

- `results/split_sweep/oof_losses_21.csv`：21 行长表（`model, display_name, split, oof_logloss_206, oof_logloss_203_excl_dominant, n_params, total_seconds, source`）
- `results/split_sweep/oof_losses_pivot_206.csv`：7 行 × 3 列的 206 列矩阵
- `results/split_sweep/oof_losses_pivot_203.csv`：203 列诊断矩阵
- `results/split_sweep/{Dplus,E}/{model}/`：`oof.npy`、`test_mean.npy`、`test_fold_{k}.npy`、`fold_{k}_best.pt`、`history_fold_{k}.json`、`fold_metrics.csv`、`metrics.json`、`training_curves.png` 等
- 新模型另有 `preprocessing/` 和 `figures/`；现有 5 个模型在 D+/E 上没有额外预处理缓存（只用 fold-wise StandardScaler）。

校验结果：21 行唯一 `(model, split)`；所有 D+/E 的 `oof.npy` 形状 `(21948,206)`、`test_mean.npy` 形状 `(3982,206)`、无 NaN/inf；`test_mean` 的 358 条 ctl 行全 0；`test_sig_id.npy` 与 `sample_submission.csv` 一致；`oof_sig_id.npy` 与评分表顺序一致；逐折 outer Log Loss 由 OOF 重算与 `fold_metrics.csv` 一致。

> **替代协议对照**：另有一版“4 折训练 / 1 折同时做验证与测试”的 21 个 OOF（105 次训练，约 36 分钟），见 `VALTEST_PROTOCOL.md` 与 `results/valtest_sweep/`。新协议 21/21 更低（平均 206 −0.001161），但早停使用评分折、训练数据 80%，属乐观口径，不能替代本文件的三角色主协议。

# 超参搜索：7 个模型再试一轮

在原有锁定配置（`results/split_sweep/` 的 21 个单任务 OOF）之上，对 7 个模型各做一轮小范围、目标明确的超参搜索，并在严格新药口径 `D+` 和混合口径 `E` 上验证调参结果是否可迁移。

## 1. 实验协议

- 调参集：`folds_drug_group` 五折；每折 `fit` 训练、`internal_val` 早停、`outer_val` 只打分。
- 每个模型 6–12 个配置，共 **68 个配置 × 5 折 = 340 次训练**；调参耗时约 **107.0 分钟**（GPU 计算）。
- 配置 0 是原有锁定配置（新模型为默认配置），用于核对协议没有漂移。
- 选出的 best 配置再在 `D+` / `E` 上各跑 5 折（7 模型 × 2 划分 × 5 折 = 70 次训练，约 **36.7 分钟**），检查是否只在 `drug_group` 上过拟合。
- 指标：206 列列平均 BCE（官方口径）；203 列（剔除 3 个单药物主导标签）作诊断。
- 现有 5 模型使用 base 876 维特征；两个新模型使用各自的折内预处理（聚类重排 / DeepInsight 映射）。
- 所有新输出在 `results/hpo/`，没有修改原有 `results/preds/`、`results/extra_models/`、`results/split_sweep/`、`results/aux_sweep/`。

## 2. 搜索空间

| 模型 | 配置数 | 搜索维度 |
|---|---:|---|
| `lr` | 7 | `lr` ∈ {3e-3, 1e-2, 3e-2}；`weight_decay` ∈ {1e-3, 1e-2, 1e-1} |
| `mlp` | 11 | `hidden` 256/512/1024；`dropout` 0.1/0.2/0.3；`lr` 3e-4/1e-3/3e-3；`weight_decay` 1e-5/1e-4/1e-3；`n_layers` 2/3/4 |
| `res_mlp` | 10 | `hidden` 512/1024；`dropout` 0.1/0.2/0.3；`lr` 1e-4/5e-4/1e-3；`weight_decay` 1e-5/1e-4/1e-3 |
| `proj_1dcnn` | 10 | `proj_channels` 32/64/128；`proj_length` 8/16/32；`dropout` 0.1/0.2/0.3；`lr` 3e-4/1e-3/3e-3；`weight_decay` 1e-3 |
| `direct_1dcnn` | 6 | `lr` 3e-4/1e-3/3e-3；`dropout` 0.1/0.3/0.5；`weight_decay` 1e-3 |
| `clustered_branch_1dcnn` | 12 | `lr` 3e-4/1e-3/3e-3；`dropout` 0.1/0.2/0.3；`head_hidden` 128/256/512；`kernel_size` 3/5/7；`g_channels`/`c_channels` 小/默认/大；`weight_decay` 1e-3 |
| `deepinsight_2dcnn` | 12 | `lr` 3e-4/1e-3/3e-3；`dropout` 0.1/0.2/0.3；`head_hidden` 128/256/512；`kernel_size` 3/5；`pca_components` 30/50/80；`perplexity` 20/30；`img_size` 32/48 |

**为什么调这些参数**：

- `lr`：线性模型只有优化/正则强度可调；原配置 `lr=1e-2, wd=1e-2`，检查学习率和 L2 是否还有余量。
- `mlp`：原 `hidden=512`、3 层、1.08M 参数；检查容量是否过大，dropout/层数/lr/wd 能否压住过拟合。
- `res_mlp`：残差块对学习率敏感；原 `hidden=1024`、5.3M 参数、最佳 epoch 只有 7–9，检查更低 lr、更小 hidden、更强 dropout 是否更稳。
- `proj_1dcnn`：投影通道/长度决定 1D 序列表示能力；检查更大/更小投影、dropout、lr、wd 是否能超过原 64×16。
- `direct_1dcnn`：结构固定（无投影层），只能调优化/正则；原 `dropout=0.3`，检查更弱/更强 dropout 是否能让它学得更好。
- `clustered_branch_1dcnn`：双分支 CNN 的容量、感受野和融合头都可能影响；检查 dropout/lr、head 宽度、卷积核、分支通道和 wd。
- `deepinsight_2dcnn`：2D-CNN 同时受图像映射（PCA/perplexity/尺寸）和卷积核/头/正则影响；检查 `kernel=5`、不同 PCA、perplexity 和 48×48 图像。

## 3. 每个模型：baseline vs best（drug_group）+ D+/E 验证

| 模型 | 配置数 | baseline 206 | best 206 | Δ 206 | best 配置 | D+ 206 | Δ D+ | E 206 | Δ E | 结论 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `lr` | 7 | 0.026531 | **0.026053** | −0.000477 | `lr=3e-2` | 0.025569 | −0.000594 | 0.022669 | −0.001140 | 推荐采用 |
| `mlp` | 11 | 0.022019 | **0.021651** | −0.000368 | `hidden=256` | 0.020880 | −0.000450 | 0.018952 | −0.000058 | 推荐采用 |
| `res_mlp` | 10 | 0.021697 | 0.021586 | −0.000111 | `lr=1e-4` | 0.020802 | **+0.000044** | 0.018977 | **+0.000178** | 不稳健，保留 baseline |
| `proj_1dcnn` | 10 | 0.021268 | 0.021268 | 0.000000 | baseline | 0.021236 | 0.000000 | 0.019016 | 0.000000 | 原配置已最好，保留 |
| `direct_1dcnn` | 6 | 0.023276 | **0.023105** | −0.000171 | `dropout=0.1` | 0.022567 | −0.000479 | 0.021011 | −0.000258 | 206 一致改善；203 略混合，边际推荐 |
| `clustered_branch_1dcnn` | 12 | 0.023606 | **0.023098** | −0.000507 | `dropout=0.1` | 0.022616 | −0.000998 | 0.020914 | −0.000713 | 推荐采用 |
| `deepinsight_2dcnn` | 12 | 0.023076* | **0.022402** | −0.000675* | `kernel_size=5` | 0.021750 | −0.000745 | 0.019938 | −0.000466 | 推荐采用（见下方映射随机性说明） |

\* `deepinsight_2dcnn` 的原始锁定结果 0.023399；本次调参复现的 baseline 为 0.023076（Δ −0.000323），原因见第 6 节。与本次 baseline 比，best 改善 0.000675；与原始结果比改善 0.000997。

## 4. 推荐配置

| 模型 | 推荐配置 | 说明 |
|---|---|---|
| `lr` | `lr=3e-2, weight_decay=1e-2, epochs=150, patience=25` | drug_group / D+ / E 一致改善 |
| `mlp` | `hidden=256, lr=1e-3, dropout=0.2, n_layers=3, weight_decay=1e-4` | 参数量从 1.08M 降到 0.41M，仍更好 |
| `res_mlp` | 保留 baseline：`lr=5e-4, hidden=1024, dropout=0.2` | 调参收益未迁移到 D+/E |
| `proj_1dcnn` | 保留 baseline：`lr=1e-3, dropout=0.2, proj_channels=64, proj_length=16` | 10 个配置中 baseline 仍最好 |
| `direct_1dcnn` | `dropout=0.1`（其余同 baseline） | 206 列一致改善；203 列 drug_group 略差，边际推荐 |
| `clustered_branch_1dcnn` | `dropout=0.1`（其余同 baseline） | 三个划分都明显改善 |
| `deepinsight_2dcnn` | `kernel_size=5`（其余同 baseline） | 三个划分都改善；注意映射随机性 |

## 5. 推荐配置的 21 个 OOF（206 列）

| 模型 | `drug_group` | `D+` | `E` |
|---|---:|---:|---:|
| `lr`（tuned） | 0.026053 | 0.025569 | 0.022669 |
| `mlp`（tuned） | 0.021651 | 0.020880 | 0.018952 |
| `res_mlp`（baseline） | 0.021697 | 0.020758 | 0.018799 |
| `proj_1dcnn`（baseline） | **0.021268** | 0.021236 | 0.019016 |
| `direct_1dcnn`（tuned） | 0.023105 | 0.022567 | 0.021011 |
| `clustered_branch_1dcnn`（tuned） | 0.023098 | 0.022616 | 0.020914 |
| `deepinsight_2dcnn`（tuned） | 0.022402 | 0.021750 | 0.019938 |

- 完整 best-of-N 21 OOF 在 `results/hpo/oof_losses_best_21.csv`（其中 `res_mlp` 用 `res_04_lr1e4`，未采用）。
- 推荐配置 21 OOF 在 `results/hpo/oof_losses_recommended_21.csv`；上表即该文件。
- 相对原锁定配置，推荐配置在 21 个 cell 中改善 **15 个**、持平 **6 个**（`res_mlp` 3 个 + `proj_1dcnn` 3 个）、变差 **0 个**。这是推荐配置（`res_mlp` / `proj_1dcnn` 保留 baseline）的结果；若看 best-of-N（`res_mlp` 用 `res_04_lr1e4`），res 的 D+/E 会变差。**不要只看 best-of-N 的数字，要看 D+/E 是否同向。**

## 6. 需要说清楚的坑

### 6.1 best-of-N 的选择偏差

每个模型试了 6–12 个配置，再从 `drug_group` 挑最低的 OOF；这个“最好”本身带有选择偏差，不能当作无偏估计。D+/E 是独立划分上的迁移检查，但调参仍是在 `drug_group` 上做的；严格做法应做嵌套 CV（外层折选参、内层折评估），本轮没有做。因此：

- `lr`、`mlp`、`clustered_branch_1dcnn`、`deepinsight_2dcnn` 的改善在 D+/E 上同向，可信度较高；
- `res_mlp` 的改善没有迁移，**保留 baseline**；
- `proj_1dcnn` 没有改善；
- `direct_1dcnn` 的 206 列改善同向，但 203 列在 drug_group 上略差，属于边际改善。

### 6.2 `deepinsight_2dcnn` 的 t-SNE/PCA 随机性

本次调参复现 baseline 时得到 0.023076，而原有 `results/extra_models/deepinsight_2dcnn` 是 0.023399，差 −0.000323。检查发现：

- round_0 的 `pixel_agg` 完全一致；
- round_1–4 的 `pixel_agg` 有少量像素差异（约 1,700 个非零项，最大差 1.0）。

原因是 PCA(randomized) + t-SNE 在固定 `random_state` 下仍可能因 BLAS/线程调度产生细微差异，进而改变像素映射。**因此 `deepinsight_2dcnn` 的调参增益里，<0.0003 的部分应视为噪声**；`kernel_size=5` 相对本次 baseline 改善 0.000675、相对原始结果改善 0.000997，且 D+/E 同向改善约 0.0005–0.0007，方向较可信，但仍应重复 2–3 个 seed 再确认。

### 6.3 指标口径

- 206 列是官方口径；203 列只作诊断。
- `res_mlp` 的 `lr=1e-4` 在 206 列上 drug_group 略好，但 203 列 drug_group 变差 +0.000163、D+ 变差 +0.000044、E 变差 +0.000178；因此不推荐。
- `direct_1dcnn` 的 `dropout=0.1` 在 206 列上三个划分都改善，但 203 列 drug_group 变差 +0.000102；如果只看 203 诊断，边际改善不成立。

## 7. 输出与复现

### 7.1 代码

- `src/tune_models.py`：7 模型超参搜索；`--models`、`--config-limit`、`--rounds`、`--seed`。
- `src/verify_tuned.py`：把每个模型 `best/config.json` 在 `D+` / `E` 上重跑验证。
- `tools/summarize_hpo.py`：汇总 `summary.csv`、best/recommended 21 OOF、baseline vs tuned 对比。

### 7.2 命令

```bash
# 快速验证（1 个配置、1 折、2 epoch）
python src/tune_models.py --models lr,clustered_branch_1dcnn,deepinsight_2dcnn \
    --config-limit 1 --rounds 0 --epochs-override 2 --patience-override 1 \
    --out-dir results/hpo_quick

# 完整调参（建议拆成两个进程：direct_1dcnn 单独，其余 6 个一起）
python src/tune_models.py --models direct_1dcnn --out-dir results/hpo
python src/tune_models.py --models lr,mlp,res_mlp,proj_1dcnn,clustered_branch_1dcnn,deepinsight_2dcnn --out-dir results/hpo

# D+/E 验证（可拆成两个进程）
python src/verify_tuned.py --splits Dplus --models all --hpo-dir results/hpo
python src/verify_tuned.py --splits E --models all --hpo-dir results/hpo

# 汇总
python tools/summarize_hpo.py
```

### 7.3 文件

- `results/hpo/<model>/tuning_results.csv`：每个配置的 OOF/203、fold 均值/标准差、参数量、耗时。
- `results/hpo/<model>/best/`：best 配置的 `oof.npy`、`test_mean.npy`、`test_fold_*.npy`、`metrics.json`、`config.json`、`fold_metrics.csv`、预处理产物。
- `results/hpo/verify/{Dplus,E}/<model>/`：best 配置在 D+/E 上的 OOF/测试预测/指标。
- `results/hpo/summary.csv`：baseline vs best + D+/E 验证汇总。
- `results/hpo/oof_losses_best_21.csv`、`oof_losses_recommended_21.csv`、`baseline_vs_tuned_21.csv` 及对应 pivot。
- `results/hpo_quick/`：冒烟测试输出。

## 8. 结论

1. **有改善，但幅度很小**：调参后单模型最优仍是 `proj_1dcnn` 0.021268；`mlp` 降到 0.021651，`res_mlp` 保留 baseline 0.021697，`deepinsight_2dcnn` 降到 0.022402，`clustered_branch_1dcnn` 降到 0.023098。
2. **推荐采用**：`lr`（`lr=3e-2`）、`mlp`（`hidden=256`）、`clustered_branch_1dcnn`（`dropout=0.1`）、`deepinsight_2dcnn`（`kernel_size=5`）；`direct_1dcnn`（`dropout=0.1`）可作边际候选。
3. **不推荐**：`res_mlp` 的 `lr=1e-4`（D+/E 变差，保留 baseline）；`proj_1dcnn` 维持 baseline。
4. **不要过度解读**：这是小范围搜索 + 单次 5 折 + best-of-N；没有嵌套 CV，也没有多 seed 重复。下一步若继续，应固定推荐配置做 3 个种子、D+/E 与多任务版本，再决定是否替换主结果。

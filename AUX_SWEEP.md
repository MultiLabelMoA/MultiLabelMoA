# 辅助标签多任务实验：7 模型 × 3 划分 × 3 种子

## 1. 目标

把 402 个非评分辅助标签接入全部 7 个模型，在 3 套划分上训练，并改变随机种子做重复实验：

- 7 个模型：`lr`、`mlp`、`res_mlp`、`proj_1dcnn`、`direct_1dcnn`（cnn）、`clustered_branch_1dcnn`、`deepinsight_2dcnn`
- 3 套划分：`drug_group`、`D+`、`E`
- 3 个种子：42、43、44
- 每版 7 × 3 = 21 个 OOF；seed 42 共 21 个，seed 43/44 共 42 个，合计 63 个 OOF

> 注意：数据里是 **402** 个非评分辅助标签（206 评分 + 402 非评分 = 608 维输出），不是 406。

## 2. 多任务接入方式

- 训练目标：`y_all = concat([y_scored(206), y_aux(402)], axis=1)`，共 608 列。
- 模型输出层改为 608 维 logits；训练损失为全部 608 列的 `BCEWithLogitsLoss`。
- 早停、最佳权重选择、OOF 与测试预测仍然只看前 206 列（官方指标）：
  - `common.train_model(..., n_eval_cols=206)`
  - `out_prob = sigmoid(logits[:, :206])`
- 所有折内预处理仍只在当折 `fit` 行上拟合；`internal_val` 只用于早停，`outer_val` 只用于打分。
- 现有 5 个模型沿用原锁定超参；两个新模型沿用 `EXTRA_MODELS.md` 的默认配置。
- 因为输出头从 206 维变成 608 维，`n_params` 会比单任务版本略大（例如 `lr` 180,662 → 533,216；`mlp` 1,084,622 → 1,290,848）。

## 3. 运行命令

```bash
# 冒烟测试（seed 42，3 个划分，round_0，2 epoch）
python src/train_aux_sweep.py --seeds 42 --splits drug_group,Dplus,E --models all \
    --rounds 0 --epochs-override 2 --patience-override 1 \
    --out-dir results/aux_sweep_quick

# 完整 3 个种子（可并行跑 seed42/43/44 三个进程，每个 --seeds 单一种子）
python src/train_aux_sweep.py --seeds 42 --splits drug_group,Dplus,E --models all --out-dir results/aux_sweep
python src/train_aux_sweep.py --seeds 43 --splits drug_group,Dplus,E --models all --out-dir results/aux_sweep
python src/train_aux_sweep.py --seeds 44 --splits drug_group,Dplus,E --models all --out-dir results/aux_sweep

# 三个种子都完成后，汇总 63/42/21 个 OOF
python src/train_aux_sweep.py --seeds 42,43,44 --splits drug_group,Dplus,E --models all \
    --summary-only --out-dir results/aux_sweep
```

新增代码：

- `src/train_aux_sweep.py`：多任务训练与汇总驱动。
- `src/extra_preprocessing.py`：`load_extra_data()` 现在同时返回 `y_aux`；`train_aux_sweep.py` 使用它。
- 没有修改现有 5 个模型代码或原有输出目录。

## 4. 输出

- `results/aux_sweep/seed{42,43,44}/`：每个种子下 3 个划分 × 7 个模型的 `oof.npy`、`test_mean.npy`、`fold_{k}_best.pt`、`history_fold_{k}.json`、`fold_metrics.csv`、`metrics.json`、`training_curves.png` 等。
- `results/aux_sweep/seed{seed}/oof_losses_21.csv` 与 `oof_losses_pivot_206.csv`：每版 21 个 OOF。
- `results/aux_sweep/oof_losses_63.csv`：3 个种子全部 63 个 OOF。
- `results/aux_sweep/oof_losses_42_seeds43_44.csv`：seed 43/44 的 42 个 OOF。
- `results/aux_sweep/oof_losses_21_seed42.csv`：seed 42 的 21 个 OOF。
- `results/aux_sweep/oof_losses_pivot_206_seed{42,43,44}.csv`：每个种子的 7×3 矩阵。
- `results/aux_sweep/oof_losses_pivot_206_all_seeds.csv`：7 模型 ×（3 划分 × 3 种子）宽表。
- `results/aux_sweep/oof_losses_pivot_206_mean.csv` / `_std.csv`：跨种子均值/标准差。
- `results/aux_sweep/aux_vs_single_seed42.csv`：seed 42 下多任务 vs 单任务的差值（负值 = 多任务更好）。

## 5. 结果

### 5.1 seed 42：21 个 OOF（206 列）

| 模型 | `drug_group` | `D+` | `E` |
|---|---:|---:|---:|
| `lr` | 0.026571 | 0.026557 | 0.023770 |
| `mlp` | 0.021845 | 0.020959 | 0.018849 |
| `res_mlp` | 0.021959 | 0.020828 | 0.018787 |
| `proj_1dcnn` | 0.021320 | 0.021217 | 0.018914 |
| `direct_1dcnn`（cnn） | 0.023273 | 0.023282 | 0.021535 |
| `clustered_branch_1dcnn` | 0.023319 | 0.023129 | 0.021337 |
| `deepinsight_2dcnn` | 0.023394 | 0.023235 | 0.021386 |

### 5.2 seed 43：21 个 OOF（206 列）

| 模型 | `drug_group` | `D+` | `E` |
|---|---:|---:|---:|
| `lr` | 0.026493 | 0.026320 | 0.023255 |
| `mlp` | 0.021781 | 0.021493 | 0.018997 |
| `res_mlp` | 0.021867 | 0.020994 | 0.018867 |
| `proj_1dcnn` | 0.021494 | 0.021148 | 0.018811 |
| `direct_1dcnn`（cnn） | 0.023347 | 0.023092 | 0.021674 |
| `clustered_branch_1dcnn` | 0.023297 | 0.023471 | 0.021359 |
| `deepinsight_2dcnn` | 0.023407 | 0.023139 | 0.021441 |

### 5.3 seed 44：21 个 OOF（206 列）

| 模型 | `drug_group` | `D+` | `E` |
|---|---:|---:|---:|
| `lr` | 0.026226 | 0.026122 | 0.023366 |
| `mlp` | 0.021884 | 0.021305 | 0.018976 |
| `res_mlp` | 0.021658 | 0.021120 | 0.018909 |
| `proj_1dcnn` | 0.021143 | 0.021123 | 0.018666 |
| `direct_1dcnn`（cnn） | 0.023289 | 0.023253 | 0.021344 |
| `clustered_branch_1dcnn` | 0.023468 | 0.023439 | 0.021352 |
| `deepinsight_2dcnn` | 0.023114 | 0.023129 | 0.021677 |

> seed 43/44 合计 **42 个 OOF**；加上 seed 42 的 21 个，共 **63 个 OOF**。全部 63 个见 `results/aux_sweep/oof_losses_63.csv`。

### 5.4 三个种子的均值 ± 标准差（206 列）

| 模型 | `drug_group` | `D+` | `E` |
|---|---:|---:|---:|
| `lr` | 0.026430 ± 0.000181 | 0.026333 ± 0.000218 | 0.023464 ± 0.000271 |
| `mlp` | 0.021837 ± 0.000052 | 0.021252 ± 0.000271 | 0.018941 ± 0.000080 |
| `res_mlp` | 0.021828 ± 0.000154 | 0.020981 ± 0.000146 | 0.018854 ± 0.000062 |
| `proj_1dcnn` | 0.021319 ± 0.000176 | 0.021163 ± 0.000049 | 0.018797 ± 0.000125 |
| `direct_1dcnn`（cnn） | 0.023303 ± 0.000039 | 0.023209 ± 0.000102 | 0.021518 ± 0.000166 |
| `clustered_branch_1dcnn` | 0.023361 ± 0.000093 | 0.023346 ± 0.000189 | 0.021349 ± 0.000011 |
| `deepinsight_2dcnn` | 0.023305 ± 0.000166 | 0.023168 ± 0.000059 | 0.021502 ± 0.000155 |

### 5.5 辅助标签 vs 单任务（仅 seed 42 可直接对比）

21 个 `(model, split)` 对比中：**12 个辅助标签更好、9 个更差**；平均差值 `aux - single` = **+0.000052**（中位数 −0.000006），整体基本打平、略偏负。

| 模型 | 平均 Δ（aux − single，3 个划分） | 结论 |
|---|---:|---|
| `clustered_branch_1dcnn` | **−0.000354** | 3 个划分都更好 |
| `mlp` | **−0.000235** | 3 个划分都更好 |
| `proj_1dcnn` | −0.000023 | 基本持平 |
| `res_mlp` | +0.000107 | 略差 |
| `lr` | +0.000132 | 略差 |
| `direct_1dcnn` | +0.000167 | 略差 |
| `deepinsight_2dcnn` | **+0.000572** | D+ / E 明显更差 |

按划分看平均 Δ：`drug_group` −0.000016、`D+` +0.000081、`E` +0.000092。结论：**402 个辅助标签没有带来稳定整体增益**；`clustered_branch_1dcnn` 和 `mlp` 在 seed 42 上稳定受益，`deepinsight_2dcnn` 反而变差，其余模型基本在噪声范围内。

### 5.6 计算耗时

63 次 5 折训练合计约 **16,783 秒（279.7 分钟）** 的 GPU 计算；实际并行 3 个种子时墙钟约 2 小时（三个进程共享一张 RTX 4070 Laptop，`direct_1dcnn` 是主要瓶颈）。各 seed 的计算时间：seed 42 约 6,232 s、seed 43 约 5,299 s、seed 44 约 5,253 s。

### 5.7 参数数量变化（单任务 → 多任务 608 输出）

| 模型 | 单任务 206 输出 | 多任务 608 输出 |
|---|---:|---:|
| `lr` | 180,662 | 533,216 |
| `mlp` | 1,084,622 | 1,290,848 |
| `res_mlp` | 5,322,958 | 5,735,008 |
| `proj_1dcnn` | 1,001,166 | 1,053,024 |
| `direct_1dcnn` | 62,286 | 114,144 |
| `clustered_branch_1dcnn` | 150,238 | 253,552 |
| `deepinsight_2dcnn` | 328,110 | 431,424 |

## 6. 校验

- 63 个 run 全部有 `oof.npy`（21948×206）、`test_mean.npy`（3982×206）、`metrics.json`、`fold_metrics.csv`、每折权重与训练曲线。
- 所有 `oof.npy` / `test_mean.npy` 无 NaN/inf；`test_mean` 的 358 条 `ctl_vehicle` 行全 0；`test_sig_id.npy` 与 `sample_submission.csv` 一致；`oof_sig_id.npy` 与对应划分的 `sig_id` 顺序一致。
- 每折 `outer_val` 由 OOF 重算与 `fold_metrics.csv` 一致（差异 < 1e-6）；每个 `metrics.json` 记录 `task=multitask`、`n_outputs=608`、`aux_labels=402`。
- 汇总表：`oof_losses_63.csv` 63 行唯一 `(seed, model, split)`；`oof_losses_42_seeds43_44.csv` 42 行；`oof_losses_21_seed42.csv` 21 行。

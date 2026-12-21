# 最终基模 HANDOFF 版本：最佳参数 + 953 维输入 + 0.001 标签平滑

本文件记录“最后一版基模 HANDOFF 版本”的配置、结果、对照与交付方式。三个要素：

1. **所有模型用最好的参数**：HPO best/recommended，并在最终设置下做 baseline vs HPO 复核后选定；
2. **用消融实验里最好的输入维度**：`base_pca_stats`，**953 维**（g- 772 + c- 100 + cond 4 + PCA 50+15 + 行统计 12）；
3. **0.001 标签平滑**：训练损失用 `y' = y(1−ε) + ε/2`，`ε = 0.001`；早停、OOF、测试评估仍用**硬标签 206 列 BCE**。

协议：`folds_drug_group` 的原始三角色五折（fit 3 折 / `internal_val` 1 折早停 / `outer_val` 1 折打分），seed 42。最终 7 模型 × 5 折 = **35 次训练，约 11.5 分钟**；另有配置/特征/平滑校验 85 次（约 24 分钟，含被最终选择替换的 HPO-best 首轮 35 次）。

> 结论先说：最终版平均 206 从 **0.023114 → 0.022366**（−0.000747），203 从 0.020788 → 0.020122（−0.000666）；两个新 CNN 提升最大（`clustered` −0.002039、`deepinsight` −0.001995）。但**最优单模型仍是原始 `proj_1dcnn` 0.021268**；最终版里 `proj_1dcnn` 为 0.021372（+0.000104），最终版最低是 `res_mlp` 0.021334。

---

## 1. 最终配置

### 1.1 超参选择

先在 953 维 + 0.001 平滑的最终设置下，对每个模型做 baseline vs HPO best 的 5 折复核，再按 206 列 OOF 选择（`results/final_handoff/config_check.csv`）：

| 模型 | baseline 206 | HPO best 206 | 最终选择 | 最终 206 | 最终 203 | 说明 |
|---|---:|---:|---|---:|---:|---|
| `lr` | 0.026681 | **0.026149** | HPO：`lr=3e-2` | **0.026149** | 0.023823 | 调参收益保持 |
| `mlp` | **0.021570** | 0.021592 | HPO：`hidden=256` | 0.021592 | **0.019457** | 206 差 2.2e-5（噪声内），203 明显更好，保留 HPO |
| `res_mlp` | **0.021334** | 0.021524 | baseline：`lr=5e-4` | **0.021334** | 0.019443 | HPO `lr=1e-4` 在最终设置下反而更差 |
| `proj_1dcnn` | 0.021372 | 0.021372 | baseline | 0.021372 | 0.019365 | 10 个配置中 baseline 仍最好 |
| `direct_1dcnn` | 0.023184 | **0.023148** | HPO：`dropout=0.1` | **0.023148** | 0.020652 | 206 略好，203 略差 |
| `clustered_branch_1dcnn` | **0.021567** | 0.021645 | baseline：`dropout=0.2` | **0.021567** | 0.019134 | 最终设置下 baseline 更好 |
| `deepinsight_2dcnn` | 0.021474 | **0.021404** | HPO：`kernel_size=5` | **0.021404** | 0.018979 | 206 更好，203 基本持平 |

其余锁定超参：`batch=512`、`scheduler=plateau`、`weight_decay=1e-4`（`lr` 为 1e-2）、`epochs=80/patience=10`（`lr` 为 150/25）；`proj_1dcnn` 投影 64×16；`direct_1dcnn` dropout 0.1；`clustered` g/c 分支 32/64/128 + 16/32、k=5、head=256；`deepinsight` 32×32、t-SNE cosine、PCA 50、4 个 Conv2d 块 32/64/128/128、k=5、head=256。

**重要发现**：HPO 参数是在 876 维 `base`、无平滑时选的；换到 953 维 + 0.001 平滑后，`res_mlp` 和 `clustered` 的 HPO best 不再最好，baseline 反而更优；`lr`/`mlp`/`direct`/`deepinsight` 仍保持 HPO 选择。这说明“最佳参数”依赖输入与损失设置，不能无条件迁移。

### 1.2 953 维输入

来自特征消融（`results/tables/ablation_features.csv`，普通 MLP）：`base_pca_stats` **0.021368**，比 `base` 876 维的 0.022019 低 **0.000650**，是 6 组中最好。

- 5 个原有模型输入顺序：`[g, c, cond, pca_g, pca_c, stats]` = 772 + 100 + 4 + 50 + 15 + 12 = 953。
- 两个专用 CNN 输入顺序：`[g, c, pca_g, pca_c, stats, cond]`，其中 g/c 走各自分支（聚类重排 / DeepInsight 成像），其余 **81 维**（PCA 65 + 统计 12 + 条件 4）拼到分类头（`n_cond=81`）。
- 所有折内标准化、PCA、行统计、聚类顺序、DeepInsight 映射都**只在当折 fit 行上拟合**；直接复用 `results/features/round_{k}_*.npz` 缓存，已核对与 `folds_drug_group.csv`、`sample_submission.csv` 行序一致。

### 1.3 0.001 标签平滑

- 训练损失：`WeightedSmoothedBCE(pos_weight=None, smoothing=0.001)`；正例目标 0.9995、负例 0.0005。
- 早停、最佳 epoch、OOF、测试预测：仍用硬标签 206 列 BCE；与 `proj_1dcnn` 的损失对照（ε=0.1 时 OOF 恶化到 0.061）不同，0.001 是极轻的平滑，不会把阴性概率整体推高。

---

## 2. 最终结果（drug_group，3 折协议，seed 42）

| 模型 | 原始锁定 206 | 最终 206 | Δ 206 | 原始 203 | 最终 203 | Δ 203 |
|---|---:|---:|---:|---:|---:|---:|
| `res_mlp` | 0.021697 | **0.021334** | −0.000363 | 0.019469 | 0.019443 | −0.000026 |
| `proj_1dcnn` | 0.021268 | 0.021372 | +0.000103 | 0.019317 | 0.019365 | +0.000048 |
| `deepinsight_2dcnn` | 0.023399 | **0.021404** | −0.001995 | 0.020635 | 0.018979 | −0.001655 |
| `clustered_branch_1dcnn` | 0.023606 | **0.021567** | −0.002039 | 0.021279 | 0.019134 | −0.002146 |
| `mlp` | 0.022019 | **0.021592** | −0.000427 | 0.019821 | 0.019457 | −0.000364 |
| `direct_1dcnn` | 0.023276 | **0.023148** | −0.000128 | 0.020589 | 0.020652 | +0.000063 |
| `lr` | 0.026531 | **0.026149** | −0.000382 | 0.024406 | 0.023823 | −0.000583 |
| **均值** | **0.023114** | **0.022366** | **−0.000747** | **0.020788** | **0.020122** | **−0.000666** |

- 7 个模型中 6 个 206 改善；唯一变差的是 `proj_1dcnn`（+0.000103），原因是 953 维对 `proj_1dcnn` 略有伤害（见第 3 节）。
- 最终版最低 206 是 `res_mlp` **0.021334**；`proj_1dcnn` 0.021372、`deepinsight` 0.021404、`clustered` 0.021567、`mlp` 0.021592。
- **最优单模型仍是原始 `proj_1dcnn` 0.021268**（原始 876 维、无平滑）。最终版没有超过它，但把 7 模型平均拉低了 0.00075，并显著提升了两个新 CNN。
- 203 列：`clustered` 0.019134、`deepinsight` 0.018979、`proj` 0.019365、`res` 0.019443、`mlp` 0.019457、`direct` 0.020652、`lr` 0.023823。

---

## 3. 特征 vs 平滑：2×2 分解

对 `proj_1dcnn` 和 `mlp` 各跑 4 个角（另外两个角复用已有结果），OOF 206：

| 模型 | base 876, ε=0 | base 876, ε=0.001 | 953, ε=0 | 953, ε=0.001 |
|---|---:|---:|---:|---:|
| `proj_1dcnn` | **0.021268** | 0.021312 | 0.021489 | 0.021372 |
| `mlp` | 0.022019 | 0.021723 | 0.021692 | **0.021592** |

- `proj_1dcnn`：953 维单独用更差（0.021489 vs 0.021268），0.001 平滑单独用也略差（0.021312）；两者合用 0.021372。**953 维不是对每个模型都更好**，它的收益主要来自 MLP / 两个新 CNN。
- `mlp`：953 维（−0.000327）和 0.001 平滑（−0.000296）都单独改善，合用 −0.000427，近似可加。
- 因此最终版是“按用户指定的三要素统一训练”的版本，不是“每个模型各自最优特征”的版本；若允许按模型选特征，`proj_1dcnn` 应保留 876 维（0.021268）。

完整数据：`results/final_handoff/effect_decomposition.csv`。

---

## 4. HANDOFF 交付包

目录：`handoff/base_models/`。**权重（35 个 `.pt`，约 172.5 MB）与特征变换器（5 个 `.pkl`，约 11.9 MB）已提交进代码仓**；`oof_*.npy` / `test_*.npy` / `*_stack.npy` 等约 300 MB 预测数组在本地保留并 gitignore，可用 `inference.py`（测试预测）或 `src/train_final_handoff.py`（训练/OOF）重建。

| 文件 | 形状 / 内容 |
|---|---|
| `weights/<model>/fold_{0..4}_best.pt` | **35 个最终权重**（7 模型 × 5 折）；checkpoint 内含 `state_dict`、`model_config`、`train_config`、`feature_config`、`smoothing` |
| `transformers/fold_{0..4}_transformers.pkl` | 每折 fit-only 的 StandardScaler / PCA / 行统计标准化器 |
| `feature_configs.json` | 953 维 `base_pca_stats` 的列定义 |
| `best_config.json` | 最终配置方案：每模型选 baseline 还是 HPO best、baseline/HPO/最终 206/203、train_config / model_config、权重路径 |
| `inference.py` | 从权重 + 特征缓存复现测试预测（已验证 7 个模型与 `test_*.npy` 最大绝对差为 0） |
| `oof_{model}.npy` | (21,948, 206)，行序 = `folds_drug_group.csv`，每条样本只来自它自己那轮的 `outer_val` |
| `test_{model}.npy` | (3,982, 206)，行序 = `sample_submission.csv`，5 折等权平均，358 条 `ctl_vehicle` 行已置 0 |
| `oof_stack.npy` | (7, 21,948, 206)，顺序 = `manifest.json` 的 `stack_order` |
| `test_stack.npy` | (7, 3,982, 206) |
| `oof_sig_id.npy` / `test_sig_id.npy` / `test_is_trt.npy` | 行序与掩码 |
| `summary.csv` | 7 模型 206/203、fold mean/std、参数量、耗时、相对原始锁定版 Δ |
| `fold_metrics.csv` | 35 行逐折明细（val loss、best epoch、n_fit/outer） |
| `configs.json` | 每个模型的 train_config / model_config / 特征 / 平滑 |
| `metrics_{model}.json` | 单模型完整指标 |
| `manifest.json` | 版本、协议、形状、文件大小与 sha256 前 16 位（递归含 weights/transformers） |
| `README.md` | 交付契约、权重说明与使用示例 |
| `predictions/` | `inference.py` 输出（本地；`test_stack.npy`、`submission_res_mlp.csv`） |

**契约**：

1. OOF 行序严格等于 `data/processed/folds_drug_group.csv`；测试行序严格等于 `lish-moa/sample_submission.csv`。
2. OOF 只能用于**评估/集成权重拟合**，不能再用于早停、调参或特征选择；任何再训练都应按 `round_k` 角色重新做折内预处理。
3. 测试预测是 5 折等权平均；没有测试标签，不能声称最终版比原始版更准。
4. 与 E 划分、4+1 协议、Muon、主动学习、多任务 63 OOF **不能直接混比**；它们口径不同。
5. 本版本是单 seed（42）；推荐配置的 3 种子 + 嵌套 CV 仍未做。

**使用示例**：

```python
import numpy as np
models = ["lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn",
          "clustered_branch_1dcnn", "deepinsight_2dcnn"]
oof = np.load("handoff/base_models/oof_stack.npy")     # (7, 21948, 206)
test = np.load("handoff/base_models/test_stack.npy")   # (7, 3982, 206)
# 例如按 OOF 选权重做集成；测试集 ctl 行已为 0
```

---

## 5. 复现

```bash
# 最终版（7 模型，953 维，smoothing=0.001，按最终配置）
python src/train_final_handoff.py --models all --config-set final --smoothing 0.001 \
    --out-dir results/final_handoff --handoff-dir handoff/base_models

# 配置复核（baseline vs HPO）
python src/train_final_handoff.py --models lr,mlp,direct_1dcnn,clustered_branch_1dcnn,deepinsight_2dcnn \
    --config-set baseline --smoothing 0.001 --out-dir results/final_handoff_baseline_check --skip-handoff
python src/train_final_handoff.py --models res_mlp --config-set recommended --smoothing 0.001 \
    --out-dir results/final_handoff_res_base --skip-handoff

# 2×2 特征/平滑分解
python tools/check_final_effects.py

# 只重算汇总与 handoff（不重训；会复制权重/transformers、写 best_config 与 manifest）
python src/train_final_handoff.py --models all --summarize-only \
    --out-dir results/final_handoff --handoff-dir handoff/base_models

# 从已保存权重复现测试预测（验证与 test_*.npy 逐元素一致）
python handoff/base_models/inference.py \
    --submission handoff/base_models/predictions/submission_res_mlp.csv
```

---

## 6. 输出清单

- `results/final_handoff/<model>/`：`oof.npy`、`test_mean.npy`、`test_fold_*.npy`、`fold_metrics.csv`、`metrics.json`、`label_metrics.csv`、`history_fold_*.json`、`fold_*_best.pt`、`training_curves.png`、`run.log`
- `results/final_handoff/summary.csv`、`final_vs_base.csv`、`config_check.csv`、`effect_decomposition.csv`、`pivot_206.csv`、`pivot_203.csv`
- `results/final_handoff_baseline_check/`、`results/final_handoff_res_base/`：baseline vs HPO 复核
- `handoff/base_models/`：最终交付包（数组在本地；文档/配置/manifest 入库）
- `src/train_final_handoff.py`、`tools/check_final_effects.py`

---

## 7. 结论与边界

1. **最终版完成了“最佳参数 + 953 维 + 0.001 平滑”的统一训练**，7 模型平均 206 改善 0.00075，两个新 CNN 各改善约 0.002；`res_mlp` 成为最终版最低（0.021334）。
2. **但没有超过原始最优单模型** `proj_1dcnn` 0.021268；`proj_1dcnn` 在 953 维下反而略差（+0.000103），说明“最好的输入维度”是模型相关的。
3. **HPO 参数不能无条件迁移**：最终设置下 `res_mlp`/`clustered` 回到 baseline 更好；其余保留 HPO。这是本版最值得记录的发现。
4. **0.001 平滑是轻微正则**：对 `mlp` 有 −0.00030 的帮助，对 `proj` 略差（+0.00004）；远小于 ε=0.1 的伤害（0.061 量级）。
5. 仍需：单模型多 seed、嵌套 CV、按模型选特征、与 LightGBM/其他族集成、最终版在 D+/E 上的验证（本轮只训了 `drug_group`）。

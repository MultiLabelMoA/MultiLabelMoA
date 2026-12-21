# Kaggle MoA 多标签机制预测：从防泄漏划分到五模型对比与主动学习

> 实验报告 · 2026-12-15
> 代码仓库：`MultiLabelsMoA/`　结果目录：`results/`（79 个文件，725 MB）
> 计算环境：Python 3.14.7 / PyTorch 2.11.0+cu128 / RTX 4070 Laptop 8 GB
> 全流程耗时：24.9 分钟，252 次模型训练

---

## 目录

1. [任务与数据](#1-任务与数据)
2. [交叉验证设计：防泄漏](#2-交叉验证设计防泄漏)
3. [特征工程（B 模块）](#3-特征工程b-模块)
4. [训练框架](#4-训练框架)
5. [五个模型逐个详解](#5-五个模型逐个详解)
6. [超参搜索](#6-超参搜索)
7. [主结果汇总与解读](#7-主结果汇总与解读)
8. [三类消融实验](#8-三类消融实验)
   - [显式标签关系融合与 α 校准](#84-显式标签关系融合与-α-校准)
   - [五折数据量加权与损失函数对照](#85-五折数据量加权与损失函数对照)
   - [Muon 优化器对照（3 折 vs 4+1 协议）](#86-muon-优化器对照3-折-vs-41-协议)
   - [最终基模 HANDOFF 版本（3 折对照版）](#87-最终基模-handoff-版本3-折对照版最佳参数--953-维--0001-标签平滑)
   - [最终协议更新（4+1 + drug_group，v2）](#88-最终协议更新41--drug_group-的-handoff-版本)
   - [最终协议更新（E + 4+1，v3）](#89-最终协议更新e--41v3handoff-覆盖版)
9. [主动学习模拟](#9-主动学习模拟)
10. [集成分析](#10-集成分析)
11. [Benchmark 体系](#11-benchmark-体系)
12. [工程实现](#12-工程实现)
13. [独立审计](#13-独立审计)
14. [局限与后续方向](#14-局限与后续方向)

---

## 1. 任务与数据

### 1.1 任务定义

给定一个化合物作用在细胞系上产生的**转录组扰动指纹**，判断它命中了 206 种作用机制（Mechanism of Action, MoA）中的哪些。这是一个**多标签二分类**问题：每条样本对应 206 个独立的 0/1 标签。

评估指标是**列平均二元交叉熵**（column-wise mean BCE），与 Kaggle 官方口径一致：

```
loss = (1/206) Σ_l [ (1/N) Σ_i -(y_il·log p_il + (1-y_il)·log(1-p_il)) ]
```

先对每个标签求样本平均，再对 206 个标签求平均。实现见 `src/common.py:211-217`：

```python
def logloss_from_logits(logits, target, n_cols=None):
    """列平均 Log Loss (与 Kaggle MoA 官方口径一致)"""
    if n_cols is not None:
        logits = logits[:, :n_cols]
        target = target[:, :n_cols]
    loss = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return float(loss.mean(dim=0).mean().item())
```

> **关于"列平均"**：标签阳性率极度不均衡（`nfkb_inhibitor` 有 832 个阳性，最稀有的只有 1 个）。不过在本数据中每个标签的样本数相同（均为 N），"先按列平均再对 206 列平均"与"对全部 N×206 个元素平均"在数值上恒等（`tools/reassess_results.py` 实测差 3.5e-18）。这里仍按官方口径写作列平均；稀有标签的困难来自监督信号和验证阳性支持度，而不是平均方式。

### 1.2 数据组成

| 项目 | 数量 | 说明 |
|---|---|---|
| 训练记录总数 | 23,814 | `train_features.csv` |
| └ 处理组 `trt_cp` | 21,948 | 实际建模样本 |
| └ 溶剂对照 `ctl_vehicle` | 1,866 | 单独导出，不参与训练 |
| 测试记录 | 3,982 | `test_features.csv`：3,624 `trt_cp` + 358 `ctl_vehicle` |
| 基因表达特征 `g-` | 772 | 连续值 |
| 细胞活力特征 `c-` | 100 | 连续值 |
| 处理条件 | 4 | `cp_time`(24/48/72) one-hot 3 列 + `cp_dose`(D1/D2) 1 列 |
| 评分标签 | 206 | 参与评估 |
| 非评分辅助标签 | 402 | 仅用于多任务消融 |
| 独立药物 `drug_id` | 3,288 | 处理组内 |

**一个必须保留的数据事实**：处理组中有 **7,501 条（34.18%）样本的 206 个标签全为 0**。它们不是脏数据——是"化合物有效但机制不在标注体系内"的样本。删掉它们会让模型对阳性率产生严重误判，所以全部保留并参与划分（审计验证：五折分布 [1485, 1499, 1503, 1503, 1511]，合计 7,501，无丢失）。

### 1.3 数据清洗与对齐

`src/make_folds.py` 在划分前执行严格的断言链（`validate_raw`，`src/make_folds.py:210-270`）：

```python
for key, df in frames.items():
    require("sig_id" in df.columns, ...)
    require(df["sig_id"].notna().all(), ...)
    require(df["sig_id"].is_unique, f"{key} 表 sig_id 存在重复")
    require(not df.isna().any().any(), f"{key} 表存在 NaN 缺失值")

# 四张表样本顺序必须完全一致
ref = features["sig_id"].to_numpy()
for key in ("scored", "nonscored", "drug"):
    require(np.array_equal(ref, frames[key]["sig_id"].to_numpy()), ...)

# 标签取值域
values = np.unique(tbl[cols].to_numpy())
require(np.array_equal(values, np.array([0, 1])), ...)
```

对齐采用**显式 merge + `validate="one_to_one"`**（`src/make_folds.py:272-296`），而不是依赖读入顺序，再用 `np.array_equal` 复核顺序：

```python
merged = base.merge(drug, on="sig_id", how="inner", validate="one_to_one")
require(len(merged) == len(base), "特征表与药物表对齐后行数变化")
require(np.array_equal(merged["sig_id"].to_numpy(), base["sig_id"].to_numpy()), ...)
```

### 1.4 数据中的关键结构：药物组极不均衡

这是理解后续所有结果的前提。3,288 个药物组的大小分布极度长尾：

| 统计量 | 值 |
|---|---|
| 最小组 | 1 条 |
| 中位数 | 6 条 |
| 最大组 | **718 条**（`87d714366`） |
| 样本数 < 5 的组 | 137 个 |

**这个 718 条的药物组单独携带了：**

- `proteasome_inhibitor`：718 / 726 个阳性（**98.9%**）
- `nfkb_inhibitor`：718 / 832 个阳性（**86.3%**）

这意味着：**任何满足"药物整组不跨折"的划分，都无法让这两个机制在五折间均衡**。这不是算法缺陷，是数据本身的化学结构。报告 §2.5 与 §7 会反复回到这一点。

### 1.5 数据特征：是什么、怎么知道的

把“特征是什么”和“我们怎么知道”分开写。HTML 版（`REPORT.html` 的“数据特征”节）有完整表格、证据链和概览图；这里给出同样的结论和来源。

| 列 / 特征组 | 维度 | 类型 | 是什么 | 怎么知道 | 模型里怎么用 |
|---|---:|---|---|---|---|
| `g-0` … `g-771` | 772 | 连续 | 基因表达特征（转录组扰动指纹） | 数据集说明 + `g-` 列名前缀；实测连续、范围约 [-10, 10]、近似标准化 | 原始值或 PCA 后输入 |
| `c-0` … `c-99` | 100 | 连续 | 细胞活力特征 | 数据集说明 + `c-` 列名前缀；实测连续、强左偏、高度相关 | 原始值或 PCA 后输入 |
| `cp_time` | 1 → 3 | 类别 | 处理时间 24 / 48 / 72 小时 | 实际取值只有 24、48、72；做 one-hot | one-hot 3 列 |
| `cp_dose` | 1 → 1 | 类别 | 剂量 D1 / D2 | 实际取值只有 D1、D2；D2 记为 1 | 1 列 |
| `cp_type` | 1 | 类别 | 处理组 `trt_cp` / 溶剂对照 `ctl_vehicle` | 实际取值只有两类；训练只用 `trt_cp` | 不直接进模型；测试对照预测置 0 |
| `sig_id` | 1 | 标识 | 样本唯一编号 | 唯一、无缺失；四张训练表按它逐行对齐 | 不进入模型 |
| `drug_id` | 1 | 标识（仅训练） | 药物编号 | 仅 `train_drug.csv` 提供；测试集没有 | 不进入模型；用于按药物分组划分 |
| 206 个评分标签 | 206 | 二值 | 机制标签（预测目标） | `train_targets_scored.csv`；取值只有 0 或 1 | 训练目标与评估 |
| 402 个非评分标签 | 402 | 二值 | 辅助机制标签 | `train_targets_nonscored.csv`；取值只有 0 或 1 | 仅多任务消融用 |

**“怎么知道的”分三层：**

1. **给定**：Kaggle MoA 数据集说明与列名前缀（`g-` / `c-`）直接标明特征组；`cp_time` / `cp_dose` / `cp_type` 标明实验条件；`train_targets_*.csv` 标明标签。**注意**：g- 与 c- 的列名是匿名的，数据集没有提供具体基因名/细胞系名，不能把某一列解释成某个具体基因。
2. **实测**：训练 23,814 条（`trt_cp` 21,948 / `ctl_vehicle` 1,866），测试 3,982 条（3,624 / 358）；`sig_id` 唯一、无缺失、四表逐行一致；特征无 NaN；标签只取 0 或 1；`cp_time` 只有 24/48/72，`cp_dose` 只有 D1/D2；特征列无重复、无常量列；训练/测试在 872 维 g+c 上精确重复行 0 / 3,624。
3. **对照**：消融实验验证哪组特征真的有用（见下）。

**分布和结构的关键事实（全量训练集 trt_cp）：**

| 观察 | g-（772 维） | c-（100 维） |
|---|---:|---:|
| 全局均值 / 标准差 | 0.009 / 1.256 | -0.483 / 1.964 |
| 逐特征标准差范围 | 0.58 – 2.32 | 1.05 – 2.38 |
| 偏度绝对值 > 1 的特征占比 | 67.0% | 100.0% |
| 峰度 > 3 的特征占比 | 99.1% | 100.0% |
| 绝对值 > 5 的数值占比 | 1.21% | 4.58% |
| 两两相关系数中位数 | 0.00 | 0.84 |
| 前 10 / 50 个主成分累计方差 | 45.0% / 61.8% | 89.1% / 95.9% |
| 训练/测试逐特征均值差中位数 | 0.019 | 0.033 |

- g- 已近似标准化但重尾、逐特征方差不齐；c- 全部强左偏、高度共线、低秩（前 10 个主成分解释 89.1%）。
- 训练集与测试集分布非常接近，不需要域对齐。
- 条件变量：单特征 eta² 中位数 g- 0.0033、c- 0.0064，边际影响小；但 PC1/PC2 随 `cp_time`/`cp_dose` 明显移动（如 PC1 在 24_D1 均值 -0.35、72_D1 均值 0.87），所以保留条件 one-hot，不做条件中心化。
- 标签与药物：206 个标签阳性数最少 1、中位数 38.5、最多 832；3,288 个药物记录数中位数 6、最大 718；同一药物内 206 个标签完全一致；全零样本 7,501 条（34.18%）。

**特征有没有用（旧流程，固定 MLP，五折 OOF）：** `only_c` 104 维 = 0.021745，`only_g` 776 维 = 0.021961，`base` 876 维 = 0.022019，`base_pca_stats` 953 维 = 0.021368。c- 信息密度高、g- 信息分散；但两组都不能单独丢掉。后续受控复核发现，直接对原始 g-/c- 做 PCA（50+15）并只保留主成分 + 条件 one-hot，OOF 可降到 0.021239（full SVD，seed 42），优于旧最佳 0.021368；详见 `PREPROCESSING.md`。

**我们不知道的部分：** 数据集没有提供 g-/c- 的具体基因名、细胞系名、测量单位和原始批次信息；测试集没有 `drug_id`；训练/测试精确重复为 0 只能排除完全相同的特征行，不能证明没有同药或近邻；标签是药物级且非常稀疏，少数标签几乎由单个大药物组主导。

> 以上数字由 `tools/audit_data_features.py` 从原始 CSV 复算，写入 `results/data_feature_audit.json`；HTML 版由 `tools/build_report_html.py` 读取同一份 JSON 生成。

### 1.6 数据处理：做了什么、为什么

原则只有三条：**不泄漏、不改变评估口径、尽量去噪**。HTML 版（`REPORT.html` 的“数据处理”节）有完整流程表；这里给出同样的步骤和理由。

| 步骤 | 做了什么 | 为什么 |
|---|---|---|
| 对齐与校验 | 四表按 `sig_id` 对齐；断言唯一、无缺失、标签只取 0 或 1、特征无 NaN | 防止错行、重复、脏值进入训练和评估 |
| 样本筛选 | 只用 `trt_cp` 的 21,948 条训练；1,866 条 `ctl_vehicle` 不进训练；测试 358 条对照预测置 0 | 对照是溶剂，不包含化合物机制；测试对照已知，可直接置 0 |
| 全零样本 | 保留 7,501 条（34.18%）206 个标签全为 0 的 `trt_cp` 样本 | 它们是“有扰动但机制不在 206 类里”的有效样本；删掉会改变阳性率，进而扭曲 log loss |
| 标签处理 | 206 个评分标签作为训练目标与评估；402 个非评分标签只用于多任务消融；不删标签、不加 `pos_weight` | 官方指标只看 206 列；稀有标签阳性极少，盲目加权会破坏概率校准 |
| 条件编码 | `cp_time` 做 3 列 one-hot（24/48/72）；`cp_dose` 的 D2 记为 1；`cp_type` 只用于筛选 | 类别变量需要数值化；条件是全局轴；`cp_type` 是样本类型不是机制信号 |
| 特征预处理（旧流程） | fit-only `StandardScaler(g/c)` → `PCA(g 50 / c 15)` → PCA 得分再标准化 → 拼接原始 g/c + 条件 + 12 维行统计 | 统一尺度、压掉 c- 共线性与 g- 噪声；所有拟合只在 fit 上，防泄漏 |
| 特征预处理（复核推荐） | 不做逐特征标准化；原始 g/c 直接 `PCA(50/15)`；只保留 PCA 分量 + 条件 one-hot；不拼原始特征和行统计 | g-/c- 已近似标准化，StandardScaler 会放大低方差噪声；原始值 PCA 保留自然方差权重；PCA-only 去掉高维噪声 |
| 划分与早停 | `drug_id` 整组五折；每轮 `fit` / `internal_val` / `outer_val` 三角色；`internal_val` 只早停，`outer_val` 只评分 | 同一药物多条记录不能跨折；早停和评分分开，避免用考卷调参 |
| 测试推理 | 用训练阶段保存的 scaler/PCA/模型变换测试集；5 折模型概率平均；`ctl_vehicle` 行置 0 | 测试无标签；与训练保持同一套变换；对照行按约定置 0 |

**特征处理：旧流程 vs 复核推荐。** 旧流程是主实验（overnight run）使用的方案：fit-only `StandardScaler(g/c)` → `PCA(g 50 / c 15)` → PCA 得分再标准化 → 拼接原始 g/c + 条件 + 12 维行统计；六组配置见 §3.5，旧流程最佳 `base_pca_stats` = 0.021368。复核后的推荐方案是：不做逐特征标准化，原始 g/c 直接 `PCA(50/15)`，只保留 PCA 分量 + 条件 one-hot，不拼原始特征和行统计；模型输入从 953 维降到 69 维，OOF 为 0.021239（full SVD，seed 42），D+ 五折为 0.020422（randomized SVD）。原因是 g-/c- 已近似标准化，StandardScaler 会放大低方差噪声；原始值 PCA 保留自然方差权重，PCA-only 去掉高维噪声。

**明确没有做的处理：** 不插补（无缺失）、不删全零、不重采样、不加 `pos_weight`、不做 train/test 域对齐、不用 `drug_id` 做特征、不在测试集上拟合 scaler/PCA。无缺失且 train/test 分布接近；删样本/加权会改变评估口径；`drug_id` 测试集没有且会泄漏；测试集拟合会破坏防泄漏。

> **注意：** 本报告的主结果表仍是旧流程（overnight run）的结果；新流程是后续固定五折、固定 MLP 的受控复核，尚未重跑全部主模型。两者不要混用；详见 `PREPROCESSING.md`。

---

## 2. 交叉验证设计：防泄漏

### 2.1 为什么必须按药物分组

同一个药物在数据里有多条记录（不同 `cp_time` × `cp_dose` 组合）。若按记录随机划分，同一药物的记录会同时出现在训练集和验证集——模型只要记住"这个化合物的表达谱长什么样"，就能在验证集上拿到高分，但**对没见过的化合物毫无泛化能力**。

这不是理论担忧。实测（`results/tables/ablation_splits.csv`）：随机划分下，**outer_val 中 99.23%–99.54% 的记录能在同轮 fit/internal_val 里找到相同 drug_id 的记录**。

### 2.2 方案 A：严格按 drug_id 分组五折

#### 2.2.1 难点：StratifiedGroupKFold 不支持多标签

`sklearn.model_selection.StratifiedGroupKFold` 只接受 binary / multiclass 目标：

```
ValueError: Supported target types are: ('binary', 'multiclass'). Got 'multilabel-indicator'
```

所以需要先把 206 维多标签压缩成一个**药物级主标签**（`src/make_folds.py:308-322`）：

```python
def primary_label_of_groups(counts, global_pos):
    """每个药物组的"主标签": 组内出现次数最多的机制; 并列时取全局更稀有者。
    全零组记为 -1 (独立类别)。"""
    primary = np.full(len(counts), -1, dtype=np.int32)
    for i in range(len(counts)):
        row = counts[i]
        peak = int(row.max())
        if peak == 0:
            continue                      # 206 个标签全零的药物组 -> 独立类别 -1
        tied = np.flatnonzero(row == peak)
        primary[i] = int(tied[np.argmin(global_pos[tied])])  # 并列取更稀有的
    return primary
```

设计要点：
- **组内出现次数最多的机制**作为主标签，代表该药物的主要作用；
- 并列时取**全局更稀有**的机制，让稀有标签也能被分散到不同折；
- 全零组记为 `-1`，作为一个独立类别参与分层（1,212 个组属于此类）。

结果：207 个主标签类别，用 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` 得到初始折号（`src/make_folds.py:324-350`）。

#### 2.2.2 整组贪心平衡：目标函数

SGKF 的初始解折大小已经很均衡（4388–4391），但**阳性分布仍有偏**。因此再做一次确定性的整组局部搜索（`src/make_folds.py:352-433`）。

目标函数（`FoldObjective`，`src/make_folds.py:352-374`）：

```
J = Σ_f (n_f − n̄)² / n̄                          ← 折样本量偏差
  + Σ_l Σ_f (p_lf − P_l/5)² / (P_l/5 + 1)        ← 标签阳性偏差
```

其中 `n_f` 是第 f 折样本数，`n̄ = N/5`，`p_lf` 是第 f 折中标签 l 的阳性数，`P_l` 是该标签总阳性数。

两项各自用**初始解的值归一化**，使它们在同一量级上等权。分母 `P_l/5 + 1` 是关键的**有界化**处理：

- 对只有 1 个阳性的稀有标签，`P_l/5 = 0.2`，分母 1.2，其偏差不会主导搜索；
- 对 832 个阳性的 `nfkb_inhibitor`，分母 167，其（不可避免的）偏差被大幅抑制。

#### 2.2.3 增量公式：为什么能跑得动

暴力重算目标函数是 O(组数 × 折数 × 标签数 × 迭代数)，不可行。关键推导是：**平方项在搬移前后相互抵消**，每次移动只需一次 206 维点积。

把药物组 g 从当前折 c 移到折 f，样本量项增量：

```
Δ_size(f) = [2·s·(n_f − n̄) + s²] / n̄            （进入 f）
          + [−2·s·(n_c − n̄) + s²] / n̄           （离开 c）
          = 2·s·(n_f − n_c) / n̄ + 2s² / n̄
```

标签项增量（平方项抵消后）：

```
Δ_label(f) = 2·Σ_l v_l²/w_l + 2·Σ_l v_l·(p_cl − p_fl)/w_l
           = 2·(v²/w)·1 + 2·((P_c − P_f)/w) · v
```

其中 `v` 是该组的 206 维阳性计数向量，`w = P_l/5 + 1`。实现为一次矩阵乘（`src/make_folds.py:412-418`）：

```python
delta_lab = (
    2.0 * (vec**2 / weight).sum()
    + 2.0 * (((fold_pos[cur] - fold_pos) / weight) @ vec)
) / scale_lab
```

于是每个组只需一次 `(5, 206) @ (206,)` 的矩阵向量乘，全部 3,288 个组一轮约 0.1 秒。

**正确性保证**：只接受严格降低 J 的移动（`delta[best] < -REFINE_TOL`），因此 J 单调不增，循环必然终止；且组内样本永远同进同退，`drug_id` 隔离不会被破坏。

#### 2.2.4 多起点：SGKF vs 贪心重建

单点局部搜索容易陷入局部最优，所以引入两个起点各自局部搜索后取优（`optimise_group_folds`，`src/make_folds.py:465-504`）：

1. **SGKF 初始解 + 局部搜索**
2. **贪心重建**：从空折出发，按组大小降序逐个放入当前目标最优的折（`rebuild_groups`，`src/make_folds.py:436-463`），再做局部搜索

实测结果：

| 起点 | 目标函数 J |
|---|---|
| SGKF 初始解 | 2.000000 |
| SGKF + 局部搜索（77 次搬移） | **1.244096** ← 采用 |
| 贪心重建 + 局部搜索 | 1.537391 |

SGKF 的主标签分层确实有效，重建反而更差。最终折样本量 `[4389, 4390, 4390, 4389, 4390]`，**极差 1 条（占单折均值 0.023%）**。

### 2.3 方案 B：随机五折对照

在**完全相同的 21,948 条样本**上，忽略 `drug_id`，用 `KFold(n_splits=5, shuffle=True, random_state=42)` 划分（`src/make_folds.py:546-563`）。

> 规范原本要求优先用 `iterstrat.MultilabelStratifiedKFold`，但该包在 Python 3.14 上没有可用发行版（无 wheel、无 sdist），按规范的 fallback 条款回退到 `KFold`。这个差异会写进 §14 局限。

### 2.4 角色轮转

每轮从五折里指派三种角色（`assign_rounds`，`src/make_folds.py:566-574`）：

```python
for k in ROUNDS:
    col = np.full(len(outer_fold), ROLE_FIT, dtype=object)
    col[outer_fold == k] = ROLE_OUTER
    col[outer_fold == (k + 1) % N_SPLITS] = ROLE_INTERNAL
    roles[f"round_{k}"] = col.astype(str)
```

| 轮次 | fit（3 折） | internal_val（1 折） | outer_val（1 折） |
|---|---|---|---|
| round_0 | 13,169 | 4,390 | 4,389 |
| round_1 | 13,168 | 4,390 | 4,390 |
| round_2 | 13,169 | 4,389 | 4,390 |
| round_3 | 13,169 | 4,390 | 4,389 |
| round_4 | 13,169 | 4,389 | 4,390 |

**这个设计的精妙之处**：外层折已经按 `drug_id` 整组隔离，所以每轮三个集合之间**天然零重叠**，不需要额外约束。5 轮下来每个样本恰好当一次 `outer_val`，拼成完整 OOF。

### 2.5 审计结果

`src/make_folds.py:614-916` 自动生成 `results/fold_audit_report.md`，关键结论：

| 检查项 | 结果 |
|---|---|
| 三集合两两 `drug_id` 交集 | 5 轮 × 3 对，**全部为 0** |
| 跨折的 `drug_id` 数量 | **0** / 3,288 |
| 方案 B 药物重叠率 | 99.23% / 99.27% / 99.48% / 99.54% / 99.54% |
| 各折平均阳性率极差 | 0.00075 |

**关于折间阳性不平衡的诚实说明**（报告 §5.2）：总阳性 ≥50 的 87 个机制，折间"极差/期望"中位数 0.423；但 `proteasome_inhibitor` 达 4.96（几乎全在一折）。原因是 §1.4 那个 718 条的药物组——**这是分组约束的固有代价，不是划分算法缺陷**。

### 2.6 新分折包 B / D / D+ / E：E 是怎么划的

新分折包 `MoA_CV_v1_seed42(1)` 给了四套 5 折方案。共同点：21,948 条 `trt_cp`、5 个 outer fold、外层种子 42、内验目标 20%、fit 与 internal 无同药交集。区别在“外验折是按药物整组，还是按记录”。

> **先澄清命名**：新包的 **B** 不是原报告里的“随机五折对照 B”。原报告 B 是简单随机（`folds_random.csv`）；新包 B 是**记录级多标签分层**（允许外验同药）。本节只讨论新包的 B / D / D+ / E。

| 方案 | 外验怎么分 | 同药已在 fit / 训练池 | 折大小 | 每折药物数 |
|---|---|---|---:|---:|
| B | 记录级多标签分层（允许同药跨折） | 79.1–80.5% / 99.3–99.4% | 4389, 4390, 4390, 4390, 4389 | 2451, 2388, 2395, 2427, 2405 |
| D | 严格药物整组 + 多标签分层 | 0 / 0 | 5105, 4578, 3991, 4356, 3918 | 658, 657, 658, 657, 658 |
| D+ | 严格药物整组 + 多标签分层 + 兼顾记录数 | 0 / 0 | 4390, 4389, 4389, 4390, 4390 | 662, 689, 670, 654, 613 |
| E | 混合：≤19 条整组；>19 条按记录 | 5.3–9.6% / 9.6–9.8% | 4400, 4333, 4354, 4424, 4437 | 664, 664, 664, 664, 664 |

“同药已在 fit / 训练池”指外验记录中，同 `drug_id` 已在当轮 `fit`（模型真正训练的数据）或 `fit+internal`（训练池）中出现的比例。

**E 的划法：先按记录数分药物，再“小组整组、大组拆记录”。**

1. **按记录数把药物分成两类**：记录数 ≤19 的 3,280 个药物（19,825 条，90.3%）；记录数 >19 的 8 个药物（2,123 条，9.7%）。
2. **小药物整组分配**：3,280 个药物整组进 5 折，每折 656 个；小药物跨折 0；小药物记录/折 3,909–4,013，小药物阳性/折 2,670–2,860。外验里这些小药物都是“没见过的药物”。
3. **大药物按记录分层**：8 个大药物各自把记录分到 5 折，每折约 1/5；每折 424–425 条（约 9.7%），8 个大药物在每折都出现。这些记录的同药记录会出现在训练侧，是 E 里唯一的同药重叠来源。
4. **每轮角色**：`outer_val = outer_fold k`；`internal_val` = 训练池按药物整组留出约 20%（3,502–3,523 条）；`fit` = 其余。小药物整组进/出；大药物的非外验记录整组进 `fit` 或 `internal`（不拆开），所以 `fit` 与 `internal` 无同药交集。

**8 个大药物及其记录分布（按 outer fold）：**

| drug_id | 总记录 | 折 0 | 折 1 | 折 2 | 折 3 | 折 4 |
|---|---:|---:|---:|---:|---:|---:|
| `292ab2c28` | 194 | 39 | 38 | 40 | 39 | 38 |
| `5628cb3ee` | 202 | 40 | 40 | 40 | 41 | 41 |
| `87d714366` | 718 | 144 | 143 | 143 | 144 | 144 |
| `8b87a7a83` | 203 | 41 | 41 | 41 | 40 | 40 |
| `9f80f3f77` | 246 | 49 | 50 | 49 | 49 | 49 |
| `d08af5d4b` | 196 | 39 | 39 | 40 | 39 | 39 |
| `d1b47f29d` | 178 | 36 | 36 | 35 | 36 | 35 |
| `d50f18348` | 186 | 37 | 37 | 37 | 37 | 38 |

**每轮 fit / internal / outer 与 internal 中的大药物：**

| 轮次 | fit | internal | outer | internal 里的大药物 |
|---|---:|---:|---:|---|
| round_0 | 14,037 | 3,511 | 4,400 | `87d714366` |
| round_1 | 14,092 | 3,523 | 4,333 | `87d714366`, `9f80f3f77` |
| round_2 | 14,075 | 3,519 | 4,354 | `5628cb3ee`, `d50f18348` |
| round_3 | 14,019 | 3,505 | 4,424 | — |
| round_4 | 14,009 | 3,502 | 4,437 | `8b87a7a83` |

**E 换来了什么、付出了什么。**

- **换来的：折间平衡。** D/D+ 把 8 个大药物整组放在一折，导致 `proteasome_inhibitor` / `nfkb_inhibitor` / `hmgcr_inhibitor` 的阳性集中在某一折：D+ 折 4 有 718 个 proteasome 阳性，折 0–3 只有 0–6 个；E 把大药物记录摊到 5 折，每折都有约 144 / 167 / 56 个。总阳性/折：E 3,273–3,464，D+ 3,012–3,902，折损失更可比。
- **付出的：外验不是纯新药。** E 外验中约 9.7% 的记录（424–425 条）来自训练中见过的 8 个大药物；它们阳性率高，贡献约 17.4–18.4% 的外验阳性。按“同药已在 fit”算为 5.3–9.6%，按“同药已在训练池”算为 9.6–9.8%。此外 internal 与 outer 还会共享 0–2 个大药物（大药物跨折），早停也会看到少量同药记录。

| 标签 | B 各折 | D 各折 | D+ 各折 | E 各折 |
|---|---|---|---|---|
| `proteasome_inhibitor` | 145, 146, 145, 145, 145 | 718, 1, 6, 0, 1 | 0, 1, 6, 1, 718 | 144, 144, 144, 144, 150 |
| `nfkb_inhibitor` | 166, 167, 167, 166, 166 | 737, 29, 18, 24, 24 | 25, 24, 29, 24, 730 | 161, 168, 167, 168, 168 |
| `hmgcr_inhibitor` | 57, 57, 56, 57, 56 | 6, 246, 6, 18, 7 | 6, 7, 18, 246, 6 | 55, 56, 55, 61, 56 |
| 总阳性 | 3356, 3385, 3352, 3374, 3377 | 4504, 3302, 2765, 3497, 2776 | 3552, 3141, 3012, 3237, 3902 | 3350, 3273, 3364, 3464, 3393 |

**E 的泄露率（精确口径）。** 这里的“泄露”指外验记录的同 `drug_id` 记录出现在训练侧；因为同一药物的 206 个标签完全相同，模型见过该药物就能把标签带过来。分别按记录和阳性标签统计：

| 方案 | 记录级：fit / 训练池 | 阳性级：fit / 训练池 |
|---|---:|---:|
| B | 79.85% / 99.38% | 79.14% / 99.41% |
| D | 0 / 0 | 0 / 0 |
| D+ | 0 / 0 | 0 / 0 |
| **E** | **7.60% / 9.67%** | **13.08% / 17.92%** |

“fit”是模型真正训练用的数据；“训练池”是 fit + `internal_val`（含早停用数据）。按 fit 算更贴近模型实际见到的信息；按训练池算则包含早停可见的同药记录。按药物数算，每折 664 个外验药物中只有 6–8 个在 fit 中出现（0.9–1.2%）；按训练池算 8 个（1.2%）。大药物记录多、阳性多，所以按记录/阳性加权的泄露率高于按药物数的比例。

| 轮次 | 记录级 fit | 记录级训练池 | 阳性级 fit | 阳性级训练池 |
|---|---:|---:|---:|---:|
| round_0 | 6.39% | 9.66% | 9.43% | 18.03% |
| round_1 | 5.33% | 9.79% | 8.16% | 18.42% |
| round_2 | 7.99% | 9.76% | 13.41% | 17.90% |
| round_3 | 9.61% | 9.61% | 17.44% | 17.44% |
| round_4 | 8.65% | 9.56% | 16.68% | 17.86% |

**泄露集中在 10 个标签。** 206 个评分标签中，只有 10 个标签的外验阳性来自 fit 中见过的药物（按训练池也是 10 个）；其余 **196 个标签的泄露率为 0**。这 10 个标签正好是 8 个大药物所携带的机制：

| 标签 | 外验阳性总数 | fit 中已见阳性（占比） | 训练池中已见阳性（占比） |
|---|---:|---:|---:|
| `proteasome_inhibitor` | 726 | 431 (59.4%) | 718 (98.9%) |
| `hmgcr_inhibitor` | 283 | 196 (69.3%) | 246 (86.9%) |
| `nfkb_inhibitor` | 832 | 431 (51.8%) | 718 (86.3%) |
| `raf_inhibitor` | 223 | 178 (79.8%) | 178 (79.8%) |
| `kit_inhibitor` | 273 | 149 (54.6%) | 186 (68.1%) |
| `flt3_inhibitor` | 279 | 149 (53.4%) | 186 (66.7%) |
| `pdgfr_inhibitor` | 297 | 149 (50.2%) | 186 (62.6%) |
| `tubulin_inhibitor` | 316 | 196 (62.0%) | 196 (62.0%) |
| `egfr_inhibitor` | 336 | 162 (48.2%) | 202 (60.1%) |
| `cdk_inhibitor` | 340 | 163 (47.9%) | 203 (59.7%) |

因此，E 的整体泄露率 7.60% / 13.08% 不能简单理解为“所有标签都被污染”，但也不能忽略：这 10 个标签的阳性几乎全部来自同药记录。逐标签明细见 `results/E_label_leakage.csv`。

**举个具体例子。**

- **大药物 `87d714366`**：718 条记录，全部对 `nfkb_inhibitor` 和 `proteasome_inhibitor` 阳性；记录被摊到 5 折（144 / 143 / 143 / 144 / 144）。以 round_3 为例：fit 里有它 574 条记录，outer 里有它 144 条记录。模型已经见过这个药的 574 条“同药、同标签”记录，再去预测它另外 144 条记录，能靠“认出这个药”把两个标签带出来——这就是泄露。round_0 里 fit 有 0 条、internal 有 574 条、outer 有 144 条：模型没有直接训练过它，但早停用的 internal 里有它 574 条，所以训练池泄露仍存在；这就是 7.60%（fit）和 9.67%（训练池）的差别。
- **小药物 `00898e82c`**：6 条记录，全部在 outer fold 0，阳性标签是 `serotonin_receptor_agonist`。round_0 时这 6 条都在 outer，fit 里一条也没有；模型只能从表达谱推断，不能靠“见过这个药”。这类小药物占 90.3% 的记录、196 个标签，是 E 里真正的“新药”部分。
- **一句话类比**：把药物想成学生，一条记录是一次考试，206 个标签是答案。E 让 3,280 个学生整组只出现在一次考试里（训练或测试），但让 8 个“大客户”的多次考试同时出现在训练和测试里；这 8 个学生贡献了 7.6% 的测试记录、13.1% 的阳性答案。E 的折间平衡来自这 8 个学生，泄露也来自这 8 个学生。

**怎么选：** 新药物外推用 **D+** 作严格主口径；同药新条件用 **B** 更贴近；**E** 是“折间平衡 + 少量同药”的混合/敏感性方案——90.3% 的记录仍来自小药物整组，不是 B 与 D 的等比例混合。用 E 报告时要写明混合比例，不要把它当纯新药结果。

> 以上结构由 `tools/audit_split_schemes.py` 从 `MoA_CV_v1_seed42(1)` 的 CSV 与评分标签复算，结果写入 `results/split_schemes_audit.json`、`results/split_schemes_comparison.csv` 与 `results/E_label_leakage.csv`。

### 2.7 D 与 D+ 的区别；当前主模型用的是哪个划分

**D 和 D+ 的区别：** 两者都是严格药物整组 + 多标签分层、同一批数据/种子/内验方法；区别在“平衡什么”。

| 对比项 | D | D+ |
|---|---|---|
| 折大小 | 5105, 4578, 3991, 4356, 3918 | 4390, 4389, 4389, 4390, 4390 |
| 每折药物数 | 658, 657, 658, 657, 658 | 662, 689, 670, 654, 613 |
| 总阳性/折 | 4504, 3302, 2765, 3497, 2776 | 3552, 3141, 3012, 3237, 3902 |
| 8 个大药物 | 整组落在一折 | 整组落在一折 |
| 外验同药重叠 | 0 | 0 |

D 把每折药物数拉平（657–658 个），但每折记录数差异很大（3,918–5,105）；D+ 在严格分组的前提下“兼顾记录数量”，把每折记录数拉平（4,389–4,390），代价是每折药物数变得不均（613–689）。D+ 的总阳性也更均衡（3,012–3,902 vs D 的 2,765–4,504），但 8 个大药物仍整组落在一折，`proteasome_inhibitor` / `nfkb_inhibitor` / `hmgcr_inhibitor` 的集中问题仍在——这也是 E 想解决的问题。D 和 D+ 不是微调关系：只有约 19% 的药物落在同一折（记录级 18%）。

**当前主模型用的是哪个划分：**

| 用途 | 使用的划分 | 说明 |
|---|---|---|
| 主结果表（`lr`、`mlp`、`res_mlp`、`proj_1dcnn`、`direct_1dcnn`、`base_rate`） | `data/processed/folds_drug_group.csv` | 原项目 `make_folds.py` 生成的严格药物分组五折；**不是**新包的 D / D+ / E |
| LightGBM 集成 | 同上 | `handoff/lightgbm/folds.csv` 与 `folds_drug_group.csv` 逐字节一致 |
| 分折消融 `random` | `data/processed/folds_random.csv` | 仅用于分折策略对照 |
| 预处理复核 | 主对比 `folds_drug_group`；D+ 仅作稳健性检查 | `results/preprocess_dplus_comparison.csv`，未重训主模型 |
| 主动学习 | `folds_drug_group` 的 `round_0` | 已按 `internal_val` 早停重跑（117 次策略训练 + 3 次全量参考），结果见 `results/tables/active_learning_curve.csv` |
| 新包 B / D / D+ / E | 7 模型 × 3 划分的 21 个单任务 OOF 与 63 个多任务 OOF | 已按新折重新拟合预处理并训练；B 仅结构审计 |

原项目的 `folds_drug_group` 与新包 D / D+ 只是“同思路、不同分配”：药物级一致率分别约 21% / 20%。若要把主模型迁到 D+ 或 E，需要按新折重新拟合 scaler/PCA/特征并重跑训练，不能复用旧的特征缓存。

### 2.8 替代协议：4 折训练 / 1 折验证+测试

**协议改动。** 原协议每轮是三角色：`fit` 3 折（60%）、`internal_val` 1 折（早停）、`outer_val` 1 折（只打分）。新协议把同一折同时用于早停和打分：`fit` 4 折（80%）、`val+test` 1 折。7 个模型 × 3 套划分各跑 5 折（21 run × 5 折 = 105 次训练，约 36.0 分钟），超参与原 21 OOF 相同。

**21 个 OOF（206 列）对比：**

| 模型 | drug_group 旧 | drug_group 新 | D+ 旧 | D+ 新 | E 旧 | E 新 |
|---|---:|---:|---:|---:|---:|---:|
| `lr` | 0.026531 | **0.023667** | 0.026163 | **0.023950** | 0.023809 | **0.021544** |
| `mlp` | 0.022019 | **0.020534** | 0.021330 | **0.020530** | 0.019010 | **0.017886** |
| `res_mlp` | 0.021697 | **0.020211** | 0.020758 | **0.020163** | 0.018799 | **0.017998** |
| `proj_1dcnn` | 0.021268 | **0.020790** | 0.021236 | **0.020734** | 0.019016 | **0.017986** |
| `direct_1dcnn` | 0.023276 | **0.022249** | 0.023046 | **0.022616** | 0.021269 | **0.020112** |
| `clustered_branch_1dcnn` | 0.023606 | **0.023026** | 0.023614 | **0.022939** | 0.021627 | **0.020690** |
| `deepinsight_2dcnn` | 0.023399 | **0.022220** | 0.022495 | **0.021665** | 0.020404 | **0.018476** |

- 21/21 个组合在 206 列上都更低；21/21 在 203 列上也都更低。
- 平均 206：旧 0.022113 → 新 0.020952（Δ −0.001161）；平均 203：旧 0.020614 → 新 0.019970（Δ −0.000644）。

**为什么不能当主结果。** 新协议同时改变了两件事：① 训练数据从 60% 增加到 80%；② 早停直接用评分折（等价于“用考卷选模型”）。因此 OOF 是乐观上界，不能和原协议混比。

**分解：3 个主导标签 vs 其余 203 个。** 把 Δ206 拆成两组标签的贡献：

| 划分 | 模型 | Δ206 | 主导 3 标签贡献 | 其余 203 标签贡献 | Δ203 |
|---|---|---:|---:|---:|---:|
| drug_group | `res_mlp` | −0.001486 | **−0.001460** | −0.000026 | −0.000026 |
| drug_group | `mlp` | −0.001484 | −0.000938 | −0.000546 | −0.000554 |
| drug_group | `proj_1dcnn` | −0.000478 | −0.000221 | −0.000257 | −0.000261 |
| drug_group | `direct_1dcnn` | −0.001027 | **−0.000988** | −0.000039 | −0.000040 |
| drug_group | `clustered_branch_1dcnn` | −0.000580 | −0.000480 | −0.000100 | −0.000102 |
| drug_group | `deepinsight_2dcnn` | −0.001179 | −0.000639 | −0.000540 | −0.000548 |
| drug_group | `lr` | −0.002864 | −0.001276 | **−0.001588** | −0.001612 |

- 21 个组合平均：主导 3 标签贡献 **−0.000527**（约 45%），其余 203 标签贡献 **−0.000635**（约 55%）。
- `res_mlp` 的 drug_group 结果几乎全部来自主导标签（proteasome 0.2460→0.0684、nfkb 0.1829→0.0738、hmgcr 0.0885→0.0745）；`direct_1dcnn`、`clustered_branch_1dcnn` 也类似。当大药物所在折当验证折时，`fit` 里只有极少数（或 0 个）阳性，早停直接在评分折上看到大量阳性，把概率推向正类——这是典型的“用评分折早停”的乐观偏差。
- `lr` 的其余 203 标签贡献 −0.001588，比主导标签还大；D+/E 上多数模型也有 0.0003–0.0013 的 203 改善，这部分是“更多训练数据 + 早停乐观”的混合。

**结论。** 主结果仍用原三角色协议（`proj_1dcnn` drug_group 0.021268）；新协议的 0.020952 只能作为“4 折训练 + 同折早停”的乐观上界。若要用 80% 训练数据，应做嵌套 CV（从 4 折里再切独立早停折），而不是把验证折同时当考卷。完整记录见 `VALTEST_PROTOCOL.md`，代码 `src/train_valtest_sweep.py`、`tools/analyze_valtest.py`。

---

## 3. 特征工程（B 模块）

### 3.1 防泄漏原则

**铁律**：所有 `StandardScaler`、`PCA`、统计量的拟合参数，只能来自当前轮的 `fit` 样本。

实现上，每一轮都重新走一遍完整的"拟合 → 变换"流程（`src/build_features.py:148-184`）：

```python
fit_mask = (folds[f"round_{k}"] == "fit").to_numpy()

scaler_g = StandardScaler().fit(trt_g[fit_mask])        # 只用 fit 行
scaler_c = StandardScaler().fit(trt_c[fit_mask])
trt_g_s = scaler_g.transform(trt_g).astype(np.float32)  # 但变换全部样本
test_g_s = scaler_g.transform(test_g).astype(np.float32)
```

审计用数值验证了这一点：fit 行上 `g` 的 `max|mean| = 1.9e-8`、`max|std−1| = 6.5e-8`（严格标准化），而非 fit 行是 0.558 / 1.288（没有被动过）。独立复算 `scaler_g.mean_` 与原始 fit 行均值最大差 1.5e-9，与全样本均值差 0.294。

### 3.2 基础特征

| 分量 | 维度 | 处理 |
|---|---|---|
| `g` | 772 | fit 集 `StandardScaler` |
| `c` | 100 | fit 集 `StandardScaler` |
| `cond` | 4 | `cp_time` one-hot(24/48/72) + `cp_dose` D2→1 |

条件编码（`encode_conditions`，`src/build_features.py:49-57`）：

```python
cols = [np.isclose(time_values, t).astype(np.float32) for t in TIME_LEVELS]  # 24/48/72
dose = (frame["cp_dose"].astype(str) == "D2").to_numpy(np.float32)
matrix = np.column_stack([*cols, dose]).astype(np.float32)
```

### 3.3 PCA

对标准化后的 `g` 和 `c` 分别做 PCA，固定取 **50 / 15** 个主成分（`src/build_features.py:162-165`）：

```python
pca_g = PCA(svd_solver="full", random_state=common.SEED)
pca_g.fit(trt_g_s[fit_mask])
```

**为什么用 `svd_solver="full"` 而不是 randomized**：randomized 近似在 `n_components` 较大时方差比估计不稳；而我们需要完整方差谱来定位 95% 截断点。代价是每折多花约 10 秒。

主成分得分再按 fit 集标准化一次（`src/build_features.py:175-180`），因为 PC 得分的量纲是 `sqrt(特征值)`，可能远大于 1，会破坏线性模型与 MLP 的输入尺度。

**完整解释方差谱的结论**（`results/tables/pca_variance_table.csv`，772 行）：

| 指标 | g- (772) | c- (100) |
|---|---|---|
| 前 50 / 15 个主成分累计解释方差 | **0.5604** | **0.8025** |
| 达到 95% 需要的主成分数 | **549** | **65** |

也就是说：**772 个基因特征的信息极其分散**，要 549 个主成分才能覆盖 95% 方差；取 50 个只保留 56%。这解释了为什么在旧流程（先标准化、再 PCA、同时保留原始特征）里，PCA 特征几乎没有增益；但后续受控复核发现，直接对原始值做 PCA 并只保留主成分效果更好，见 §8.1 末尾的补充。

**一个容易被误判的现象**：各折的方差谱差异很大：

| 折 | g@50 累计方差 |
|---|---|
| round_0 | 0.5604 |
| round_1 | 0.6465 |
| round_2 | 0.6490 |
| round_3 | 0.6476 |
| round_4 | 0.5471 |

这不是随机近似误差（用 full SVD 结果完全一样），而是**真实效应**：`fit` 集是否包含折 0（那个 718 条的大药物组）会明显改变前 50 个主成分能解释的比例。审计专门确认了这一点（该药物组的 `g` 标准差 1.81，其余约 1.0）。

### 3.4 行级统计特征

对每个样本的 `g` 和 `c` 分别计算 6 个统计量（`row_statistics`，`src/build_features.py:59-73`）：

```python
feats = [
    values.mean(axis=1), values.std(axis=1), values.min(axis=1),
    values.max(axis=1), stats.skew(values, axis=1), stats.kurtosis(values, axis=1),
]
out = np.column_stack(feats).astype(np.float32)
out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)   # 常量行会产生 NaN
```

共 12 列（`stats_g_*` 6 个 + `stats_c_*` 6 个），再用 fit 集的 `StandardScaler` 标准化。

### 3.5 六组特征配置

`results/feature_configs.json` 记录 6 组配置（`common.CONFIG_SPECS`）：

| 配置 | 组成 | 维度 |
|---|---|---|
| `base` | g + c + cond | 876 |
| `only_g` | g + cond | 776 |
| `only_c` | c + cond | 104 |
| `base_pca` | g + c + cond + pca_g(50) + pca_c(15) | 941 |
| `base_stats` | g + c + cond + stats(12) | 888 |
| `base_pca_stats` | 全部 | 953 |

### 3.6 产物

| 文件 | 内容 |
|---|---|
| `results/features/round_{k}_{trt,test}.npz` | 每轮每数据集的分量缓存（10 个文件，477 MB） |
| `results/transformers/fold_{k}_transformers.pkl` | 每折的 scaler/pca 对象 + `fit_mask`（5 个） |
| `results/feature_configs.json` | 6 组配置 + 完整方差谱（273 KB） |
| `results/figures/pca_explained_variance.png` | 双面板累计方差曲线 + 截断标记 |
| `results/tables/pca_variance_table.csv` | 772 行完整方差表 |

---

## 4. 训练框架

### 4.1 设备、种子、可复现性

```python
# src/common.py:130-138
def set_seed(seed: int = SEED) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
```

设备自动检测（`src/common.py:140-152`）：CUDA 可用则用 GPU，否则回退 CPU 并设置 8 线程。

**一个曾经真实存在的可复现性 bug**：模型初始化原本发生在 `set_seed()` 之前，导致初始权重取决于此前消耗的随机数，同一配置两次运行 OOF 分别是 0.021898 和 0.021950。修复方式是在**建模型之前**固定种子（`src/common.py:404-407`）：

```python
# 必须在建模型之前固定种子, 否则初始权重取决于此前消耗的随机数, 结果不可复现
set_seed(seed)
model = make_model(model_name, X_all.shape[1], cfg, n_out=y_all.shape[1])
```

修复后验证：流水线产出的 `mlp_oof.npy` 与两次独立重跑的 SHA256 **完全一致**（`DDCF1780B9095C9C83D90D68...`）。

### 4.2 训练循环

核心是 `train_model`（`src/common.py:264-349`）。逐段拆解：

**① 优化器与调度器**

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
if cfg.scheduler == "cosine":
    scheduler = CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
else:
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5)
criterion = nn.BCEWithLogitsLoss()
```

主实验统一用 `ReduceLROnPlateau`：验证损失 3 个 epoch 不降就把学习率减半，最低 1e-5。

**② 每个 epoch**

```python
model.train()
perm = torch.randperm(n_train, device=device)
for start in range(0, n_train, cfg.batch_size):
    idx = perm[start : start + cfg.batch_size]
    optimizer.zero_grad(set_to_none=True)
    logits = model(Xf[idx])
    loss = criterion(logits, yf[idx])
    loss.backward()
    clip_grad_norm_(model.parameters(), 5.0)   # 梯度裁剪, 防止 1D-CNN 梯度爆炸
    optimizer.step()
```

**③ 早停与最佳权重**

```python
eval_logits = predict_logits(model, Xe)
eval_loss = logloss_from_logits(eval_logits, ye, n_eval_cols)   # 只看前 206 列

if eval_loss < best_loss - 1e-6:
    best_loss = eval_loss
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    bad_epochs = 0
else:
    bad_epochs += 1
    if bad_epochs >= cfg.patience:
        break
...
model.load_state_dict(best_state)   # 回滚到最佳权重
```

关键设计：早停和打分都只看 `internal_val`，**`outer_val` 从头到尾不参与任何决策**。

**④ 多任务支持**

`n_eval_cols=N_SCORED` 让模型在 608 维输出时只对前 206 列算早停损失（`src/common.py:211-217`）：

```python
if n_cols is not None:
    logits = logits[:, :n_cols]
    target = target[:, :n_cols]
```

### 4.3 交叉验证驱动

`run_cv`（`src/common.py:359-464`）是统一的五折驱动，所有实验（主模型、消融、多任务）都复用它。核心循环：

```python
for k in rounds:
    role = folds[f"round_{k}"].to_numpy()
    fit_mask, int_mask, out_mask = role == "fit", role == "internal_val", role == "outer_val"

    X_all = assemble(tr_comps, feature_config)      # 按配置拼特征
    set_seed(seed)
    model = make_model(model_name, X_all.shape[1], cfg, n_out=y_all.shape[1])

    model, hist, best_int, n_ep = train_model(
        model, X_all[fit_mask], y_all[fit_mask],
        X_all[int_mask], y_all[int_mask], cfg, device, n_eval_cols=N_SCORED)

    out_logits = predict_logits(model, _as_tensor(X_all[out_mask], device))
    oof[out_mask] = torch.sigmoid(out_logits)[:, :N_SCORED].cpu().numpy()   # 只写 outer 行
```

**注意 `oof[out_mask]` 这一行**：OOF 矩阵只由"该样本作为 outer_val 的那一轮"的模型写入，绝不混入 internal_val 的预测。审计用了一个巧妙的交叉验证确认这一点：round_k 的 internal_val 行恰好是 round_{k+1} 的 outer_val 行，两者 OOF 损失完全相等（0.021362 = 0.021362 等 5 组），证明取的是"其为 outer_val 的那一轮"。

---

## 5. 五个模型逐个详解

所有模型共享同一接口（`src/models.py:177-200`）：

```python
def build_model(name: str, n_in: int, n_out: int, cfg) -> nn.Module:
```

输入维度 `n_in = 876`（base 配置），输出 `n_out = 206`。

### 5.1 `lr` —— 逻辑回归基准

**设计动机**：给出"只能学线性关系"的下界。如果深度学习打不过它，说明非线性建模是徒劳的。

**结构**（`src/models.py:29-37`）：

```python
class LinearModel(nn.Module):
    """逻辑回归: 单层线性映射, L2 由优化器的 weight_decay 提供。"""
    def __init__(self, n_in, n_out):
        super().__init__()
        self.fc = nn.Linear(n_in, n_out)
    def forward(self, x):
        return self.fc(x)
```

**参数量推导**：`876 × 206 + 206 = 180,662` ✓（与实测完全一致）

**训练细节**：这是唯一使用非默认预算的模型。

```python
MODEL_BUDGET = {"lr": (150, 25)}    # src/train_main.py:65
```

- 超参：`lr=1e-2, weight_decay=1e-2`（固定，不参与搜索）
- 最大 150 epoch，早停 patience=25

**为什么这么设**：初版用 `lr=1e-3, wd=1e-4, 80 epoch`，OOF 只有 **0.0661**——比常数预测（0.0290）还差。诊断发现是 876 维高度相关特征上的过拟合，且 80 epoch 远未收敛。对比测试后改为强 L2 + 更长预算。

**结果**：

| 折 | 0 | 1 | 2 | 3 | 4 | 均值 |
|---|---|---|---|---|---|---|
| outer Log Loss | 0.035485 | 0.023987 | 0.022502 | 0.024828 | 0.025764 | 0.026513 ± 0.004612 |

- 实际训练 epoch：`[97, 104, 91, 91, 69]`，最佳 epoch 在 44–79 之间
- 训练集损失降到 0.0085–0.0112，而验证损失停在 0.023–0.027 → **明显的过拟合**
- 单折平均耗时 6.51 s（是 MLP 的 1.2 倍，因为要训 100+ epoch）

**解读**：线性模型能学到一点东西（0.0265 < 常数 0.0290），但差距很小。这本身是个结论：**MoA 预测的主要信号是非线性的**。另外注意第 0 折异常高（0.0355），原因是折 0 含有那个大药物组的全部阳性。

### 5.2 `mlp` —— 普通多层感知机

**设计动机**：表格数据的标准强基线，也是后续所有消融的载体。

**结构**（`src/models.py:40-64`）：

```python
class MLP(nn.Module):
    def __init__(self, n_in, n_out, hidden=1024, n_layers=3, dropout=0.3):
        super().__init__()
        blocks = []
        prev = n_in
        for _ in range(max(1, n_layers)):
            blocks.append(_weight_normed_linear(prev, hidden))   # WeightNorm
            blocks.append(nn.BatchNorm1d(hidden))
            blocks.append(nn.SiLU())
            blocks.append(nn.Dropout(dropout))
            prev = hidden
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(prev, n_out)
```

**WeightNorm 的实现**（`src/models.py:24-26`）：

```python
def _weight_normed_linear(n_in, n_out):
    """带 WeightNorm 的线性层 (torch>=2.x 使用 parametrizations 版本)"""
    return weight_norm(nn.Linear(n_in, n_out))
```

> 注意用的是 `torch.nn.utils.parametrizations.weight_norm`（新 API），而不是已废弃的 `torch.nn.utils.weight_norm`。

**参数量推导**（hidden=512，最优配置）：

| 层 | 权重 | 偏置 | BN | WeightNorm(g) |
|---|---|---|---|---|
| Linear(876→512) | 448,512 | 512 | 1,024 | 512 |
| Linear(512→512) | 262,144 | 512 | 1,024 | 512 |
| Linear(512→512) | 262,144 | 512 | 1,024 | 512 |
| Linear(512→206) | 105,472 | 206 | — | — |

合计 `1,083,086 + 1,536 = 1,084,622` ✓（WeightNorm 每个线性层额外引入一个 (out,) 的 `weight_g` 参数）

**训练细节**：
- 最优超参：`lr=1e-3, dropout=0.2, hidden=512`（搜索见 §6）
- 最大 80 epoch，patience=10，batch 512，AdamW(wd=1e-4)
- 实际 epoch：`[25, 27, 31, 26, 39]`，最佳 epoch 在 15–29

**训练曲线**（`results/figures/training_curves.png` 第 2 格）：

| 折 | epoch | 最佳@ | internal 最低 | 训练末损失 |
|---|---|---|---|---|
| 0 | 25 | 15 | 0.02114 | 0.01113 |
| 1 | 27 | 17 | 0.01967 | 0.01013 |
| 2 | 31 | 21 | 0.02161 | 0.00857 |
| 3 | 26 | 16 | 0.02052 | 0.01137 |
| 4 | 39 | 29 | 0.02273 | 0.00545 |

训练损失 0.005–0.011 vs 验证 0.020–0.023 → 有轻微过拟合，但比 `lr` 温和得多。

**结果**：OOF = **0.022019 ± 0.002039**，单折耗时 5.51 s。

### 5.3 `res_mlp` —— 残差多层感知机

**设计动机**：检验"更深 + 跳跃连接"能否带来增益。表格数据的特征交互通常是高阶的，残差结构有助于训练更深的网络。

**残差块**（`src/models.py:67-83`）：

```python
class ResidualBlock(nn.Module):
    """预激活残差块: x + BN(W2(act(BN(W1 x))))"""
    def __init__(self, dim, dropout):
        self.fc1 = _weight_normed_linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = _weight_normed_linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
    def forward(self, x):
        h = self.act(self.bn1(self.fc1(x)))
        h = self.drop(h)
        h = self.bn2(self.fc2(h))
        return self.act(x + h)          # 跳跃连接
```

**整体**（`src/models.py:86-110`）：输入投影 `Linear(876→1024)+BN+SiLU` → 2 个残差块 → 输出头。

**参数量推导**（hidden=1024）：

| 部分 | 参数 |
|---|---|
| stem: Linear(876→1024) + bias + BN + weight_g | 897,024 + 1,024 + 2,048 + 1,024 = 901,120 |
| 每个残差块: 2×(Linear 1024→1024) + 2×BN + 2×weight_g | 2×1,049,600 + 2×2,048 + 2×1,024 = 2,105,344 |
| 2 个块 | 4,210,688 |
| head: Linear(1024→206) | 211,150 |
| **合计** | **5,322,958** ✓ |

这是五个模型里**参数量最大**的（5.32 M），是 mlp 的 4.9 倍。

**训练细节**：
- 最优超参：`lr=5e-4, dropout=0.2, hidden=1024`
- 实际 epoch：`[17, 18, 19, 17, 19]`，最佳 epoch 在 7–9

**这里有个重要的信号**：

| 折 | epoch | 最佳@ | internal 最低 | 训练末损失 |
|---|---|---|---|---|
| 0 | 17 | **7** | 0.02121 | 0.00342 |
| 1 | 18 | **8** | 0.01978 | 0.00307 |
| 2 | 19 | **9** | 0.02190 | 0.00265 |
| 3 | 17 | **7** | 0.02055 | 0.00443 |
| 4 | 19 | **9** | 0.02026 | 0.00183 |

**最佳 epoch 只有 7–9，训练损失最终压到 0.0018–0.0044，而验证损失停在 0.0198–0.0219**——模型容量远超数据复杂度，是典型的"过早记住训练集"。早停把它救回来了，但这也说明 **5.3 M 参数对这个任务严重过剩**。

**结果**：OOF = **0.021697 ± 0.001985**，单折 4.92 s（最快，因为只训了 ~18 epoch）。

**解读**：比 mlp 好 0.0003（1.5%），但参数量是 4.9 倍。性价比不高。

### 5.4 `proj_1dcnn` —— 投影式一维卷积网络

**设计动机**：用卷积捕捉**特征之间的局部交互**。直接把 876 维表格喂给卷积没有意义（列顺序任意），所以先用全连接层把它投影成一个多通道序列，再在序列维度上卷积。

**结构**（`src/models.py:112-146`）：

```python
class Proj1DCNN(nn.Module):
    def __init__(self, n_in, n_out, channels=64, length=16, dropout=0.3):
        self.channels, self.length = channels, length
        self.proj = nn.Linear(n_in, channels * length)      # 876 -> 1024
        self.bn0 = nn.BatchNorm1d(channels * length)
        self.conv = nn.Sequential(
            nn.Conv1d(channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.SiLU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.SiLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(128, n_out)
    def forward(self, x):
        h = self.bn0(self.proj(x))
        h = h.view(-1, self.channels, self.length)   # (B, 1024) -> (B, 64, 16)
        h = self.conv(h)                             # (B, 128, 16)
        h = self.pool(h).squeeze(-1)                 # (B, 128)
        return self.head(self.drop(h))
```

**关键设计**：投影维度 `channels × length = 64 × 16 = 1024`，相当于表格模型的 `hidden_dim`。这也让超参搜索可以复用"hidden ∈ {512, 1024}"这个维度（512 = 32×16）。

**参数量推导**：

| 层 | 参数 |
|---|---|
| proj: Linear(876→1024) + bias | 898,048 |
| bn0 | 2,048 |
| Conv1d(64→128, k=3) + bias + BN | 24,704 + 256 |
| Conv1d(128→128, k=3) + bias + BN | 49,280 + 256 |
| head: Linear(128→206) | 26,574 |
| **合计** | **1,001,166** ✓ |

**训练细节**：
- 最优超参：`lr=1e-3, dropout=0.2, proj_channels=64, proj_length=16`
- 实际 epoch：`[44, 48, 49, 45, 45]`，最佳 epoch 在 34–39

| 折 | epoch | 最佳@ | internal 最低 | 训练末损失 |
|---|---|---|---|---|
| 0 | 44 | 34 | 0.02096 | 0.01367 |
| 1 | 48 | 38 | 0.01932 | 0.01262 |
| 2 | 49 | 39 | 0.02100 | 0.01290 |
| 3 | 45 | 35 | 0.02022 | 0.01353 |
| 4 | 45 | 35 | 0.02394 | 0.01409 |

注意：**训练损失（0.013）与验证损失（0.020）的差距是五个模型里最小的**，而且需要 45 epoch 才收敛——说明这个结构的有效容量最匹配任务复杂度。

**结果**：OOF = **0.021268 ± 0.001982**，单折 7.11 s，**五模型中最优**。

### 5.5 `direct_1dcnn` —— 直接一维卷积网络（结构对照）

**设计动机**：这是一个**受控对照实验**。如果特征列顺序携带真实的生物学邻接关系（比如相邻基因在同一通路），那么直接对原始 876 维序列做卷积应该有效。反之，它应该显著更差。

**结构**（`src/models.py:148-175`）：

```python
class Direct1DCNN(nn.Module):
    """把原始特征按列顺序当作一维序列直接卷积 (结构对照, 无生物学邻接假设)"""
    def __init__(self, n_in, n_out, dropout=0.3):
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3), nn.BatchNorm1d(32), nn.SiLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.SiLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.BatchNorm1d(128), nn.SiLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(128, n_out)
    def forward(self, x):
        h = x.unsqueeze(1)        # (B, 876) -> (B, 1, 876)
        h = self.conv(h)          # 876 -> 438 -> 219
        h = self.pool(h).squeeze(-1)
        return self.head(self.drop(h))
```

**没有投影层**——这是与 `proj_1dcnn` 的唯一本质区别。

**参数量推导**：

| 层 | 参数 |
|---|---|
| Conv1d(1→32, k=7) + bias + BN | 256 + 64 |
| Conv1d(32→64, k=5) + bias + BN | 10,304 + 128 |
| Conv1d(64→128, k=3) + bias + BN | 24,704 + 256 |
| head: Linear(128→206) | 26,574 |
| **合计** | **62,286** ✓ |

参数量只有 `proj_1dcnn` 的 6%，是五个模型里最轻的。

**训练细节**：
- 固定配置：`lr=1e-3, dropout=0.3`（作为对照，不参与调参）
- 实际 epoch：`[51, 80, 75, 80, 80]`——**三折跑满了 80 epoch 上限仍未早停**

| 折 | epoch | 最佳@ | internal 最低 | 训练末损失 |
|---|---|---|---|---|
| 0 | 51 | 45 | 0.02216 | 0.02124 |
| 1 | 80 | 80 | 0.02122 | 0.01972 |
| 2 | 75 | 65 | 0.02313 | 0.01947 |
| 3 | 80 | 75 | 0.02160 | 0.01919 |
| 4 | 80 | 77 | 0.02393 | 0.02077 |

训练损失（0.019–0.021）几乎等于验证损失（0.021–0.024）——**它根本没有过拟合，而是学不动**。

**结果**：OOF = **0.023276 ± 0.002545**，单折 **71.82 s**（比 mlp 慢 13 倍）。

**解读**：这是整个报告里最干净的一个对照结论。

| 对比 | `direct_1dcnn` | `proj_1dcnn` |
|---|---|---|
| OOF | 0.023276 | 0.021268 |
| 参数量 | 62 K | 1.00 M |
| 单折耗时 | 71.8 s | 7.1 s |
| 收敛情况 | 3/5 折跑满 80 epoch | 45 epoch 稳定收敛 |

**结论：原始特征列顺序不含生物学邻接信息**。直接卷积既学不好（0.0233 vs 0.0213，差 9.4%），又慢 10 倍。必须先做全连接投影，把特征重排成有意义的序列，卷积才有用。

---

## 6. 超参搜索

对 `mlp`、`res_mlp`、`proj_1dcnn` 做 4 组配置 × 5 折 = 60 次搜索训练（`tune_model`，`src/train_main.py:76-134`）。搜索时用较短的预算（30 epoch，patience=5）以控制成本。

**搜索网格**（`HPARAM_GRID`，`src/train_main.py:36-61`）：

```python
"mlp": [
    {"lr": 1e-3, "dropout": 0.2, "hidden": 512},
    {"lr": 1e-3, "dropout": 0.4, "hidden": 1024},
    {"lr": 5e-4, "dropout": 0.2, "hidden": 1024},
    {"lr": 5e-4, "dropout": 0.4, "hidden": 512},
],
"res_mlp": [ 同上 ],
"proj_1dcnn": [
    {"lr": 1e-3, "dropout": 0.2, "proj_channels": 64, "proj_length": 16},  # 投影 1024
    {"lr": 1e-3, "dropout": 0.4, "proj_channels": 32, "proj_length": 16},  # 投影 512
    {"lr": 5e-4, "dropout": 0.2, "proj_channels": 32, "proj_length": 16},
    {"lr": 5e-4, "dropout": 0.4, "proj_channels": 64, "proj_length": 16},
],
```

这是 lr × dropout × 容量 的 **2×2×2 部分因子设计**（取 4/8），每个水平出现两次。

**搜索结果**（`results/tables/hparam_tuning.csv`，5 折 internal 均值）：

| 模型 | cfg | 参数 | internal Log Loss |
|---|---|---|---|
| **mlp** | **0** | lr=1e-3, drop=0.2, hidden=512 | **0.021156** ← 最优 |
| | 2 | lr=5e-4, drop=0.2, hidden=1024 | 0.021459 |
| | 1 | lr=1e-3, drop=0.4, hidden=1024 | 0.021532 |
| | 3 | lr=5e-4, drop=0.4, hidden=512 | 0.022516 |
| **res_mlp** | **2** | lr=5e-4, drop=0.2, hidden=1024 | **0.020739** ← 最优 |
| | 0 | lr=1e-3, drop=0.2, hidden=512 | 0.020804 |
| | 1 | lr=1e-3, drop=0.4, hidden=1024 | 0.020869 |
| | 3 | lr=5e-4, drop=0.4, hidden=512 | 0.020885 |
| **proj_1dcnn** | **0** | lr=1e-3, drop=0.2, 投影 1024 | **0.021358** ← 最优 |
| | 1 | lr=1e-3, drop=0.4, 投影 512 | 0.021889 |
| | 2 | lr=5e-4, drop=0.2, 投影 512 | 0.023508 |
| | 3 | lr=5e-4, drop=0.4, 投影 1024 | 0.023675 |

**三个观察**：

1. **`dropout=0.2` 在三个模型里都是最优**——这个任务的标签噪声大、样本少，但过度正则化反而伤害性能。
2. **`res_mlp` 的四个配置极差只有 0.00015**（0.020739–0.020885），说明它对超参不敏感；而 `proj_1dcnn` 的极差达 0.0023，对 `lr` 特别敏感（5e-4 明显劣于 1e-3）。
3. **`hidden` 维度的影响小于 `lr`**。mlp 的最优是 512（小），res_mlp 的最优是 1024（大），没有一致规律。

> 一个诚实的说明：`proj_1dcnn` 的搜索空间最初只有 lr × dropout 两维（因为该结构没有 `hidden_dim`）。审计指出这不符合规范后，补上了"投影规模"维度（512/1024），重跑后最优配置不变（仍是 lr=1e-3, dropout=0.2, 投影 1024），成绩保持 0.021268。

---

## 7. 主结果汇总与解读

`results/tables/main_models_comparison.csv`（全部在 `folds_drug_group` + `base` 特征上）：

| 模型 | 参数量 | 五折 outer | OOF Log Loss | 单折耗时 | 最优超参 |
|---|---|---|---|---|---|
| **`proj_1dcnn`** | 1,001,166 | 0.021269 ± 0.001982 | **0.021268** | 7.11 s | lr=1e-3, drop=0.2, 1024 |
| `res_mlp` | 5,322,958 | 0.021697 ± 0.001985 | 0.021697 | 4.92 s | lr=5e-4, drop=0.2, 1024 |
| `mlp` | 1,084,622 | 0.022019 ± 0.002039 | 0.022019 | 5.51 s | lr=1e-3, drop=0.2, 512 |
| `direct_1dcnn` | 62,286 | 0.023276 ± 0.002545 | 0.023276 | 71.82 s | lr=1e-3, drop=0.3 |
| `lr` | 180,662 | 0.026513 ± 0.004612 | 0.026531 | 6.51 s | lr=1e-2, wd=1e-2 |
| *`base_rate`* | 0 | 0.028985 ± 0.009768 | *0.028984* | — | 常数基线 |

**逐折明细**：

| 模型 | 折 0 | 折 1 | 折 2 | 折 3 | 折 4 |
|---|---|---|---|---|---|
| `proj_1dcnn` | 0.024894 | 0.020985 | 0.019035 | 0.021351 | 0.020078 |
| `res_mlp` | 0.025032 | 0.021225 | 0.019124 | 0.022475 | 0.020632 |
| `mlp` | 0.025487 | 0.021362 | 0.019142 | 0.022224 | 0.021880 |
| `direct_1dcnn` | 0.028141 | 0.022171 | 0.021102 | 0.023355 | 0.021611 |
| `lr` | 0.035485 | 0.023987 | 0.022502 | 0.024828 | 0.025764 |
| *`base_rate`* | *0.048492* | *0.024453* | *0.023665* | *0.024904* | *0.023411* |

### 解读一：折 0 是所有模型的共同难点

**所有模型的折 0 损失都明显高于其他折**（0.0249–0.0355 vs 0.0190–0.0230）。原因在 §1.4：折 0 独占了那个 718 条药物组的全部样本，因此 `proteasome_inhibitor`（98.9% 阳性在此）和 `nfkb_inhibitor`（86.3%）在训练集里几乎见不到阳性。常数基线在折 0 上甚至高达 **0.0485**，是其他折的两倍。

这不是模型问题，是**分组划分的固有代价**。任何声称在 grouped CV 上拿到极低分的实验，都应该先检查这一折。

### 解读二：`proj_1dcnn` 赢，但赢得很少

0.021268 vs `mlp` 的 0.022019，**只差 3.4%**。而它的参数量只有 `res_mlp` 的 1/5。

更值得注意的是 `res_mlp`：5.32 M 参数，最佳 epoch 只有 7–9，训练损失 10 个 epoch 就压到 0.003——**严重过拟合，早停救了它**。这说明堆参数在这个任务上没有回报。

### 解读三：`direct_1dcnn` 的失败比 `proj_1dcnn` 的成功更有信息量

两者的唯一区别是有没有全连接投影层，结果差了 9.4% 且慢了 10 倍。这直接证明了**原始特征列顺序是任意的**，卷积必须先在有意义的表示空间里做。

### 解读四：线性模型打不过非线性，但差距没有想象中大

`lr` 0.0265 vs `mlp` 0.0220，**深度学习只好了 17%**。考虑到 MoA 标签的极度不均衡和 34% 的全零样本，这说明**大部分预测能力来自对标签先验的建模**，而非复杂的特征交互。

---

## 8. 三类消融实验

所有消融固定普通 `mlp` 的最优超参（`lr=1e-3, dropout=0.2, hidden=512`），从主结果表自动读取（`load_best_mlp_cfg`，`src/run_ablations.py:29-48`）。

### 8.1 特征组合消融

6 组配置 × 5 折 = 30 次训练（`ablation_features`，`src/run_ablations.py:50-83`）。

| 特征配置 | 维度 | 五折 outer | OOF Log Loss | Δ vs base |
|---|---|---|---|---|
| `base_pca_stats` | 953 | 0.021369 ± 0.001864 | **0.021368** | **−0.000650** |
| `base_stats` | 888 | 0.021451 ± 0.001902 | 0.021451 | −0.000568 |
| `base_pca` | 941 | 0.021584 ± 0.001987 | 0.021583 | −0.000435 |
| `only_c` | 104 | 0.021745 ± 0.002365 | 0.021745 | −0.000274 |
| `only_g` | 776 | 0.021961 ± 0.002162 | 0.021961 | −0.000058 |
| `base` | 876 | 0.022019 ± 0.002039 | 0.022019 | 0.000000 |

**解读**：

1. **旧流程里特征工程的边际收益极小**：最好的配置只比 base 好 **0.00065（3.0%）**。PCA + 统计量加起来带来的增益，不到模型结构差异（`proj_1dcnn` vs `mlp`，0.00075）的一半。
2. **`only_c`（104 维）几乎追平 `base`（876 维）**：只用 100 个细胞活力特征就达到 0.021745，比全量基因表达只差 0.00027。这是个**很强的信号**——**细胞活力特征的信息密度远高于基因表达**。
3. **`only_g`（776 维）几乎不比 base 差**（差 0.000058），说明基因特征本身信息冗余度极高（呼应 §3.3：要 549 个主成分才覆盖 95% 方差）。
4. **PCA 和统计量确实有用但很微弱**：`base_pca_stats` 比 `base` 好 0.00065，主要来自 stats（`base_stats` 单独就贡献 0.00057）。

**结论**：这 772 个基因特征虽然维度高，但**信息高度冗余且噪声大**；行级统计量（均值/方差/偏度等）提供了一种"去噪后的摘要"，比原始特征更有效。

> **补充复核（2026-12-17）**：在固定五折、固定 MLP 的受控对比中，旧流程“先 StandardScaler → 再 PCA → 保留原始特征 + PCA + 统计”不是最佳。直接对原始 g-/c- 做 PCA（50+15 个主成分），只保留 PCA 分量 + 条件 one-hot，OOF 从旧最佳 0.021368 降到 0.021239（full SVD，seed 42）；在 D+ 五折上从 0.021330 降到 0.020422（randomized SVD）。这说明 PCA 并非没增益，而是旧流程的标准化和保留原始高维特征抵消了收益。详见 `PREPROCESSING.md`。

### 8.2 分折策略对照

用 `base` + `mlp`，分别在药物分组和随机划分上跑 5 折（`ablation_splits`，`src/run_ablations.py:118-149`）。

| 划分 | 五折 outer | OOF Log Loss | Δ vs drug_group |
|---|---|---|---|
| `drug_group` | 0.022019 ± 0.002039 | 0.022019 | 0.000000 |
| `random` | **0.017483 ± 0.000256** | **0.017483** | **−0.004536** |

**这是整份报告最重要的结果**：

- 随机划分比药物分组**低 0.00454（20.6%）**；
- 随机划分的五折标准差只有 0.000256，是药物分组（0.002039）的 **1/8**——因为随机划分下每折的标签分布几乎一样；
- 这 20.6% 的差距**主要来自同药记录重叠**：随机划分下同一药物会同时出现在训练和验证集。它衡量的是“同药新条件”场景，不能直接等同于“新药物外推”的差距。

**这意味着**：如果目标是新药物外推，随机划分会系统性高估；如果目标本来就是同药新条件，随机划分反而更贴近。本项目坚持用 `folds_drug_group` 作为新药物外推的主结果。

> **对照口径说明**：该对照复用了按药物分组折拟合的预处理缓存，因此严格来说还混入了预处理差异；这里的 20.6% 应理解为“同药重叠为主、叠加预处理差异”的综合差距。更干净的对照需要为随机折单独拟合预处理器。

### 8.3 多任务辅助标签消融

对比"仅 206 评分标签" vs "206 + 402 非评分标签联合 BCE"（`ablation_multitask`，`src/run_ablations.py:151-199`）。

联合训练时，模型输出 608 维，损失对全部 608 列算，但**早停和评估只取前 206 列**（`src/common.py:211-217`）。

| 任务设置 | 输出维度 | 五折 outer | OOF Log Loss | Δ vs 单任务 |
|---|---|---|---|---|
| 仅 206 评分标签 | 206 | 0.022019 ± 0.002039 | 0.022019 | 0.000000 |
| 206 + 402 非评分 | 608 | 0.021845 ± 0.002262 | **0.021845** | **−0.000174** |

**解读**：多任务只好了 **0.00017（0.8%）**，基本可以忽略。虽然统计上略优（更好的配置已保存 OOF 与测试预测供融合备用），但这个增益远小于模型结构或分折策略带来的差异。

**为什么没用**：402 个非评分标签本身极其稀疏（大部分阳性数为个位数），它们提供的辅助信号被噪声淹没；而且这些标签与 206 个评分标签高度相关，没有提供真正的新信息。

### 8.4 显式标签关系融合与 α 校准

用同一套 MLP 骨干和 seed 42，在 `drug_group`、D+ 和 E 三套划分上各训练五折。直接头输出 206 个评分概率，辅助头输出 402 个非评分概率。辅助概率经可学习的 402 → 206 线性层和 sigmoid 变成间接评分概率，再以 `p_final = α × p_direct + (1 − α) × p_indirect` 融合。训练时固定 α = 0.8，融合、直接、间接和辅助四项 BCE 的权重依次为 1、0.5、0.5、1。

**校准方法。** 复用 15 个检查点，每折只在 `internal_val` 上选择使 206 标签 Log Loss 最小的 α，再将该权重用于本折 `outer_val` 和测试集。下表的 α 是各划分五折的均值。

| 划分 | 旧版 608 列联合 BCE | 直接分支 | 间接分支 | 固定 α = 0.8 | 校准后融合 | 平均 α |
|---|---:|---:|---:|---:|---:|---:|
| `drug_group` | 0.021845 | 0.022779 | 0.032270 | 0.022293 | 0.021848 | 0.927 |
| D+ | 0.020959 | 0.022623 | 0.031233 | 0.021679 | 0.021262 | 0.892 |
| E | 0.018849 | 0.020533 | 0.030589 | 0.020054 | 0.019535 | 0.906 |

**结果。** 15 个外层折均有改善，α 的取值为 0.848–0.958。三套划分的 OOF Log Loss 相对固定权重分别下降 2.0%、1.9% 和 2.6%。校准后的融合在三套划分都优于自身的直接分支，在 `drug_group` 上与旧版数值接近，在 D+ 和 E 上仍落后。

**损失来源与解释。** 按 OOF 正负标签拆分，调高 α 后三套划分的正标签损失都上升，但负标签损失的下降抵消了这部分增量。例如，`drug_group` 的负标签平均预测概率从固定权重下的 0.00612 降至 0.00432，旧版为 0.00394。对这批模型而言，较小权重的间接分支有互补信息，较大权重则给大量负标签分配了过高的概率。

旧版评分头直接利用完整的共享表示，402 个辅助标签提供训练监督。显式版的间接路径依赖 402 个辅助预测概率及其线性映射，可能损失评分任务所需的信息。同时，融合损失与间接损失也改变了流向共享骨干和辅助头的梯度，三套划分的新直接分支本身均弱于旧版。这次比较同时改变了结构、训练损失和早停指标，且仅覆盖 MLP 的一个种子，尚无法单独估计关系层的影响。

**复现。** 先运行 `python src/train_aux_sweep.py --seeds 42 --models mlp --fusion-alpha 0.8`，再运行 `python src/calibrate_aux_alpha.py`。[原始融合结果](results/aux_fusion/seed42/oof_losses_21.csv) · [校准汇总](results/aux_fusion/seed42/alpha_calibration/summary.csv) · [逐折指标与提交文件](results/aux_fusion/seed42/alpha_calibration)。

### 8.5 五折数据量加权与损失函数对照

#### 8.5.1 五折数据量加权

**OOF 不能加权。** OOF 是每条样本只当一次 `outer_val` 的预测拼接，每条样本只有一个预测，不存在“五个模型平均”。能加权的是**最终测试集预测**：5 折模型各自预测测试集，再按每折训练样本数加权。

三套划分的权重范围：

| 划分 | 5 折 `n_fit` | 5 折 `n_outer` | `w_fit` 范围 | `w_outer` 范围 |
|---|---|---|---|---|
| `drug_group` | 13,169 / 13,168 / 13,169 / 13,169 / 13,169 | 4,389 / 4,390 / 4,390 / 4,389 / 4,390 | 0.199988–0.200003 | 0.199973–0.200018 |
| `D+` | 14,046 / 14,045 / 14,047 / 14,044 / 14,046 | 4,390 / 4,389 / 4,389 / 4,390 / 4,390 | 0.199977–0.200020 | 0.199973–0.200018 |
| `E` | 14,037 / 14,092 / 14,075 / 14,019 / 14,009 | 4,400 / 4,333 / 4,354 / 4,424 / 4,437 | 0.199467–0.200649 | 0.197421–0.202160 |

主口径按 `n_fit` 加权。以 `proj_1dcnn` 为例：`drug_group` 加权测试预测与等权预测最大差 **9.66e-6**、平均差 2.4e-8；`D+` 最大差 **2.26e-5**；`E` 最大差 **7.48e-4**、平均差 1.5e-6、约 **32.3%** 元素差超过 `1e-6`。E 的折大小差异最大，所以权重差异也最明显。测试集没有标签，无法用 test loss 判断加权版更好；若目标是提升 ensemble，应使用 OOF 表现加权或交叉拟合权重。

**OOF 206 已经等于按 `n_outer` 加权的 fold 均值**（21/21 个模型-划分组合）；简单 `fold_mean` 只是未加权诊断量：在 `drug_group` 和 `D+` 上和 OOF 差约 `1e-7`，在 E 上差约 `5e-6`。加权提交保存在 `results/fold_weighting/<split>/proj_1dcnn/submission_weighted_fit.csv`。

#### 8.5.2 损失函数对照（`proj_1dcnn`）

模型固定为当前最优 `proj_1dcnn`，沿用锁定配置；4 种损失 × 3 划分 × 3 种子 = 36 run（180 次训练，约 20.8 分钟）。**早停、最佳 epoch、OOF 仍使用未加权的 206 列 Log Loss**，只改变训练损失：

- **普通 BCE**：标准 `BCEWithLogitsLoss`，硬目标 0/1；
- **标签平滑 ε=0.1**：目标 `y' = y(1−ε) + ε/2`（正例 0.95、负例 0.05），评估仍用硬标签；
- **类别加权**：每折仅在 `fit` 上统计阳性数，`w_j = clip((n_neg/n_pos)^0.5, 1, 150)`，`pos=0` 的标签权重为 1；
- **两者结合**：软目标 + 正类权重。

| 划分 | 普通 BCE | 标签平滑 ε=0.1 | 类别加权 | 两者结合 |
|---|---:|---:|---:|---:|
| `drug_group` | **0.021459 ± 0.000202** | 0.061114 ± 0.000547 | 0.026044 ± 0.000101 | 0.066639 ± 0.001249 |
| D+ | **0.021271 ± 0.000069** | 0.061253 ± 0.000456 | 0.024670 ± 0.000073 | 0.065680 ± 0.000864 |
| E | **0.019045 ± 0.000034** | 0.060456 ± 0.000776 | 0.022694 ± 0.000134 | 0.069366 ± 0.000856 |

206 列 OOF，3 seeds 均值 ± 标准差。**三个变体在全部 9 个比较（3 划分 × 3 种子）里都比普通 BCE 差**：标签平滑 0/9、类别加权 0/9、两者结合 0/9；平均 Δ 分别为 +0.040349、+0.003877、+0.046636。203 列诊断口径结论相同。

**为什么变差**：标签平滑把阴性样本平均预测概率从 0.004 推到 0.050，对硬标签评估，负例 BCE 从约 0.004 变成约 0.051，所以 OOF 从 0.021 恶化到 0.061 量级。类别加权确实改善极稀有标签（阳性数 ≤5 的 2 个标签 2/2 改善），但 206 个标签中只有 38 个改善、168 个变差；阳性样本平均预测概率从 0.062 抬到 0.090，整体校准变差。两者结合最差。

**结论**：普通 BCE 仍是当前任务的最佳选择；标签平滑和类别加权分别对应“目标与评估不一致”和“代价敏感目标与列平均 BCE 不一致”，不应为了官方 Log Loss 使用。完整记录见 `LOSS_AND_WEIGHTING.md`。

**复现。** `python tools/fold_weighting.py`；`python src/train_loss_experiments.py --model proj_1dcnn --out-dir results/loss_experiments`；`python tools/plot_loss_experiments.py`。[五折加权汇总](results/fold_weighting/summary.csv) · [损失对照汇总](results/loss_experiments/summary_mean.csv) · [校准诊断](results/loss_experiments/calibration.csv)。

### 8.6 Muon 优化器对照（3 折 vs 4+1 协议）

**设置。** 把 7 个模型的优化器从 AdamW 换成 Muon（2D 权重用 Nesterov 动量 + 5 步 Newton-Schulz 正交化；bias/BN 用 AdamW），在 3 折协议与 4+1 协议下各完整训练 7 模型 × 3 划分 × 5 折（每协议 105 次训练，共 210 次，约 160 分钟；两协议并行时墙钟约 84 分钟）。Muon lr 按模型在 `drug_group` 3 折协议上试点选择（`lr` 0.05、`mlp` 0.02、`res_mlp` 0.001、`proj_1dcnn` 0.05、`direct_1dcnn` 0.005、`clustered_branch_1dcnn` 0.01、`deepinsight_2dcnn` 0.02）；`adam_lr=1e-3`、`weight_decay=0`、`momentum=0.95`、`ns_steps=5`。

**汇总（21 个 OOF 均值）：**

| 协议 | AdamW 206 均值 | Muon 206 均值 | Δ 206 | Muon 更好 | AdamW 203 均值 | Muon 203 均值 | Δ 203 | Muon 更好 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 折 | 0.022113 | 0.022475 | +0.000362 | 11/21 | 0.020614 | 0.021069 | +0.000455 | 9/21 |
| 4+1 | 0.020952 | 0.021341 | +0.000389 | 11/21 | 0.019970 | 0.020478 | +0.000508 | 10/21 |

**按模型平均 Δ206（Muon − AdamW，3 个划分平均）：**

| 模型 | 3 折 Δ206 | 4+1 Δ206 | 3 折 Δ203 | 4+1 Δ203 | 结论 |
|---|---:|---:|---:|---:|---|
| `clustered_branch_1dcnn` | **−0.001100** | **−0.001042** | −0.000910 | −0.000876 | Muon 明显更好 |
| `direct_1dcnn` | **−0.000843** | **−0.000685** | −0.000399 | −0.000335 | Muon 更好 |
| `deepinsight_2dcnn` | **−0.000797** | **−0.000565** | −0.000470 | +0.000026 | Muon 更好（4+1 的 E 略差） |
| `proj_1dcnn` | +0.000023 | **−0.000263** | +0.000103 | −0.000029 | 3 折持平；4+1 Muon 略好 |
| `mlp` | +0.000945 | +0.000986 | +0.000855 | +0.000750 | AdamW 更好 |
| `res_mlp` | +0.001822 | +0.002335 | +0.001832 | +0.002024 | AdamW 明显更好 |
| `lr` | +0.002484 | +0.001955 | +0.002170 | +0.001993 | AdamW 明显更好 |

**结论。** Muon 不是全面更好：它明显帮助 `clustered_branch_1dcnn`、`direct_1dcnn`、`deepinsight_2dcnn`（3 折下平均 −0.0011 / −0.0008 / −0.0008），4+1 下 `proj_1dcnn` 也略好（−0.00026）；但 `lr`、`mlp`、`res_mlp` 上明显不如 AdamW（+0.001 到 +0.0025），拉高整体均值。MLP/ResMLP 上 Muon 收敛过快、易过拟合；LR 只有单个权重矩阵，Muon 没有优势。4+1 协议在两套优化器下都更低（−0.00116 / −0.00114），但仍是同折早停的乐观口径。按“四折好就训四折”的规则，Muon 版采用 4+1；两套均完整训练并保留。完整表见 `MUON.md`，输出在 `results/muon_sweep/`。

**复现。** `python src/train_muon_sweep.py --protocol three|valtest ...`；`python tools/analyze_muon.py`。

### 8.7 最终基模 HANDOFF 版本（3 折对照版）：最佳参数 + 953 维 + 0.001 标签平滑

> **2026-12-21 更新**：最终协议已改为 **4+1 + `drug_group`**，见 §8.8；本节保留 3 折协议下的对照分析，其权重仍在标签 `final-handoff-v1-weights` 中。

**设置。** 按“所有模型用最好的参数、用消融里最好的输入维度、用 0.001 标签平滑”统一训练：7 模型 × `folds_drug_group` 三角色五折（35 次训练，约 11.5 分钟），输入 `base_pca_stats` **953 维**，训练损失 `WeightedSmoothedBCE(smoothing=0.001)`；早停/OOF/测试仍用硬标签 206 列 BCE。两个新 CNN 的 953 维按 `[g,c,pca_g,pca_c,stats,cond]` 输入，额外 81 维拼到分类头。

**参数复核（953 维 + 0.001 平滑下 baseline vs HPO best）。** HPO 参数原本在 876 维、无平滑时选择；换到最终设置后重新复核：

| 模型 | baseline 206 | HPO best 206 | 最终选择 | 最终 206 | 最终 203 |
|---|---:|---:|---|---:|---:|
| `lr` | 0.026681 | **0.026149** | HPO `lr=3e-2` | **0.026149** | 0.023823 |
| `mlp` | **0.021570** | 0.021592 | HPO `hidden=256` | 0.021592 | **0.019457** |
| `res_mlp` | **0.021334** | 0.021524 | baseline | **0.021334** | 0.019443 |
| `proj_1dcnn` | 0.021372 | 0.021372 | baseline | 0.021372 | 0.019365 |
| `direct_1dcnn` | 0.023184 | **0.023148** | HPO `dropout=0.1` | **0.023148** | 0.020652 |
| `clustered_branch_1dcnn` | **0.021567** | 0.021645 | baseline `dropout=0.2` | **0.021567** | 0.019134 |
| `deepinsight_2dcnn` | 0.021474 | **0.021404** | HPO `kernel_size=5` | **0.021404** | 0.018979 |

- `mlp` 的 baseline 206 仅低 2.2e-5（噪声内），但 203 差 0.000246，故保留 HPO `hidden=256`。
- **重要发现**：`res_mlp` 与 `clustered` 的 HPO 收益在最终设置下不再成立，回到 baseline；`lr`/`mlp`/`direct`/`deepinsight` 保留 HPO。

**最终版 vs 原始锁定版：**

| 模型 | 原始 206 | 最终 206 | Δ 206 | 原始 203 | 最终 203 | Δ 203 |
|---|---:|---:|---:|---:|---:|---:|
| `res_mlp` | 0.021697 | **0.021334** | −0.000363 | 0.019469 | 0.019443 | −0.000026 |
| `proj_1dcnn` | 0.021268 | 0.021372 | +0.000103 | 0.019317 | 0.019365 | +0.000048 |
| `deepinsight_2dcnn` | 0.023399 | **0.021404** | −0.001995 | 0.020635 | 0.018979 | −0.001655 |
| `clustered_branch_1dcnn` | 0.023606 | **0.021567** | −0.002039 | 0.021279 | 0.019134 | −0.002146 |
| `mlp` | 0.022019 | **0.021592** | −0.000427 | 0.019821 | 0.019457 | −0.000364 |
| `direct_1dcnn` | 0.023276 | **0.023148** | −0.000128 | 0.020589 | 0.020652 | +0.000063 |
| `lr` | 0.026531 | **0.026149** | −0.000382 | 0.024406 | 0.023823 | −0.000583 |
| **均值** | **0.023114** | **0.022366** | **−0.000747** | **0.020788** | **0.020122** | **−0.000666** |

- 6/7 个模型 206 改善；唯一变差的是 `proj_1dcnn`（+0.000103）。
- 最终版最低 206 是 `res_mlp` **0.021334**；但**原始最优单模型 `proj_1dcnn` 0.021268 仍是全局最低**。最终版没有超过它，但把 7 模型平均拉低 0.00075，并显著提升两个新 CNN。

**特征 vs 平滑（2×2，OOF 206）：**

| 模型 | 876, ε=0 | 876, ε=0.001 | 953, ε=0 | 953, ε=0.001 |
|---|---:|---:|---:|---:|
| `proj_1dcnn` | **0.021268** | 0.021312 | 0.021489 | 0.021372 |
| `mlp` | 0.022019 | 0.021723 | 0.021692 | **0.021592** |

- `proj_1dcnn`：953 维单独用更差，0.001 平滑单独用也略差，合用 0.021372；**“953 维最好”是模型相关的**。
- `mlp`：953 维与 0.001 平滑都单独改善，合用近似可加。
- 0.001 平滑是极轻正则；与 ε=0.1 的严重恶化（0.061 量级）不同。

**HANDOFF 交付包。** `handoff/base_models/`：`oof_<model>.npy`（21,948×206，行序 = folds）、`test_<model>.npy`（3,982×206，行序 = submission，5 折等权，ctl 置 0）、`oof_stack.npy`/`test_stack.npy`（7×…）、`oof_sig_id.npy`/`test_sig_id.npy`/`test_is_trt.npy`、`summary.csv`、`fold_metrics.csv`、`configs.json`、`metrics_<model>.json`、`manifest.json`、`README.md`。数组约 300 MB 留在本地并 gitignore；文档/配置/manifest 入库。契约：OOF 只能用于评估/集成权重，不能再用它早停/调参；测试无标签；与 E/4+1/Muon/主动学习/63 OOF 不可混比；单 seed 42。

**复现。** `python src/train_final_handoff.py --models all --config-set final --smoothing 0.001 --out-dir results/final_handoff --handoff-dir handoff/base_models`；`python tools/check_final_effects.py`。完整记录见 `FINAL_HANDOFF.md`、`handoff/base_models/README.md`，汇总在 `results/final_handoff/`。

### 8.8 最终协议更新（4+1 + drug_group，v2）

> **2026-12-21 再次更新**：最终协议已改为 **E + 4+1**，见 §8.9；本节保留 4+1 + drug_group 版本作为历史对照，其权重在标签 `final-handoff-v2-4plus1`。

**协议与选择。** 协议为 **4+1 + `drug_group`**：每轮 `fit` 4 折（80%），`val+test` 1 折；早停、最佳 epoch、打分都用这一折。每模型比较 4 个候选并按 206 列 OOF 选最佳：

| 模型 | `adamw_953_sm` | `muon_953_sm` | `adamw_876` | `muon_876` | 选中 |
|---|---:|---:|---:|---:|---|
| `lr` | **0.023559** | 0.025837 | 0.023667 | 0.025809 | `adamw_953_sm` |
| `mlp` | **0.020506** | 0.020567 | 0.020534 | 0.021624 | `adamw_953_sm` |
| `res_mlp` | **0.020097** | 0.022386 | 0.020211 | 0.022543 | `adamw_953_sm` |
| `proj_1dcnn` | 0.020540 | **0.020391** | 0.020790 | 0.020398 | `muon_953_sm` |
| `direct_1dcnn` | 0.022321 | **0.021367** | 0.022249 | 0.021768 | `muon_953_sm` |
| `clustered_branch_1dcnn` | 0.020328 | **0.020287** | 0.023026 | 0.021976 | `muon_953_sm` |
| `deepinsight_2dcnn` | **0.020099** | 0.020233 | 0.022220 | 0.021034 | `adamw_953_sm` |

- **7/7 模型都选中 953 维 + 0.001 平滑**；`adamw_876` / `muon_876` 没有在任何模型上胜出。
- 优化器：AdamW 4 个（`lr`、`mlp`、`res_mlp`、`deepinsight`），Muon 3 个（`proj_1dcnn`、`direct_1dcnn`、`clustered_branch_1dcnn`）。

**最终结果（4+1 + drug_group）：**

| 模型 | 优化器 | 最终 206 | 最终 203 |
|---|---|---:|---:|
| `res_mlp` | AdamW | **0.020097** | 0.019145 |
| `deepinsight_2dcnn` | AdamW | **0.020099** | 0.018909 |
| `clustered_branch_1dcnn` | Muon | **0.020287** | 0.019316 |
| `proj_1dcnn` | Muon | **0.020391** | 0.018956 |
| `mlp` | AdamW | **0.020506** | 0.019107 |
| `direct_1dcnn` | Muon | **0.021367** | 0.020140 |
| `lr` | AdamW | **0.023559** | 0.022782 |
| **均值** | — | **0.020901** | **0.019765** |

**同协议对比：**

| 版本 | 均值 206 | 均值 203 | 说明 |
|---|---:|---:|---|
| 4+1 AdamW 876（既有 `valtest_sweep`） | 0.021814 | 0.020339 | 4+1 基线 |
| 4+1 AdamW 953+0.001（final 配置） | 0.021064 | 0.019781 | 仅换特征/平滑 |
| **4+1 最终（按模型选 AdamW/Muon）** | **0.020901** | **0.019765** | 本交付包 |
| 3 折最终（953+0.001） | 0.022366 | 0.020122 | 非 4+1，不可混比 |
| 3 折原始（876） | 0.023114 | 0.020788 | 主结果口径 |

- 4+1 最终比 4+1 AdamW 876 低 **0.000913**（特征/平滑约 0.000750，优化器选择约 0.000163）；比 3 折最终低 **0.001465**，但包含协议乐观与优化器选择，不能当纯模型提升。
- **口径警告**：4+1 用评分折早停，OOF 是乐观上界；每模型在 4 候选上按同一 OOF 选最佳，选择也偏乐观；不能与 3 折主结果、E 划分、3 折 Muon、主动学习、63 OOF 直接混比。

**HANDOFF 包。** `handoff/base_models/` 已覆盖为 4+1 版本：35 个权重（约 172.5 MiB）+ 5 个 transformers（约 11.9 MiB）+ `best_config.json`（每模型 4 候选分数与最终选择）+ `configs.json` + `inference.py` + `summary.csv` + `manifest.json` + `README.md`；OOF/test 数组约 300 MB 本地保留并 gitignore。`inference.py` 已验证 7 个模型与 `test_<model>.npy` 最大绝对差为 0。完整记录见 `FINAL_HANDOFF.md` 与 `handoff/base_models/README.md`。

**复现。** `python src/train_final_handoff.py --protocol valtest --optimizer adamw|muon --models all --config-set final --smoothing 0.001 ...`；`python tools/build_final_4plus1_handoff.py`；`python handoff/base_models/inference.py`。

### 8.9 最终协议更新（E + 4+1，v3）：HANDOFF 覆盖版

**协议与 E 划分。** 最终协议改为 **E 划分 + 4+1**：E 是混合划分（3,280 个小药物整组；8 个大药物按记录摊到 5 折；记录级 fit 同药重叠 7.60%、训练池 9.67%；阳性级 fit 13.08%、训练池 17.92%；10/206 标签受影响）；4+1 用 4 折训练（80%）、1 折同时做验证+测试。E 的 953 维特征按 E 的 4 折 fit 重新拟合（`results/features_E`），不能复用 drug_group 缓存。每模型比较 4 个候选：AdamW/Muon ×（953 `base_pca_stats`+0.001 平滑 / 876 `base` 无平滑）。

**候选与选择（E + 4+1，206 OOF）：**

| 模型 | `adamw_953_sm` | `muon_953_sm` | `adamw_876` | `muon_876` | 选中 |
|---|---:|---:|---:|---:|---|
| `lr` | **0.021496** | 0.023363 | 0.021544 | 0.023455 | `adamw_953_sm` |
| `mlp` | **0.017847** | 0.018173 | 0.017886 | 0.018828 | `adamw_953_sm` |
| `res_mlp` | 0.018009 | 0.020060 | **0.017998** | 0.020189 | `adamw_876` |
| `proj_1dcnn` | 0.017968 | **0.017942** | 0.017986 | 0.017944 | `muon_953_sm` |
| `direct_1dcnn` | 0.020145 | **0.019121** | 0.020112 | 0.019477 | `muon_953_sm` |
| `clustered_branch_1dcnn` | **0.017961** | 0.018107 | 0.020690 | 0.019533 | `adamw_953_sm` |
| `deepinsight_2dcnn` | **0.017874** | 0.018142 | 0.018476 | 0.018854 | `adamw_953_sm` |

- 6/7 模型选中 953+0.001；只有 `res_mlp` 选中旧 876（0.017998 vs 0.018009，差 1.1e-5）。
- 优化器：AdamW 5 个（`lr`、`mlp`、`res_mlp`、`clustered`、`deepinsight`），Muon 2 个（`proj`、`direct`）。

**最终结果（E + 4+1）：**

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

**同口径对比：**

| 版本 | 均值 206 | 说明 |
|---|---:|---|
| E + 3 折（876，无平滑） | 0.020562 | 3 折 E |
| E + 4+1 AdamW 876 | 0.019242 | 4+1 基线 |
| E + 4+1 Muon 876 | 0.019754 | 4+1 基线 |
| E + 4+1 AdamW 953+0.001 | 0.018757 | 仅换特征/平滑 |
| E + 4+1 Muon 953+0.001 | 0.019273 | Muon 版本 |
| **E + 4+1 最终（按模型选）** | **0.018606** | 本交付包 |

- E + 4+1 最终比 E + 4+1 AdamW 876 低 **0.000636**（特征/平滑约 0.000485，优化器选择约 0.000151）；比 E + 3 折低 0.001956，但包含 4+1 乐观 + 特征/平滑/优化器选择，不能当纯模型提升。
- **口径警告**：E 有同药重叠（7.60% 记录级 / 13.08% 阳性级），4+1 又用评分折早停；本包 OOF 是**双重乐观上界**，不能与 `drug_group` / D+ / 3 折主结果混比；每模型选最佳候选也在同一 OOF 上完成。

**HANDOFF 包。** `handoff/base_models/` 已覆盖为 E + 4+1 版本：35 个权重（约 172.5 MiB）+ 5 个 E transformers（约 11.9 MiB）+ `feature_manifest.json`（E 特征 fit 记录）+ `best_config.json`（每模型 4 候选分数与选择）+ `configs.json` + `inference.py`（读取 `manifest.json` 的 `features_dir=results/features_E`）+ `summary.csv` + `manifest.json` + `README.md`；OOF/test 数组约 300 MB 本地保留并 gitignore。`inference.py` 已验证 7 个模型与 `test_<model>.npy` 最大绝对差为 0。完整记录见 `FINAL_HANDOFF.md` 与 `handoff/base_models/README.md`。

**复现。** `python src/build_features_e.py`；`python src/train_final_handoff.py --protocol valtest --optimizer adamw|muon --models all --config-set final --smoothing 0.001 --folds-file "MoA_CV_v1_seed42(1)/folds_E.csv" --features-dir results/features_E --eval-split E ...`；`python tools/build_final_e_handoff.py`；`python handoff/base_models/inference.py`。

---

## 9. 主动学习模拟

> ✅ **已重跑（2026-12-19）**：旧版主动学习把 `outer_val` 同时用于早停与学习率调度，存在验证标签泄漏。代码已改为只用 `internal_val` 早停、`outer_val` 只打分，并重跑 117 次策略训练 + 3 次全量参考；下表为修复后的结果。主动学习是固定 `round_0` 的单折 `outer_val`（不是 5 折 OOF），且模型是轻量 MLP，不能与主表的 5 折 OOF 直接比大小。

### 9.1 实验设计

固定 `folds_drug_group` 的 **round_0**：
- `outer_val`（4,389 条）作为**固定考场**，只用于最终评分；
- `internal_val`（4,390 条）作为**固定早停集**，不进入未标注药物池；
- `fit` 集（13,169 条，1,993 个药物）作为**未标注药物池**，按 `drug_id` 整组加入。

**预算节点**：初始随机 10% 药物，之后每轮 +5%，直到 70%——共 **13 个节点**（`BUDGET_FRACTIONS`，`src/run_active_learning.py:33`）：

```python
BUDGET_FRACTIONS = tuple(np.round(np.arange(0.10, 0.7001, 0.05), 2))
# -> 0.10, 0.15, ..., 0.70 (13 个)
```

各节点目标药物数：`[199, 299, 399, 498, 598, 698, 797, 897, 996, 1096, 1196, 1295, 1395]`。

**三种查询策略** × **3 个随机种子**（42/43/44）× 13 节点 = **117 次训练**。

轻量版 MLP（`LIGHT_CFG`，`src/run_active_learning.py:35-46`）：`hidden=256, n_layers=2, dropout=0.2, batch=256, 40 epoch, patience=6`。

### 9.2 三种策略的实现

**① `random`**：从候选药物里随机选下一批。

**② `uncertainty`**：用当前模型预测候选池，算平均二元信息熵，按药物聚合后选最高的（`src/run_active_learning.py:48-75`）：

```python
def entropy_scores(prob):
    """样本级平均二元信息熵: -(1/206) Σ [p log p + (1-p) log(1-p)]"""
    p = np.clip(prob.astype(np.float64), 1e-7, 1.0 - 1e-7)
    ent = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    return ent.mean(axis=1)

def select_uncertainty(model, X_pool, drug_index, n_drugs, candidates, n_new, device):
    logits = common.predict_logits(model, torch.as_tensor(X_pool, device=device))
    prob = torch.sigmoid(logits).cpu().numpy()
    drug_scores = aggregate_by_drug(entropy_scores(prob), drug_index, n_drugs)
    order = candidates[np.argsort(-drug_scores[candidates], kind="stable")]
    return order[:n_new]
```

**③ `diversity`**：在第 0 折的 PCA 空间（`pca_g + pca_c`，65 维）计算每个药物的质心，用 **K-Center 贪心最远点采样**（`src/run_active_learning.py:78-92`）：

```python
def select_diversity(centroids, labeled, candidates, n_new):
    """K-Center 贪心: 每次挑与已标注药物质心距离最远的候选药物"""
    dist = cdist(centroids[candidates], centroids[labeled]).min(axis=1)
    picked = []
    cand_list = candidates.copy()
    for _ in range(n_new):
        best_pos = int(np.argmax(dist))
        chosen = int(cand_list[best_pos])
        picked.append(chosen)
        new_dist = np.linalg.norm(centroids[candidates] - centroids[chosen], axis=1)
        dist = np.minimum(dist, new_dist)
        dist[best_pos] = -np.inf
    return np.asarray(picked, dtype=int)
```

### 9.3 结果

`results/tables/active_learning_curve.csv`（117 行），按 (策略, 预算) 对 3 个种子求均值：

| 预算 | random | uncertainty | diversity |
|---|---|---|---|
| 10% | 0.03478 | 0.03478 | 0.03478 |
| 15% | 0.03083 | 0.03124 | **0.02704** |
| 20% | 0.02868 | 0.02954 | **0.02618** |
| 25% | 0.02846 | 0.02916 | **0.02592** |
| 30% | 0.02864 | 0.02886 | **0.02605** |
| 35% | 0.02768 | 0.02884 | **0.02580** |
| 40% | 0.02822 | 0.02776 | **0.02653** |
| 45% | 0.02676 | 0.02739 | **0.02564** |
| 50% | 0.02725 | 0.02717 | **0.02558** |
| 55% | 0.02730 | 0.02695 | **0.02614** |
| 60% | 0.02724 | 0.02686 | **0.02548** |
| 65% | 0.02681 | 0.02666 | **0.02579** |
| 70% | 0.02712 | 0.02651 | **0.02569** |

> 10% 节点三者完全相同，因为初始已标注集对所有策略都是同一个随机 10%（`rng.permutation`，同一 seed）。全量 fit 数据参考（同一 round_0、同一 LIGHT_CFG、3 seeds）为 **0.026441 ± 0.000399**。

**关键对比**：

| 策略 | 20% | 30% | 50% |
|---|---|---|---|
| `random` | 0.028677 ± 0.000595 | 0.028635 ± 0.001680 | 0.027251 ± 0.001181 |
| `uncertainty` | 0.029542 ± 0.000762 | 0.028855 ± 0.001277 | 0.027172 ± 0.000231 |
| **`diversity`** | **0.026184 ± 0.000501** | **0.026052 ± 0.000072** | **0.025583 ± 0.000126** |

### 9.4 解读

**① 多样性采样明显胜出**：20% 预算时 0.026184 vs 随机 0.028677（低约 8.7%），从 15% 开始一直领先；50% 预算 0.025583 已低于随机 70% 的 0.027125。15–70% 共 12 个节点中，10 个节点 3/3 种子都更好，2 个节点 2/3。

**② 不确定性采样在低预算时反而更差**：20% 预算 0.029542 vs 随机 0.028677；到 50% 才略好于随机（0.027172 vs 0.027251），70% 为 0.026511 vs 0.027125。原因：药物层面“模型最没把握的”往往是化学结构奇特、远离训练分布的化合物，加进来反而把模型带偏；多样性采样选的是化学空间覆盖不足的区域。

**③ 和全量参考的关系**：同一 round_0 上，全量 fit 数据参考为 0.026441；20% 多样性 0.026184、50% 0.025583，均与全量同量级。这说明主动学习的 loss 比主表 0.021 高主要来自“单折 + 小模型 + 少数据”，不是策略失败；但不能据此说“少标一定更好”。

**④ 省标注，不省总 GPU**：20% 预算只用 19.4% 记录（平均 2,559/13,169），单模型训练约 2.31s（全量 5.65s 的 41%）；但搜索循环 117 次训练纯训练约 384.7s（约 6.4 分钟），约是单次全量参考的 68 倍。主动学习是“标注贵”时的选样方法，不是计算加速器。

---

## 10. 集成分析

用已保存的 5 个 OOF 矩阵直接评估（零训练成本）。

### 10.1 模型间相关性

| 模型对 | 相关系数 |
|---|---|
| `mlp` ↔ `res_mlp` | **0.83** |
| `mlp` ↔ `proj_1dcnn` | **0.81** |
| `res_mlp` ↔ `proj_1dcnn` | **0.79** |
| `lr` ↔ `proj_1dcnn` | 0.55 |
| `direct_1dcnn` ↔ 其余 | **0.16 – 0.26** |

三个好模型高度相关——它们本质是"同一个模型的不同写法"（同样的输入、同样的折、同样的损失）。

### 10.2 集成效果

| 方案 | OOF Log Loss | 相对最优单模型 |
|---|---|---|
| `proj_1dcnn`（最优单模型） | 0.021268 | — |
| 5 模型简单平均 | 0.021208 | −0.28% |
| 5 模型取中位数 | 0.021085 | −0.86% |
| 3 个好模型平均 | 0.021023 | −1.15% |
| 2 个好模型平均 | 0.020997 | −1.27% |
| **5 模型加权（折外拟合）** | **0.020916** | **−1.65%** |

最后一行是诚实口径：每折用其余 4 折的 OOF 拟合权重，再预测这一折。

### 10.3 解读

**收益只有 1.65%**，因为三个主力模型相关性 0.79–0.83。但有个反直觉的发现：

加权集成给 `lr` 分配了 4.5% 权重、`direct_1dcnn` 分配了 5.6%，而"只用 3 个好模型"（0.020968）反而**不如用全部 5 个**（0.020916）。

**结论：两个更差但解耦的模型，比第三个高度相关的好模型更有价值。** 这直接指向后续方向——集成的瓶颈不是模型不够好，是模型不够不一样。

---

## 11. Benchmark 体系

这题有四层参照系，必须分开看：

| 参照 | 数值 | 含义 |
|---|---|---|
| **① 常数基线** `base_rate` | **0.028984** | 不学任何东西，输出 fit 集标签阳性率。"零信息"下界 |
| **② 线性下界** `lr` | 0.026531 | 只能学线性关系 |
| **③ 随机划分** | 0.017483 | **同药重叠；新药物外推下偏乐观** |
| **④ 药物分组（主结果）** | **0.021268** | 新药物外推主结果 |

**正确的读法**：

- 相对常数基线，最优模型降低 **26.6%** → 模型确实学到了信号；
- 相对线性模型，深度学习降低 **19.8%** → 非线性结构确实存在；
- 随机划分比药物分组低 **20.6%** → 这 20.6% 的差距主要来自同药记录重叠。

**外部参照**：Kaggle MoA 竞赛（2020–2021，约 4,400 队）榜首私有榜在 **0.015 量级**。

> ⚠️ 这个数字是凭记忆，本次实验环境 `web_search` 因 API 余额不足失败，**未能联网核实**，请以官方榜单为准。

**但 0.0213 不能直接和 0.015 比**，三个原因：

1. 榜单分数是在 3,624 条测试化合物上算的，分布与训练集不同；
2. 榜单前几名是**集成模型 + 基因表达去噪 + 特征选择 + 伪标签**，本项目是单模型无集成；
3. 本项目的 OOF 里，折 0 独自承担了 718 条大药物组带来的 1,436 个阳性，这部分损失在分组约束下不可避免，会把 OOF 抬高约 0.002。

**更公平的对标**：本项目的**随机划分成绩 0.01748 已接近 Kaggle 榜单中上游水平**，说明训练管线本身没问题；差的 0.004 主要是同药重叠与分组约束带来的差距。

---

## 12. 工程实现

### 12.1 总控与容错

`run_overnight.py` 顺序调度 5 个阶段，每个阶段在**独立子进程**中运行（`run_overnight.py:57-126`）：

```python
STAGES = [
    ("features",         "B 模块 | 特征工程",       "build_features.py"),
    ("train",            "C 模块 | 主模型五折训练",  "train_main.py"),
    ("ablations",        "模块 3 | 三类消融实验",    "run_ablations.py"),
    ("active_learning",  "模块 4 | 主动学习模拟",    "run_active_learning.py"),
    ("summary",          "模块 5 | 汇总验收报告",    "summarize.py"),
]
```

子进程的 stdout 重定向到 `results/logs/<stage>.log`（不是管道，避免 Windows 下的 EPERM），每阶段用 `try/except` 包裹，失败时打印完整 traceback 并继续：

```python
except Exception as exc:
    status = "failed"
    error = f"{type(exc).__name__}: {exc}"
    common.log("[stage] 完整 traceback:")
    for line in traceback.format_exc().splitlines():
        common.log(f"    {line}")
```

**这个设计被真实触发过一次**：开发过程中 `common.py` 有个 `NameError`，train 和 ablations 阶段失败，但 active_learning 和 summary 照常跑完，日志里保留了完整 traceback，修复后 `--resume` 可以跳过已完成的模型。

### 12.2 可复现性

| 措施 | 实现 |
|---|---|
| 全局种子 | `SEED = 42`，覆盖 `random`/`numpy`/`torch`/`cuda` |
| cuDNN 确定性 | `deterministic=True, benchmark=False` |
| 建模型前定种 | `set_seed(seed)` 在 `make_model` 之前 |
| 划分固定 | `make_folds.py` 输出 CSV，后续只读 |
| 训练历史持久化 | `results/histories/*.json`，支持单独重跑某模型后重绘全图 |

**验证**：流水线产出的 `mlp_oof.npy` 与两次独立重跑的 SHA256 完全一致。

### 12.3 产物清单

`results/` 共 **79 个文件，725 MB**：

| 类别 | 数量 | 内容 |
|---|---|---|
| `.npy` | 39 | 5 模型 × (OOF + 5 折测试 + 均值) + 基线/随机划分/多任务 |
| `.npz` | 10 | 每轮每数据集的特征缓存（477 MB） |
| `.pkl` | 5 | 每折的 scaler/PCA 对象 |
| `.png` | 4 | PCA 方差、训练曲线、特征消融、主动学习 |
| `.csv` | 7 | 主结果、超参、三类消融、AL 曲线、PCA 表 |
| `.json` | 6 | 特征配置、训练历史、阶段状态 |

---

## 13. 独立审计

三个独立 Agent 并行审计（只读，脚本写在临时目录）：

### 13.1 防泄漏与数据完整性：9/9 通过

| 检查 | 结论 | 关键证据 |
|---|---|---|
| 标准化/PCA 只在 fit 拟合 | PASS | fit 行 `max\|mean\|=1.9e-8`、`max\|std−1\|=6.5e-8`；非 fit 行 0.558 / 1.288 |
| 三集合角色规则 | PASS | 两个划分文件违例数均为 0 |
| `drug_id` 零泄漏 | PASS | 每轮两两交集全为 0；3288 个 drug_id 跨折数为 0 |
| OOF 覆盖 | PASS | 21,948 行每行恰好一次 outer_val |
| OOF 未混入 internal 预测 | PASS | 交叉验证：round_k 的 internal 行 OOF 损失 = round_{k+1} 的 outer 损失（5 组完全相等） |
| 测试集对照置零 | PASS | 358 个 ctl 行 `max\|pred\|=0.0`（5 模型 × 5 折） |
| 常数基线正确 | PASS | 重算与保存值最大误差 **0.0** |
| 种子可复现 | PASS | 同 seed 两次构造 MLP 权重完全相同；seed=7 时最大差 6.8e-2 |
| 标签对齐 | PASS | sig_id 顺序一致；206 列取值仅 {0,1} |

### 13.2 结果独立复算：10/10 通过

| 检查 | 结论 |
|---|---|
| 6 个模型 OOF Log Loss | 与表内值**逐位相同（偏差 0.00e+00）** |
| 各折 outer Log Loss | 4 模型 6 位小数全等；`lr` 折 1 有 8.9e-5 差异（float32 存储中 11 个概率饱和为 1.0，裁剪导致，非错误） |
| 训练曲线与记录 | `epochs_run` 与 histories 长度全等；最优 internal = 曲线最小值（偏差 0） |
| 测试预测 | 5 折均值与 `test_mean` 最大差 **0**；358 个 ctl 行严格为 0 |
| 特征消融 | `delta_vs_base` 复算偏差 0 |
| 分折消融 | random 复算 0.017482857 == 表；逐折全等 |
| 多任务 | `delta_vs_single` 复算偏差 0 |
| 主动学习 | 117 行 = 3×3×13；`n_samples` 精确复现（最大差 0） |
| 报告数字 | 抽检 **90 个数字全部命中** |
| 文件完整性 | 39 个 .npy 全部可读、61,599,356 元素无 NaN/Inf；5 个 .pkl 均可反序列化 |

### 13.3 规范符合度：4 处偏差

| 严重性 | 问题 | 处理 |
|---|---|---|
| 中 | `proj_1dcnn` 超参缺 `hidden_dim` 维度 | **已修复**：补上投影规模维度（512/1024），重跑后成绩不变 |
| 低 | 失败隔离只到阶段级，不到模型级 | 记录为已知限制 |
| 低 | 特征消融表只有均值±std，无各折明细 | 记录为已知限制 |
| 低 | `.pkl` 完整性检查只报大小 | 记录为已知限制 |

---

## 14. 局限与后续方向

### 14.1 已知局限

1. **`iterative-strat` 不可用**：Python 3.14 无发行版，方案 B 回退为 `KFold`，不是多标签分层。这让"随机 vs 分组"的对比同时混入了"标签未分层"的差异。
2. **单模型、单种子**：所有主结果都是单次训练，没有做种子集成。考虑到 §10 的相关性分析，种子集成预计能再降 1–2%。
3. **容错粒度**：某模型崩溃会中止整个阶段。
4. **无 `torch.use_deterministic_algorithms`**：同机同种子可 bit 级复现，跨机器不保证。
5. **`proj_1dcnn` 的卷积核/层数未搜索**：只搜了 lr/dropout/投影规模，卷积结构本身是固定的。

### 14.2 后续方向（按性价比排序）

| 方向 | 成本 | 预期收益 | 理由 |
|---|---|---|---|
| **LightGBM 多标签** | 15–30 min | 集成后 0.0203–0.0206（−1.5~2.5%） | 真正不同的归纳偏置，与 NN 相关性预计 ≈0.5 |
| **种子集成** | 3–5 min | 0.0208–0.0210（−1~2%） | 最便宜，纯降方差 |
| **FT-Transformer** | 10–15 min + 200 行 | 0.021–0.023，不确定 | 可能仍与 MLP 高度相关 |
| **标签相关性建模**（低秩输出层） | 中等 | 可能 +1~3% | MoA 标签有共现结构，方法上最有意思 |

**核心判断**：当前瓶颈不是"模型不够好"，而是**模型不够不一样**（三个主力相关性 0.8）。所以跨族集成（LightGBM）优于同族堆叠。

### 14.3 一句话总结

这份工作最大的产出不是 0.021268 这个分数，而是**量化了同药记录重叠会让评估分数相差多少——20.6%**，以及为什么主结果必须明确按药物分组。在一个药物身份记忆可以轻易刷高分的任务上，这个数字比任何模型改进都更有价值。

---

## 附录：文件索引

| 文件 | 说明 |
|---|---|
| `src/make_folds.py` | 数据清洗、两套五折划分、审计报告 |
| `src/build_features.py` | 按折特征工程 |
| `src/common.py` | 训练循环、指标、CV 驱动 |
| `src/models.py` | 5 个模型结构 |
| `src/train_main.py` | 主模型训练与调参 |
| `src/run_ablations.py` | 三类消融 |
| `src/run_active_learning.py` | 主动学习模拟 |
| `src/summarize.py` | 验收报告生成 |
| `run_overnight.py` | 总控 |
| `results/OVERNIGHT_SUMMARY.md` | 自动生成的验收报告 |
| `results/fold_audit_report.md` | 划分审计报告 |
| `results/tables/main_models_comparison.csv` | 主结果 |
| `results/tables/hparam_tuning.csv` | 超参搜索记录 |
| `results/tables/ablation_*.csv` | 三类消融 |
| `results/tables/active_learning_curve.csv` | 主动学习曲线 |
| `results/preds/*.npy` | 全部预测矩阵 |
| `results/figures/*.png` | 4 张图 |

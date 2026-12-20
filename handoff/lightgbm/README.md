# LightGBM 交付包 (MoA 五折训练)

本目录是给 **LightGBM 训练** 的自包含数据集 + 可直接运行的训练脚本。
不需要仓库代码、不需要原始 `train_features.csv`（156 MB）、不需要 `venv`，
只要 `numpy + pandas + lightgbm` 三个包。

生成方：`python src/pack_lightgbm_handoff.py`（在本仓库根目录执行，7 秒重建）。

---

## 1. 文件清单

| 文件 | 大小 | 内容 |
|---|---:|---|
| `folds.csv` | 1.5 MB | 五折划分，21,948 行；与 `data/processed/folds_drug_group.csv` 逐字节相同 |
| `targets_scored.csv` | 9.4 MB | 206 维评分标签，行序 = `folds.csv` 行序 |
| `targets_nonscored.csv` | 18.0 MB | 402 维辅助标签（做多任务/辅助目标时才需要） |
| `features_trt.npz` | 61.7 MB | 训练特征：`g`(772) `c`(100) `cond`(4) `stats`(12) + `sig_id` + 列名 |
| `features_test.npz` | 11.3 MB | 测试集同结构，3,982 行 + `is_trt` 掩码（其中 `trt_cp` 3,624 行） |
| `train_lightgbm.py` | 12 KB | 五折训练脚本（见第 4 节） |
| `manifest.json` | — | 形状、折分布、每个文件的 sha256(前16位)，用于核对拷贝是否损坏 |

> 只需 `numpy`、`pandas`、`lightgbm`：`pip install lightgbm`

---

## 2. 数据契约（务必先读）

### 2.1 划分 `folds.csv`

```
sig_id, drug_id, cp_time, cp_dose, outer_fold, round_0, round_1, round_2, round_3, round_4
```

* `outer_fold ∈ {0,1,2,3,4}`，就是五折本身，各折 4,389 / 4,390 / 4,390 / 4,389 / 4,390 行。
* `round_k` 列是 **第 k 轮的三角色标签**，取值只有三种：

| 取值 | 含义 | 用途 |
|---|---|---|
| `fit` | 其余 3 折（13,168–13,169 行） | 训练 |
| `internal_val` | 第 (k+1)%5 折 | **只用于早停 / 调参** |
| `outer_val` | 第 k 折 | **只用于打分**，一个样本只会在它自己那一轮当 outer_val |

所以 `round_k` 等价于：`outer_fold == k → outer_val`，`outer_fold == (k+1)%5 → internal_val`，其余 `fit`。
两种写法都可以，用 `round_k` 列最不容易写错。

* 折是按 **`drug_id` 整组** 划分的：3,288 个药物组，跨折数量为 0。
  即 `outer_val` 里的药物在 `fit` / `internal_val` 中 **一条样本都没有**。这是本项目的核心防泄漏设计。

### 2.2 标签 `targets_scored.csv`

* 21,948 行 × 207 列：`sig_id` + 206 个机制名（0/1）。
* 只评这 **206** 个标签。`targets_nonscored.csv` 的 402 列不进指标。
* 有 7,501 行（34.2%）206 个标签全为 0 —— 它们是**有效样本，必须保留**，不能过滤，否则分数不可比。
* 行序与 `folds.csv` 完全一致（`sig_id` 逐位相同），可以直接按位置索引。

### 2.3 特征 `features_trt.npz`

| key | 形状 | 说明 |
|---|---|---|
| `g` | (21948, 772) | 基因表达，**原始值**（未标准化） |
| `c` | (21948, 100) | 细胞特征，原始值 |
| `cond` | (21948, 4) | `cp_time` 24/48/72 one-hot + `cp_dose==D2`，列名 `cond_names` |
| `stats` | (21948, 12) | 行级统计：g/c 各自的 mean,std,min,max,skew,kurtosis，列名 `stats_names` |
| `sig_id` | (21948,) | 行序 = `folds.csv` |
| `g_names` / `c_names` | (772,) / (100,) | 特征列名，可直接传给 LightGBM 的 `feature_name` |

`features_test.npz` 同结构，3,982 行，另有 `is_trt`(bool) 掩码。

**为什么给原始值而不是标准化后的特征**：树模型对单调变换不敏感，标准化对 LightGBM 没有收益；
而 PCA 分量必须在每轮 `fit` 集上单独拟合，无法一次性导出而不泄漏。需要 PCA 的话见第 6 节。

---

## 3. 六条硬性规则（违反任何一条，结果就不可比 / 不可信）

1. **指标**：206 个标签的 **列平均** 二元交叉熵 —— 先按标签算 BCE，再对 206 列取平均。
   不要用 `sklearn.metrics.log_loss`（那是先对全部元素平均，被稀疏标签稀释，数值会差一个量级）。
2. **早停只用 `internal_val`**，绝对不要看 `outer_val`。`outer_val` 只能用于最终打分。
3. **不要用 `drug_id`（或 `sig_id`）当特征**：外层折按药物整组隔离，验证集里的药物在训练集中从未出现，
   `drug_id` 没有信息量；在随机划分下它会变成纯泄漏源（本项目实测能虚高 20.6%）。
4. **不要在全集上拟合任何预处理**（均值/方差/分位数/PCA）。树模型本来不需要，若要做也必须在 `fit` 行上拟合。
5. **OOF 必须按 `folds.csv` 的行序保存**，形状 `(21948, 206)`，否则无法和已有模型做集成。
6. **测试集预测**：5 折模型取平均，且 `is_trt == False` 的 358 条 `ctl_vehicle` 行**强制置 0**（仓库统一约定）。

---

## 4. 一键运行

```bash
pip install lightgbm
python train_lightgbm.py                 # 全量：5 折 × 206 标签，CPU 约 30–60 min
python train_lightgbm.py --quick         # 冒烟测试：1 折 / 5 标签 / 30 轮，约 10 秒
```

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--feature-set` | `base_stats` | `base`(876) / `base_stats`(888) / `only_g`(776) / `only_c`(104) |
| `--rounds` | `0,1,2,3,4` | 只跑某几轮，例如 `--rounds 0` |
| `--num-leaves` / `--lr` | 31 / 0.05 | 主要容量与学习率旋钮 |
| `--feature-fraction` | 0.3 | 772 维基因特征下这一项很关键（0.1–0.5 值得扫） |
| `--min-data-in-leaf` | 20 | 稀有标签多，别调太小 |
| `--num-boost-round` / `--early-stopping` | 2000 / 40 | 早停监控 `internal_val` 的 `binary_logloss` |
| `--label-limit` | 0 | 只训前 N 个标签（调试） |
| `--out-dir` | `./lightgbm_results` | 输出目录 |

输出：

```
lightgbm_results/
  oof_lightgbm.npy     (21948, 206) float32  OOF 概率，行序 = folds.csv
  test_lightgbm.npy    (3982, 206)  float32  5 折均值，ctl 行已置 0
  test_sig_id.npy      (3982,)              测试集行序
  metrics.json                               参数、逐折损失、均值±std、OOF 损失
  fold_metrics.csv / label_metrics.csv       逐折 / 逐标签明细（找问题标签用）
```

脚本内部已经处理了两个坑：

* 某些标签在 `fit` 集里阳性样本 < 2（分组划分的固有代价），此时用 `fit` 均值做常数预测，不训练。
  默认参数下每折有 9–17 个这样的标签、跨折累计 58 个，`metrics.json` 的 `n_constant_labels` /
  `n_constant_labels_per_fold` 会记录。
* 206 个标签共用一份已构造好的 `lgb.Dataset`（bin 只算一次），比逐标签重建快 3–5 倍。

---

## 5. 参考成绩（同一划分、同一指标，可直接对标）

5 折均值 / OOF，全部 `folds_drug_group`：

| 模型 | 特征 | 206 列（官方） | 203 列（诊断） |
|---|---|---:|---:|
| `base_rate`（常数预测） | — | 0.028985 | 0.022079 |
| `mlp` | base(876) | 0.022019 | 0.019821 |
| `res_mlp` | base(876) | 0.021697 | 0.019469 |
| `proj_1dcnn` | base(876) | **0.021268** | **0.019317** |
| **LightGBM**（本包默认参数） | base_stats(888) | 0.027475 | 0.020883 |

LightGBM 逐折：`0.047129 / 0.023270 / 0.021315 / 0.022748 / 0.022918`（均值 0.027476 ± 0.009849），
第 0 折那一跳见 5.1；203 列口径下逐折为 `0.015494 / 0.021700 / 0.021459 / 0.022882 / 0.022879`。
用时 121 min（CPU），早停轮数中位数只有 4–20 —— **这组参数明显没训满，是待调的下限而非上限**。

⚠️ 别被 0.0175 骗了：那是 `folds_random`（随机划分）下 `mlp` 的成绩，因为同一药物同时出现在训练和验证集，
属于虚高，**不能**作为对标线。

### 5.1 这个指标有一个大坑：3 个"单药物主导"标签

206 个标签里有 3 个的阳性几乎全部来自 **同一个药物组**，而药物组是整组落在同一折的：

| 标签 | 阳性总数 | 最大药物组占阳性 | 后果 |
|---|---:|---:|---|
| `proteasome_inhibitor` | 726 | 98.9% | 当它所在的折当 `outer_val` 时，`fit` 里 **0 个阳性**（另外 6 个阳性在 `internal_val`，折 1） |
| `nfkb_inhibitor` | 832 | 86.3% | 同上 |
| `hmgcr_inhibitor` | 283 | 86.9% | 同上 |

这类标签在 `fit` 里几乎无阳性可学，任何诚实模型都只能预测"接近 0"，于是**这一列的 BCE 由"概率下限有多深"决定，而不是模型能力**：

* LightGBM 的叶子均值可以低到 `1e-4` → `-log(1e-4) ≈ 9.2`
* NN 的 sigmoid 通常停在 `1e-3` 附近 → `-log(1e-3) ≈ 6.9`

单 `proteasome_inhibitor` 一列就能让列平均 BCE 差出 **0.02 以上**，而且哪一列爆掉随折而变
（取决于哪个折恰好装着那个药物组），逐折损失因此完全不可比 —— 第 0 折 0.047 与第 2 折 0.021 的差距
几乎全部来自这一列。

**单折示例（`round_0`，同一份 OOF、同一个指标函数）**：

| 模型 | 206 列 | 剔除这 3 列后（203 列） |
|---|---:|---:|
| `res_mlp` | 0.025032 | 0.015481 |
| LightGBM（base_stats） | 0.047126 | 0.015492 |
| `mlp` | 0.025487 | 0.015967 |
| `proj_1dcnn` | 0.024894 | 0.016550 |

单折上 LightGBM 与 `res_mlp` 打平；但**五折合并后它并不领先**（0.020883 vs 0.019317），
因为它的优势集中在个别折、且早停过早。别拿单折结论下判断，用 5 折。

因此脚本会**同时打印两个数字**，`metrics.json` 里也都有：

```
[round_0] outer=0.047126  excl_dominant=0.015494  ...
[done] OOF logloss = 0.027475 (官方口径: 206 列平均 BCE)
[done] OOF logloss = 0.020883 (剔除 3 个单药物主导标签, 203 列)
```

* **对外汇报 / 与论文表格对齐**：用 206 列数字（和仓库其它模型一致）。
* **判断模型本身好不好、要不要继续调参**：用 203 列数字，否则调参会被那 3 列带偏。
* **做集成**：直接用 OOF 概率，不要为了压低指标去改这 3 列——那属于对指标过拟合。

### 5.2 集成的实测收益（这是 LightGBM 的真正价值）

LightGBM 与三个 NN 的**逐标签相关系数只有 0.10–0.18**（NN 彼此之间是 0.8），所以即使它单模型更差，
加权后收益也很明显。以下权重是在 OOF 上粗网格搜出来的（步长 0.1，有轻微过拟合风险）：

| 组合 | 206 列 | 203 列 |
|---|---:|---:|
| `proj_1dcnn` 单模型 | 0.021268 | 0.019317 |
| 0.6×`proj_1dcnn` + 0.4×LightGBM | 0.021024 | 0.018967 |
| `mlp`/`res_mlp`/`proj_1dcnn`/LightGBM 等权 | 0.020894 | 0.018808 |
| 0.1/0.2/0.4/0.3（最优） | **0.020839** | **0.018776** |

即：**官方口径 −2.0%（0.021268 → 0.020839）**，与报告 §14.2 里"LightGBM 集成后 0.0203–0.0206"的预期同向
（本包这版还没调参，调完应能再降一点）。复现脚本思路：读 `results/preds/{model}_oof.npy` 与本包的
`oof_lightgbm.npy`，按行序直接加权即可，行序都是 `folds.csv` 顺序。

---

## 6. 想要 PCA 特征怎么办

`results/features/round_{k}_trt.npz` 里有每轮在 `fit` 集上拟合好的 `pca_g`(50) / `pca_c`(15)，
以及标准化后的 `g` / `c`。键名与本文档一致，行序同样是 `folds.csv` 行序。
在仓库内运行时直接读它即可，**不要**自己在全集上拟合 PCA。
（这也说明：需要 PCA 就得按轮读 5 个文件，无法塞进这个一次性交付包。）

---

## 7. 交付方式

* **同机 / 同仓库**：直接让队友进 `handoff/lightgbm/` 运行，或从仓库根目录跑
  `python handoff/lightgbm/train_lightgbm.py`。
* **发给别人**：把整个 `handoff/lightgbm/` 目录打包（约 102 MB）：
  ```powershell
  Compress-Archive -Path handoff\lightgbm\* -DestinationPath handoff\lightgbm_handoff.zip -Force
  ```
  对方解压后 `pip install lightgbm && python train_lightgbm.py` 即可，无需其他依赖。
  收包后先核对 `manifest.json` 里的 `n_trt`(21948)、`n_labels_scored`(206)、各文件 sha256。

---

## 8. 验收清单

- [ ] `folds.csv` 21,948 行，5 折规模 4389/4390/4390/4389/4390
- [ ] 每个 `drug_id` 只出现在一个 `outer_fold` 里（`groupby('drug_id')['outer_fold'].nunique().max() == 1`）
- [ ] OOF 形状 `(21948, 206)`，无 NaN，行序 = `folds.csv`
- [ ] **203 列**（剔除 3 个单药物主导标签）的 5 折均值落在 **0.019–0.022**（默认参数实测 0.0209）；明显偏离先查是否用错了标签/划分
- [ ] **206 列**的 5 折均值在 0.025–0.050 之间属正常（那 3 列贡献了 0.01–0.03，取决于爆在哪一折）；若只有 0.021 出头，反而要怀疑是不是偷偷用上了药物信息
- [ ] `test_lightgbm.npy` 的 358 条 ctl 行严格为 0
- [ ] 与 `proj_1dcnn_oof.npy` 的逐标签相关系数 < 0.5（实测 0.10–0.18；若 > 0.7 说明特征或标签对齐错了）

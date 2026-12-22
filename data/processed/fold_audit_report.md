# Kaggle MoA 五折交叉验证划分审计报告

- 生成时间: 2026-12-14 11:28:20
- 数据目录: `E:\Desktop\大三上\ML\MultiLabelsMoA\lish-moa`
- 随机种子: `SEED = 42`; 折数: `5`
- 方案 B 划分器: KFold (iterstrat 不可用, 按规范回退)

## 0. 运行环境

| 组件              | 版本                        |
|:--------------|:------------------------|
| Python          | 3.14.7                    |
| platform        | Windows-11-10.0.26300-SP0 |
| numpy           | 2.5.5                     |
| pandas          | 3.1.2                     |
| scipy           | 1.18.1                    |
| scikit-learn    | 1.8.0                     |
| iterative-strat | 未安装 (方案 B 回退 KFold)       |

## 1. 数据清洗核对

| 项目                  | 数值             |
|:------------------|-------------:|
| 原始总样本数              |         23,814 |
| 处理组 trt_cp 样本数      |         21,948 |
| 对照组 ctl_vehicle 样本数 |          1,866 |
| 处理组中 206 标签全零样本数    | 7,501 (34.18%) |
| 独立 drug_id 总数 (全表)  |          3,289 |
| 处理组独立 drug_id 数     |          3,288 |
| 对照组独立 drug_id 数     |              1 |
| 评分标签列数              |            206 |
| 非评分标签列数             |            402 |
| 特征列数                |            772 |

处理组与对照组样本数之和 23,814 等于原始总样本数 23,814, 四张表按 sig_id 严格对齐且无缺失值, 标签取值域均为 {0, 1}。

处理组中 206 个评分标签全为 0 的 7,501 条记录被判定为有效样本并全部保留 (占处理组 34.18%), 它们同时参与五折划分。
全零样本在折 0~4 中的分布: [1485, 1499, 1503, 1503, 1511], 合计 7,501 条, 无丢失。

## 2. 方案 A (drug_id 分组) 零泄漏断言

| 轮次      | fit∩internal_val | fit∩outer_val | internal_val∩outer_val | 断言     |
|:------|---------------:|------------:|---------------------:|-----:|
| round_0 |                0 |             0 |                      0 | 0 (通过) |
| round_1 |                0 |             0 |                      0 | 0 (通过) |
| round_2 |                0 |             0 |                      0 | 0 (通过) |
| round_3 |                0 |             0 |                      0 | 0 (通过) |
| round_4 |                0 |             0 |                      0 | 0 (通过) |

全部 5 轮的三集合两两 drug_id 交集均为 0, 断言通过。

## 3. 方案 B (随机划分) 药物重叠率对照

统计口径: 当轮 `outer_val` 样本中, 其 `drug_id` 能在同一轮的 `fit` 或 `internal_val` 里找到同组样本的记录占比。方案 A 该比例恒为 0。

| 轮次      | outer_val 样本数 | outer_val 独立 drug_id | 存在同组样本的记录数 | 重叠比例   |
|:------|------------:|-------------------:|---------:|-----:|
| round_0 |         4,390 |                2,378 |      4,370 | 99.54% |
| round_1 |         4,390 |                2,390 |      4,367 | 99.48% |
| round_2 |         4,390 |                2,379 |      4,358 | 99.27% |
| round_3 |         4,389 |                2,408 |      4,355 | 99.23% |
| round_4 |         4,389 |                2,364 |      4,369 | 99.54% |

## 4. 方案 A 逐轮样本量与 fit 集缺失阳性标签

| 轮次      | fit    | internal_val | outer_val | fit 中零阳性标签数 |
|:------|-----:|-----------:|--------:|----------:|
| round_0 | 13,169 |        4,390 |     4,389 |           8 |
| round_1 | 13,168 |        4,390 |     4,390 |          16 |
| round_2 | 13,169 |        4,389 |     4,390 |          10 |
| round_3 | 13,169 |        4,390 |     4,389 |          10 |
| round_4 | 13,169 |        4,389 |     4,390 |           7 |

fit 集中阳性样本数为 0 的机制名称:

- **round_0** (8 个): `antiarrhythmic`, `atp-sensitive_potassium_channel_antagonist`, `calcineurin_inhibitor`, `coagulation_factor_inhibitor`, `diuretic`, `leukotriene_inhibitor`, `proteasome_inhibitor`, `retinoid_receptor_antagonist`
- **round_1** (16 个): `antiarrhythmic`, `anticonvulsant`, `atm_kinase_inhibitor`, `atp-sensitive_potassium_channel_antagonist`, `calcineurin_inhibitor`, `coagulation_factor_inhibitor`, `diuretic`, `glutamate_inhibitor`, `leukotriene_inhibitor`, `nicotinic_receptor_agonist`, `nitric_oxide_production_inhibitor`, `norepinephrine_reuptake_inhibitor`, `protein_phosphatase_inhibitor`, `retinoid_receptor_antagonist`, `tlr_antagonist`, `tropomyosin_receptor_kinase_inhibitor`
- **round_2** (10 个): `atm_kinase_inhibitor`, `caspase_activator`, `erbb2_inhibitor`, `lxr_agonist`, `nicotinic_receptor_agonist`, `norepinephrine_reuptake_inhibitor`, `protein_phosphatase_inhibitor`, `steroid`, `tlr_antagonist`, `tropomyosin_receptor_kinase_inhibitor`
- **round_3** (10 个): `adenylyl_cyclase_activator`, `aldehyde_dehydrogenase_inhibitor`, `analgesic`, `autotaxin_inhibitor`, `elastase_inhibitor`, `erbb2_inhibitor`, `laxative`, `lxr_agonist`, `steroid`, `ubiquitin_specific_protease_inhibitor`
- **round_4** (7 个): `aldehyde_dehydrogenase_inhibitor`, `autotaxin_inhibitor`, `bacterial_membrane_integrity_inhibitor`, `elastase_inhibitor`, `laxative`, `monoacylglycerol_lipase_inhibitor`, `ubiquitin_specific_protease_inhibitor`

## 5. 方案 A 折级平衡诊断

多起点整组优化 (以 SGKF 初始解归一化): 初始目标 2.000000; SGKF + 局部搜索 1.244096; 贪心重建 + 局部搜索 1.537391; 采用 **SGKF + 局部搜索**, 最终目标 1.244096 (局部搬移 77 次)。
最终各折样本量 [4389, 4390, 4390, 4389, 4390] (极差 1 条, 占单折均值的 0.023%)。

分组完整性: 3,288 个 drug_id 中跨折的数量为 0 个 (硬约束要求为 0)。

### 5.1 各折规模与阳性总量

| 折号  | 样本数   | 药物组数 | 阳性总数  | 零阳性标签数 |
|:--|----:|---:|----:|-----:|
| 折 0 | 4,389 |  619 | 3,820 |     68 |
| 折 1 | 4,390 |  676 | 3,197 |     27 |
| 折 2 | 4,390 |  666 | 3,147 |     36 |
| 折 3 | 4,389 |  662 | 3,491 |     38 |
| 折 4 | 4,390 |  665 | 3,189 |     24 |

### 5.2 标签级阳性平衡 (206 个机制)

下表按「标签阳性总数」分组统计「折间阳性数极差 / 期望阳性数」。该比值越接近 0, 说明该机制的阳性样本在 5 折间分布越均匀。

| 标签子集     | 标签数 | 中位数   | p90   | 最大    |
|:-------|--:|----:|----:|----:|
| 总阳性 ≥ 5  | 204 | 0.833 | 4.310 | 5.000 |
| 总阳性 ≥ 10 | 184 | 0.798 | 2.500 | 4.959 |
| 总阳性 ≥ 20 | 153 | 0.625 | 1.935 | 4.959 |
| 总阳性 ≥ 50 |  87 | 0.423 | 2.683 | 4.959 |

折间最不均衡的 5 个机制 (总阳性 ≥ 20):

| 机制                     | 总阳性 | 折0  | 折1  | 折2  | 折3  | 折4 | 极差/期望 |
|:---------------------|--:|--:|--:|--:|--:|--:|----:|
| `proteasome_inhibitor` | 726 | 720 |   6 |   0 |   0 |  0 |  4.96 |
| `nfkb_inhibitor`       | 832 | 736 |  24 |  17 |  19 | 36 |  4.32 |
| `hmgcr_inhibitor`      | 283 |   6 | 247 |  12 |   6 | 12 |  4.26 |
| `raf_inhibitor`        | 223 |   6 |  13 | 178 |   8 | 18 |  3.86 |
| `kit_inhibitor`        | 273 |   6 |  24 |  24 | 194 | 25 |  3.44 |

其中最大药物组 `87d714366` (718 条样本, 位于折 0) 单独贡献了 `proteasome_inhibitor` 718/726 (98.9%); `nfkb_inhibitor` 718/832 (86.3%) 的正样本。
这类机制的阳性样本在药物层面高度集中, 任何满足「drug_id 整组不拆分」的划分都无法在折间均衡它们, 属于分组约束的固有性质, 而非划分算法缺陷。

## 6. 输出文件

| 文件                          | 数据行数   | 大小       | sha256(前16)      |
|:--------------------------|-----:|-------:|---------------:|
| `folds_drug_group.csv`      | 21,948 |  1.47 MB | 0a3382b9467a1e02 |
| `folds_random.csv`          | 21,948 |  1.47 MB | 727c2fbd3af4d79c |
| `trt_targets_scored.csv`    | 21,948 |  9.35 MB | a3d9c2b18023a49c |
| `trt_targets_nonscored.csv` | 21,948 | 17.96 MB | 1c557e0176e6b253 |
| `ctl_samples.csv`           |  1,866 |  0.08 MB | 4565fa766a8c370c |

脚本总耗时: 6.4 秒。


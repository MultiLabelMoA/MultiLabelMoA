# MoA · D 组模型筛选与融合

最终方案固定六个基础模型版本，分别计算分步校正和联合校正后的概率，再按 1∶1 取平均。两次赛后提交的 Private Log Loss 都是 **0.01614**，Public 都是 **0.01841**。两次使用同一方案，不能看作两个独立实验。

[全部 21 条评分记录](kaggle_scores.csv) · [分折及混合比例对照](E42_refine/audit.json) · [历史成绩分布](E42_equal/private_score_counts.json) · [Kaggle 历史榜单](https://www.kaggle.com/competitions/lish-moa/leaderboard)

## 实验结果

| 方案 | 本地 OOF | Public | Private |
|---|---:|---:|---:|
| 首轮投影式 1D-CNN | 0.017942 | 0.01883 | 0.01688 |
| 固定五版本，等权平均 | 0.01783600 | 0.01898 | 0.01690 |
| 固定五版本，校准加权 | 0.01713250 | 0.01872 | 0.01643 |
| 固定五版本，残差 MLP Stacking | 0.01706742 | 0.01873 | 0.01642 |
| 双近邻与分布修正 | 0.01690108 | 0.01859 | 0.01625 |
| 六模型联合校正 | 0.01680647 | 0.01845 | 0.01618 |
| 双路径等权校正 | 0.01673689 | 0.01841 | 0.01614 |

指标为 Log Loss，越低越好。OOF 在给药组 206 个标签上计算。不同阶段有成员、训练配置和后处理的变化。单独比较融合规则时，请使用评分表中“固定五版本”的五行。外折曾用于部分模型的早停和方案筛选，本地 OOF 存在选择偏差。

根据 4,373 支队伍的历史 Private 公布分数，227 支更低，203 支同分。按同分前后插入估计，0.01614 对应第 228–431 位，约前 5.21%–9.86%。赛后提交没有新增官方名次。

## 结果与参数索引

| 目录 | 内容 |
|---|---|
| [E_final](E_final/) | 早期六、七模型实验，含两两互补性、子集与消融对照 |
| [E42_selection](E42_selection/) | [45 个候选版本及原权重位置](E42_selection/候选版本.csv)、组合筛选、折外对照 |
| [E42_five](E42_five/) | 固定五版本首次对照用的融合参数 |
| [E42_stacking](E42_stacking/) | 调参与结构消融，含后续双隐藏层 500 步参数 |
| [E42_expansion](E42_expansion/) | 辅助 CNN、近邻和分布修正的对照 |
| [E42_top10](E42_top10/) | 配对模型和联合校正 |
| [E42_refine](E42_refine/) | 新配对网络、分步与联合校正、两条路径的混合比例 |
| [E42_equal](E42_equal/) | 提交前的本地数值核验与历史成绩频数 |

### 最终推理使用的参数

前五个版本的输入顺序为 `H_proj_1dcnn`、`L_refit`、`M_lr`、`N_mlp`、`U_res_mlp`。每个版本先平均五折概率，使用 seed 42。第六个版本是 [V2 辅助任务投影 CNN](https://github.com/MultiLabelMoA/MultiLabelMoA/tree/585eedb60d6828416c3aab763dbb5e72486289ff/results/aux_sweep)，使用 42、43、44 三个种子的五折预测均值，只取 206 个计分标签，参与后续校正。

1. 基础输出使用 [two500_params.json](E42_stacking/two500_params.json) 的 `states.5` 和 [dual_params.json](E42_expansion/dual_params.json) 的 `5.both_more`。键名 `5` 表示用全部 OOF 拟合的推理参数。
2. 旧配对参数见 [pair_params.json](E42_top10/pair_params.json)。90 个校正系数取 [joint_params.json](E42_top10/joint_params.json) 中的 `["1e-06"]["5"]`。
3. 新配对网络使用 [nonlin_params.json](E42_refine/nonlin_params.json) 中的 `mu`、`std` 和 `state`。分步路径追加 [26 个系数](E42_refine/nonlink_params.json)（`nonlinear.5`），联合路径使用 [116 个系数](E42_refine/combined_params.json)（`complement.5`）。
4. 对两条路径分别转换为概率，逐样本、逐标签取算术平均。对照组全部置零。提交编号为 60274832 和 60277512。

本目录提供实验结果、参数和图表。完整推理还依赖各版本的基础权重、特征处理、近邻计算与推理代码。

## 正式图表

[第 1–2 部分可编辑 PPTX](D_汇报/MoA_Figures.pptx) · [第 3 部分可编辑 PPTX](D_汇报/03_模型融合方案/MoA_Fusion_Methods.pptx)

- [基础模型与评测](D_汇报/01_基础模型与评测/) 共 4 张图
- [模型性能与互补性](D_汇报/02_模型性能与互补性/) 共 4 张图
- [模型融合方法](D_汇报/03_模型融合方案/) 共 3 张图。该部分以早期固定五版本的单隐藏层 Stacking 为算例，图中单条记录的预测概率只用于演示算法。

# Kaggle MoA (Mechanisms of Action) 多标签分类

> TJ BioInfomatics 26FALL 机器学习期末大作业 · MultiLabelMoA

本仓库包含数据清洗、防泄漏交叉验证划分、特征工程、深度学习建模、消融实验与主动学习模拟的完整可复现流水线。

## 目录结构

```
lish-moa/                   原始数据 (train_features.csv 等 4 个训练表 + test_features.csv)
data/processed/             划分与标签产物 (由 src/make_folds.py 生成)
src/
  make_folds.py             数据核对 + 两套五折划分 + 审计报告
  build_features.py         B 模块: 按折在 fit 集上拟合 Scaler/PCA, 产出 6 组特征
  common.py                 共享工具: 路径/种子/设备/特征装配/训练循环/指标/CV 驱动
  models.py                 5 种 PyTorch 结构 (lr / mlp / res_mlp / proj_1dcnn / direct_1dcnn)
  train_main.py             C 模块: 超参搜索 + 五折训练 + OOF/测试预测
  run_ablations.py          三类消融 (特征组合 / 分折策略 / 多任务辅助标签)
  run_active_learning.py    按药物分批的主动学习模拟 (random / uncertainty / diversity)
  summarize.py              生成 results/OVERNIGHT_SUMMARY.md
run_overnight.py            总控: 顺序调度 5 个阶段, 单阶段失败不中断
handoff/lightgbm/           给队友的自包含 LightGBM 交付包 (数据/分折/脚本/README/manifest)
results/                    全部实验结果 (日志 / 表格 / 预测矩阵 / 图表 / 验收报告)
results/models/             主实验 5 模型 × 5 折权重 (25 个 .pt + manifest.json)
```

## 运行

```bash
# 1) 生成防泄漏五折划分与审计报告
python src/make_folds.py

# 2) 流程自检 (极小 epoch, 输出到 results_quick/, 约 2 分钟)
python run_overnight.py --quick

# 3) 完整实验 (输出到 results/, GPU 约 25 分钟)
python run_overnight.py
```

## 关键约定

* **评估指标**: 处理组 (`trt_cp`) 206 个评分标签上的列平均二元交叉熵 (与 Kaggle MoA 官方口径一致)。
* **防泄漏**: 所有 `StandardScaler` / `PCA` 只在每轮 `round_k` 的 `fit` 样本上拟合; 外层折按 `drug_id` 整组隔离, 每轮 `fit` / `internal_val` / `outer_val` 的 `drug_id` 两两零重叠。
* **固定种子**: `SEED = 42`; 设备自动检测 CUDA。
* **容错**: `run_overnight.py` 用子进程逐阶段执行, 任一阶段异常会记录 traceback 并继续后续阶段。

## 模型权重（`results/models/`）

主实验五个模型的五折最佳权重已导出到 `results/models/`，共 **25 个 `.pt`** 文件（约 146 MB）。权重由 `src/export_weights.py` 按 `results/tables/main_models_comparison.csv` 中锁定的最优超参、完全相同的训练流程重训得到；每个权重都用已发布预测做了逐元素核对：**重建的 `outer_val` 预测与 `results/preds/{model}_oof.npy` 最大绝对差为 0，单折测试预测与 `results/preds/{model}_test_fold{k}.npy` 最大绝对差为 0**。

| 模型 | 中文名 | 参数量 | 权重路径（k = 0..4） | 单文件 |
|---|---|---|---:|---:|
| `proj_1dcnn` | 投影式一维卷积 | 1,001,166 | `results/models/proj_1dcnn_fold{k}.pt` | 4.0 MB |
| `res_mlp` | 残差多层感知机 | 5,322,958 | `results/models/res_mlp_fold{k}.pt` | 21.3 MB |
| `mlp` | 普通多层感知机 | 1,084,622 | `results/models/mlp_fold{k}.pt` | 4.4 MB |
| `direct_1dcnn` | 直接一维卷积（结构对照） | 62,286 | `results/models/direct_1dcnn_fold{k}.pt` | 0.26 MB |
| `lr` | 逻辑回归基准 | 180,662 | `results/models/lr_fold{k}.pt` | 0.73 MB |

* **清单**：`results/models/manifest.json` —— 每个文件的路径、大小、sha256、锁定超参、完整训练配置、参数量、`epochs_run`、各折 outer Log Loss 及核对差值。
* **训练设置**：`data/processed/folds_drug_group.csv`、`feature_config = "base"`（876 维：`g-` 772 + `c-` 100 + 条件 4）、`SEED = 42`；`lr` 为 150 epoch / patience 25，其余为 80 epoch / patience 10。
* **输入特征**：`results/features/round_{k}_trt.npz`（键 `g, c, cond`，按 `feature_configs.json → configs.base.columns` 顺序拼接）；测试集用 `round_{k}_test.npz`，推理后把 `is_trt == False` 的行置 0。
* **重新导出**：`python src/export_weights.py`（已存在则加载并核对；`--force` 重训；`--models mlp` 只导指定模型；`--verify-only` 只核对）。

加载与推理示例：

```python
import sys; sys.path.insert(0, "src")
import torch, common

ckpt = torch.load("results/models/proj_1dcnn_fold0.pt", map_location="cpu", weights_only=True)
model = common.make_model(ckpt["model_name"], ckpt["n_features"],
                          common.TrainConfig(**ckpt["config"]), n_out=ckpt["n_out"])
model.load_state_dict(ckpt["state_dict"]); model.eval()

comps = common.load_round_components(0, "trt")       # round_0 的处理组特征
X = common.assemble(comps, ckpt["feature_config"])   # (21948, 876)
with torch.no_grad():
    prob = torch.sigmoid(model(torch.as_tensor(X, dtype=torch.float32))).numpy()  # (21948, 206)
```

> 说明：权重在 GPU 上重算的预测与 `results/preds/` 逐位一致；在 CPU 上推理有约 1e-4 量级浮点差异（如 `proj_1dcnn` 折 0 最大 5.3e-4），Log Loss 一致到 6 位小数。队友 sweep 实验（`results/split_sweep/`、`results/aux_sweep/` 等）的 `.pt` 因体积大未纳入仓库，需要时用对应脚本重训生成。

## 标签关系融合多任务实验

共享骨干输出两路预测。直接头预测 206 个评分标签，辅助头预测 402 个非评分标签。关系层对 402 个辅助概率做可学习的线性映射，再用 sigmoid 生成 206 个间接概率。训练同时监督融合结果（权重 1）、直接头（0.5）、间接头（0.5）和辅助头（1）。每折在 `internal_val` 上按融合 Log Loss 早停，`outer_val` 用于 OOF 评估。

```powershell
# seed 42 的 MLP，沿用三套五折划分及旧实验超参
venv/Scripts/python.exe src/train_aux_sweep.py --seeds 42 --models mlp --fusion-alpha 0.8

# 完整重扫七种骨干、三套划分和三个种子
venv/Scripts/python.exe src/train_aux_sweep.py --fusion-alpha 0.8
```

`--fusion-alpha` 是直接分支的权重，间接分支取剩余权重。融合实验默认写入 `results/aux_fusion/`，包含逐折检查点、OOF、直接/间接/融合 Log Loss、旧多任务 OOF 对照及 Kaggle 格式的 `submission.csv`。测试集对照组预测置零。

## 补充材料（2026-12-17 / 2026-12-20 更新）

* `REPORT.html`：可视化实验报告；按五个部分组织：一 数据与验证（含 Benchmark 与 4+1 协议对照）；二 模型与单任务结果；三 辅助标签与消融；四 交付与主动学习；五 复现与结论。含数据特征、数据处理、七个模型总览、两个新增卷积模型、超参搜索、五折加权与损失对照、21/63 OOF、显式标签关系融合、4+1 协议对照、交接与主动学习。
* `MODELS_MATH.pdf` / `MODELS_MATH.tex`：7 个模型的数学原理 PDF（统一 BCE/早停/折内预处理框架、7 个模型的前向公式与参数量、归纳偏置、可解释性、多任务扩展、对比与附录）；用 XeLaTeX 编译，命令 `xelatex MODELS_MATH.tex`（两遍）。
* `PRESENTATION_GUIDE.md`：按汇报逻辑整理的完整提纲（六幕结构、15 页 PPT 页序、关键数字速查、汇报禁语、12 个预设问答、5 分钟极简版、产物地图）。
* `PREPROCESSING.md`：固定五折 + 固定 MLP 下的数据预处理复核（原始值直接 PCA 优于先 StandardScaler 再 PCA）。
* `tools/audit_data_features.py`：从原始 CSV 复算数据特征审计，输出 `results/data_feature_audit.json` 与 `results/figures/data_features_overview.png`。
* `tools/audit_split_schemes.py`：复核新分折包 B / D / D+ / E（特别是 E 的“小组整组、大组拆记录”结构与同药泄露率），输出 `results/split_schemes_audit.json`、`results/split_schemes_comparison.csv` 与 `results/E_label_leakage.csv`。
* `src/extra_models.py`、`src/extra_preprocessing.py`、`src/train_extra_conv.py`：新增 `clustered_branch_1dcnn` 与 `deepinsight_2dcnn` 两个可解释卷积模型，独立输出到 `results/extra_models/`；设计、运行命令与结果见 `EXTRA_MODELS.md`。
* `src/train_split_sweep.py`：把 7 个模型（5 个现有模型 + 2 个新模型）在 D+ 与 E 上各训一版，汇总 7×3=21 个 OOF Log Loss 到 `results/split_sweep/`；结果与注意事项见 `SPLIT_SWEEP.md`。
* `src/train_aux_sweep.py`：把 402 个辅助标签接入 7 个模型，在 `drug_group`/`D+`/`E` 上跑 3 个种子（42/43/44），共 63 个 OOF（其中 seed 43/44 为 42 个）到 `results/aux_sweep/`；结果与注意事项见 `AUX_SWEEP.md`。
* `src/tune_models.py`、`src/verify_tuned.py`、`tools/summarize_hpo.py`：7 模型超参搜索（68 配置 × 5 折）、D+/E 迁移验证与推荐配置 21 OOF；结果见 `HPO.md` 与 `results/hpo/`。
* `src/train_loss_experiments.py`、`tools/plot_loss_experiments.py`：在最优模型 `proj_1dcnn` 上比较普通 BCE、标签平滑、类别加权和两者结合（4 损失 × 3 划分 × 3 种子 = 36 run）；结果见 `LOSS_AND_WEIGHTING.md`、`results/loss_experiments/` 与 `results/figures/loss_experiments.png`。
* `tools/fold_weighting.py`：比较五折等权与按数据量加权（`n_fit` / `n_outer`）的测试预测，覆盖 `drug_group` / `D+` / `E` 三套划分 × 7 模型；输出 `results/fold_weighting/`，`proj_1dcnn` 的加权提交在 `results/fold_weighting/<split>/proj_1dcnn/submission_weighted_fit.csv`。
* `src/aux_fusion.py`、`src/calibrate_aux_alpha.py`：显式标签关系融合与 α 校准（MLP，seed 42，三套划分）；结果见 `results/aux_fusion/`，报告 §8.4。
* `src/train_valtest_sweep.py`、`tools/analyze_valtest.py`：替代五折协议（4 折训练 / 1 折同时做验证与测试）下 7 模型 × 3 划分的 21 个 OOF（105 次训练，约 36 分钟）；结果见 `VALTEST_PROTOCOL.md` 与 `results/valtest_sweep/`。注意同折早停使 OOF 偏乐观，不能替代主协议。
* `src/muon.py`、`src/train_muon_sweep.py`、`tools/analyze_muon.py`：Muon 优化器（2D 权重正交化 + 1D 参数 AdamW）在 3 折与 4+1 两种协议下各跑 7 模型 × 3 划分（每协议 105 次训练）；结果见 `MUON.md`、`results/muon_sweep/` 与 `results/figures/muon_comparison.png`。
* `src/train_final_handoff.py`、`src/build_features_e.py`、`tools/check_final_effects.py`、`tools/build_final_4plus1_handoff.py`、`tools/build_final_e_handoff.py`：最终基模 HANDOFF 版本。**当前最终协议：E + 4+1**（4 折训练 / 1 折同时验证+测试）。在 E + 4+1 下对每模型比较 4 个候选（AdamW/Muon × 953 `base_pca_stats`+0.001 平滑 / 876 `base` 无平滑），按 206 OOF 选最佳：6/7 选中 953+0.001（`res_mlp` 选中旧 876），优化器 AdamW 5 个 + Muon 2 个；平均 206 **0.018606**、203 0.018552（E 混合 + 同折早停，**双重乐观口径**）。结果见 `FINAL_HANDOFF.md`、`results/final_E/`、`results/features_E/` 与 `handoff/base_models/`。**35 个权重（约 172.5 MB）与 5 个 E transformers（约 11.9 MB）已入库**；`best_config.json` 记录每模型候选分数与最终选择，`inference.py` 读取 `manifest.json` 的 `features_dir` 复现测试预测（与 `test_*.npy` 逐元素一致）；OOF/test 数组约 300 MB 本地保留并 gitignore。此前 4+1 + drug_group 版本保留在 `results/final_4plus1/` 与标签 `final-handoff-v2-4plus1`；3 折 + drug_group 版本保留在 `results/final_handoff/` 与标签 `final-handoff-v1-weights`。
* **分支与标签**：`muon-optimizer`（4+1、Muon、损失/加权、3 折最终 HANDOFF 的连续工作分支）；`final_handoff`（从 `muon-optimizer` 切出，`handoff/base_models/` 已覆盖为 **E + 4+1** 最终版）；标签 `final-handoff-v1`（3 折 drug_group 配置版，不含权重）、`final-handoff-v1-weights`（3 折 drug_group + 权重与推理代码）、`final-handoff-v2-4plus1`（4+1 drug_group + 权重与推理代码）、`final-handoff-v3-E-4plus1`（E + 4+1 + 权重与推理代码）。
* **4+1 协议权重已入库**：`results/valtest_sweep/`（AdamW）与 `results/muon_sweep/valtest/`（Muon）各 105 个 `fold_{0..4}_best.pt`，并带 `metrics.json`、`fold_metrics.csv`、`label_metrics.csv`、`history_fold_*.json`、`training_curves.png`；`oof.npy` / `test_mean.npy` 等大文件仍由脚本重建。
* `handoff/lightgbm/`：给队友的自包含 LightGBM 交付包（数据、分折、脚本、README、manifest）；交付契约、回传结果与集成说明见 `handoff/lightgbm/README.md`，生成脚本 `src/pack_lightgbm_handoff.py`。
* `src/run_active_learning.py`：主动学习模拟；已修复为只用 `internal_val` 早停、`outer_val` 只打分，并重跑 117 次策略训练 + 3 次全量参考。结果含每模型训练时间与全量参考；注意它是单折 `outer_val`（不是 5 折 OOF），省标注但不省总 GPU。旧版泄漏曲线备份在 `results/active_learning_legacy/`，新结果在 `results/tables/active_learning_curve.csv`、`active_learning_full_budget.csv` 与 `results/figures/active_learning_curve.png`。
* `tools/preprocess_experiment.py`：可复现的预处理对比脚本（支持 `folds_drug_group` 与 `folds_Dplus`）。
* `tools/build_report_html.py`：由结果 CSV/JSON 与图片生成 `REPORT.html`（运行后可用 `tools/check_html.py` 做结构校验）。

## 数据来源

Kaggle *Mechanisms of Action (MoA) Prediction*。原始数据需放在 `lish-moa/` 或 `data/` 下, 也可用环境变量 `MOA_DATA_DIR` 指定。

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

## 补充材料（2026-12-17 / 2026-12-19 更新）

* `REPORT.html`：可视化实验报告；按五个部分组织：一 数据与验证（含 Benchmark）；二 模型与单任务结果；三 辅助标签与消融；四 交付与主动学习；五 复现与结论。含数据特征、数据处理、七个模型总览、两个新增卷积模型、超参搜索、21/63 OOF、交接与主动学习。
* `MODELS_MATH.pdf` / `MODELS_MATH.tex`：7 个模型的数学原理 PDF（统一 BCE/早停/折内预处理框架、7 个模型的前向公式与参数量、归纳偏置、可解释性、多任务扩展、对比与附录）；用 XeLaTeX 编译，命令 `xelatex MODELS_MATH.tex`（两遍）。
* `PREPROCESSING.md`：固定五折 + 固定 MLP 下的数据预处理复核（原始值直接 PCA 优于先 StandardScaler 再 PCA）。
* `tools/audit_data_features.py`：从原始 CSV 复算数据特征审计，输出 `results/data_feature_audit.json` 与 `results/figures/data_features_overview.png`。
* `tools/audit_split_schemes.py`：复核新分折包 B / D / D+ / E（特别是 E 的“小组整组、大组拆记录”结构与同药泄露率），输出 `results/split_schemes_audit.json`、`results/split_schemes_comparison.csv` 与 `results/E_label_leakage.csv`。
* `src/extra_models.py`、`src/extra_preprocessing.py`、`src/train_extra_conv.py`：新增 `clustered_branch_1dcnn` 与 `deepinsight_2dcnn` 两个可解释卷积模型，独立输出到 `results/extra_models/`；设计、运行命令与结果见 `EXTRA_MODELS.md`。
* `src/train_split_sweep.py`：把 7 个模型（5 个现有模型 + 2 个新模型）在 D+ 与 E 上各训一版，汇总 7×3=21 个 OOF Log Loss 到 `results/split_sweep/`；结果与注意事项见 `SPLIT_SWEEP.md`。
* `src/train_aux_sweep.py`：把 402 个辅助标签接入 7 个模型，在 `drug_group`/`D+`/`E` 上跑 3 个种子（42/43/44），共 63 个 OOF（其中 seed 43/44 为 42 个）到 `results/aux_sweep/`；结果与注意事项见 `AUX_SWEEP.md`。
* `src/tune_models.py`、`src/verify_tuned.py`、`tools/summarize_hpo.py`：7 模型超参搜索（68 配置 × 5 折）、D+/E 迁移验证与推荐配置 21 OOF；结果见 `HPO.md` 与 `results/hpo/`。
* `handoff/lightgbm/`：给队友的自包含 LightGBM 交付包（数据、分折、脚本、README、manifest）；交付契约、回传结果与集成说明见 `handoff/lightgbm/README.md`，生成脚本 `src/pack_lightgbm_handoff.py`。
* `src/run_active_learning.py`：主动学习模拟；已修复为只用 `internal_val` 早停、`outer_val` 只打分，并重跑 117 次策略训练 + 3 次全量参考。结果含每模型训练时间与全量参考；注意它是单折 `outer_val`（不是 5 折 OOF），省标注但不省总 GPU。旧版泄漏曲线备份在 `results/active_learning_legacy/`，新结果在 `results/tables/active_learning_curve.csv`、`active_learning_full_budget.csv` 与 `results/figures/active_learning_curve.png`。
* `tools/preprocess_experiment.py`：可复现的预处理对比脚本（支持 `folds_drug_group` 与 `folds_Dplus`）。
* `tools/build_report_html.py`：由结果 CSV/JSON 与图片生成 `REPORT.html`（运行后可用 `tools/check_html.py` 做结构校验）。

## 数据来源

Kaggle *Mechanisms of Action (MoA) Prediction*。原始数据需放在 `lish-moa/` 或 `data/` 下, 也可用环境变量 `MOA_DATA_DIR` 指定。

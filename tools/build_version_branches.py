#!/usr/bin/env python3
"""Create one self-contained orphan branch per model version.

Each branch contains:
  README.md              version-specific guide (code/config/weights/results)
  src/, tools/           code snapshot for that version
  results/...            only that version's configs, weights, metrics/summary
  data/processed, MoA_CV_v1_seed42(1)/  folds needed for reproduction
  PROJECT_README.md      original project README (preserved)

Usage:
  python tools/build_version_branches.py --only v1_hpo
  python tools/build_version_branches.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / ".scratch" / "version_branches"
LONG = ROOT / "results" / "v4" / "MODEL_VERSIONS.csv"

# --------------------------------------------------------------------------- #
# Version metadata
# --------------------------------------------------------------------------- #
SPECS = [
    {
        "id": "v0_initial",
        "branch": "v0-initial-7models",
        "title": "v0 · 初始 7 模型 × 3 划分（3 折角色，876 维）",
        "base": "8b414f5",
        "base_desc": "main @ 8b414f5（初始 5 主模型 + 2 新模型）",
        "intro": "建立 5 个主模型 + 2 个新模型，在 `drug_group` / `D+` / `E` 三套划分上跑 3 折角色协议（3 折训练 / 1 折 internal 早停 / 1 折 outer 打分），产出 21 个 OOF。",
        "code": [
            "`src/train_main.py`：5 个主模型（lr / mlp / res_mlp / proj_1dcnn / direct_1dcnn）五折训练",
            "`src/train_extra_conv.py`：2 个新模型（clustered_branch_1dcnn / deepinsight_2dcnn）",
            "`src/train_split_sweep.py`：7 模型在 D+ / E 两套划分上的 sweep",
            "`src/build_features.py`：876 维 base 特征（fit-only scaler/PCA）",
            "`src/make_folds.py`：划分生成；`src/models.py`、`src/extra_models.py`、`src/extra_preprocessing.py`、`src/common.py`",
            "`src/export_weights.py`：导出 `results/models/` 的 25 个权重",
        ],
        "configs": [
            "`results/feature_configs.json`：特征列定义（base 876 维）",
            "`results/models/manifest.json`：5 主模型权重清单、sha256、锁定超参与完整训练配置",
            "`results/tables/main_models_comparison.csv`：5 主模型 best params / OOF / 每折 Log Loss",
            "`results/extra_models/<model>/metrics.json`、`results/split_sweep/<split>/<model>/metrics.json`：其余 16 个 OOF 的配置与结果",
        ],
        "weights": [
            "`results/models/{model}_fold{k}.pt`：5 主模型 × 5 折 = **25** 个",
            "`results/extra_models/{model}/fold_{k}_best.pt`：2 新模型 × 5 折 = **10** 个",
            "`results/split_sweep/{Dplus,E}/{model}/fold_{k}_best.pt`：7 模型 × 2 划分 × 5 折 = **70** 个",
            "合计 **105** 个 `.pt`",
        ],
        "results": [
            "`results/split_sweep/oof_losses_21.csv`（7 模型 × 3 划分的 206/203 OOF 全表）",
            "`results/split_sweep/oof_losses_pivot_206.csv`",
            "`results/tables/main_models_comparison.csv`",
            "`results/models/manifest.json`（含每折 OOF 与核对差值）",
        ],
        "repro": [
            "python src/make_folds.py",
            "python src/build_features.py",
            "python src/train_main.py --no-tune",
            "python src/train_extra_conv.py",
            "python src/train_split_sweep.py --splits Dplus,E",
            "python src/export_weights.py",
        ],
        "notes": [
            "3 折角色协议；`drug_group` / `D+` / `E` 三套划分难度不同，不可直接横比。",
            "本分支只保留 v0 的代码与 105 个权重；`results/features/` 特征缓存与 `lish-moa/` 原始数据未入库，需按上面命令重建/下载。",
        ],
        "copies": [
            ("results/models", "results/models", "exclude_npy"),
            ("results/extra_models", "results/extra_models", "exclude_npy"),
            ("results/split_sweep", "results/split_sweep", "exclude_npy"),
            ("results/tables/main_models_comparison.csv", "results/tables/main_models_comparison.csv", "file"),
            ("results/feature_configs.json", "results/feature_configs.json", "file"),
        ],
    },
    {
        "id": "v1_hpo",
        "branch": "v1-hpo",
        "title": "v1 · HPO 调参（7 模型，drug_group 3 折角色，876 维；D+/E 验证）",
        "base": "8b414f5",
        "base_desc": "main @ 8b414f5",
        "intro": "对 7 个模型做小范围超参搜索（68 配置 × 5 折），在 `drug_group` 上选 best，再用 best 配置在 `D+` / `E` 上复核。**该版本只保存了 OOF/test 指标与 config，没有保存 `.pt` 权重。**",
        "code": [
            "`src/tune_models.py`：HPO 搜索",
            "`src/verify_tuned.py`：best 配置在 D+ / E 上复核",
            "`tools/summarize_hpo.py`：汇总表",
            "`src/train_main.py`、`src/models.py`、`src/extra_models.py`、`src/common.py`：训练与模型",
        ],
        "configs": [
            "`results/hpo/<model>/best/config.json`：每模型 best 配置",
            "`results/hpo/<model>/configs.json`：搜索空间",
            "`results/hpo/summary.csv`：baseline / best / D+ / E 汇总",
        ],
        "weights": [
            "**未保存 `.pt`**（0 个权重）；每模型 `results/hpo/<model>/best/` 有 `metrics.json`、`config.json`、`fold_metrics.csv`（OOF/test `.npy` 未入库）。",
            "如需权重，按 `results/hpo/<model>/best/config.json` 重训即可。",
        ],
        "results": [
            "`results/hpo/summary.csv`（baseline / best / D+ / E 的 206/203）",
            "`results/hpo/oof_losses_best_21.csv`、`results/hpo/baseline_vs_tuned_21.csv`",
            "`results/hpo/oof_losses_pivot_best_206.csv`、`..._203.csv`",
        ],
        "repro": [
            "python src/tune_models.py",
            "python src/verify_tuned.py",
            "python tools/summarize_hpo.py",
        ],
        "notes": [
            "HPO best 是按 `drug_group` OOF 选的；`D+` / `E` 列是迁移验证，不是重新选参。",
            "该版本没有权重文件，所以分支体积很小。",
        ],
        "copies": [
            ("results/hpo", "results/hpo", "exclude_npy"),
            ("results/feature_configs.json", "results/feature_configs.json", "file"),
        ],
    },
    {
        "id": "v2_aux",
        "branch": "v2-aux-multitask",
        "title": "v2 · 辅助标签多任务（608 输出，7 模型 × 3 划分 × 3 种子，3 折角色，876 维）",
        "base": "99174ef",
        "base_desc": "muon-optimizer @ 99174ef（aux sweep + Muon + 4+1）",
        "intro": "把 402 个 non-scored 辅助标签并入训练（输出 608 维），在 7 模型 × 3 划分 × 3 种子（42/43/44）上跑 63 个 OOF，验证辅助标签迁移的收益。",
        "code": [
            "`src/train_aux_sweep.py`：608 输出多任务训练（`--seeds` / `--splits` / `--models`）",
            "`src/common.py`、`src/models.py`、`src/extra_models.py`、`src/extra_preprocessing.py`",
            "`src/build_features.py`、`src/make_folds.py`",
        ],
        "configs": [
            "`results/aux_sweep/seed{s}/{split}/{model}/run_config.json`：每次 run 的配置",
            "`results/aux_sweep/oof_losses_63.csv`：63 个 OOF 全表",
            "`results/feature_configs.json`：876 维 base 特征定义",
        ],
        "weights": [
            "`results/aux_sweep/seed{42,43,44}/{split}/{model}/fold_{k}_best.pt`：7 模型 × 3 划分 × 3 种子 × 5 折 = **315** 个",
            "注意：输出头是 608 维（206 scored + 402 aux），不是 206 维；推理时取前 206 列。",
        ],
        "results": [
            "`results/aux_sweep/oof_losses_63.csv`",
            "`results/aux_sweep/oof_losses_pivot_206_mean.csv`、`..._std.csv`",
            "`results/aux_sweep/aux_vs_single_seed42.csv`",
        ],
        "repro": [
            "python src/train_aux_sweep.py",
        ],
        "notes": [
            "3 折角色；3 seeds 平均用于对比。多任务整体没有稳定超过单任务，后续版本只在部分模型上保留预训练/辅助迁移。",
            "本分支保留 315 个多任务权重；`oof.npy` / `test_mean.npy` 未入库（由 metrics/CSV 记录结果）。",
        ],
        "copies": [
            ("results/aux_sweep", "results/aux_sweep", "exclude_npy"),
            ("results/feature_configs.json", "results/feature_configs.json", "file"),
        ],
    },
    {
        "id": "v3_muon",
        "branch": "v3-muon",
        "title": "v3 · Muon 优化器对照（7 模型 × 3 划分 × 2 协议，876 维）",
        "base": "5b1e838",
        "base_desc": "muon-optimizer @ 5b1e838（4+1 checkpoints + Muon）",
        "intro": "实现 Muon（2D 权重 Newton-Schulz 正交化 + 1D 参数 AdamW），在 3 折角色与 4+1 两套协议下对 7 模型 × 3 划分做对照；同时包含 Muon 学习率 / weight decay 的 pilot 探索。",
        "code": [
            "`src/muon.py`：MuonAdamW",
            "`src/train_muon_sweep.py`：`--protocol three|valtest`",
            "`tools/analyze_muon.py`：汇总与对比",
            "`src/train_valtest_sweep.py`：4+1 AdamW 对照（见 v4）",
        ],
        "configs": [
            "`results/muon_sweep/{three,valtest}/{split}/{model}/metrics.json`：每 run 的配置/结果",
            "`results/muon_sweep/combined_21.csv`：Muon vs AdamW 对照",
            "`results/muon_pilot/<trial>/<protocol>/<split>/<model>/metrics.json`：pilot 配置",
        ],
        "weights": [
            "`results/muon_sweep/three/{split}/{model}/fold_{k}_best.pt`：7 × 3 × 5 = **105** 个（3 折角色）",
            "`results/muon_sweep/valtest/{split}/{model}/fold_{k}_best.pt`：7 × 3 × 5 = **105** 个（4+1）",
            "`results/muon_pilot/<trial>/<protocol>/<split>/<model>/fold_{k}_best.pt`：**275** 个探索权重",
            "合计 **485** 个 `.pt`",
        ],
        "results": [
            "`results/muon_sweep/combined_21.csv`",
            "`results/muon_sweep/summary_muon_vs_adam.csv`",
            "`results/muon_sweep/pivot_muon_three_206.csv`、`pivot_muon_valtest_206.csv`",
        ],
        "repro": [
            "python src/train_muon_sweep.py --protocol three",
            "python src/train_muon_sweep.py --protocol valtest",
            "python tools/analyze_muon.py",
        ],
        "notes": [
            "Muon 在 direct_1dcnn 等模型上更好，在 lr / mlp / res_mlp 上更差；4+1 权重与 3 折角色权重不可混比。",
            "`muon_pilot` 是探索性 trial，保留供参考；正式 Muon 结果是 `muon_sweep` 的 210 个。",
        ],
        "copies": [
            ("results/muon_sweep", "results/muon_sweep", "exclude_npy"),
            ("results/muon_pilot", "results/muon_pilot", "exclude_npy"),
            ("results/feature_configs.json", "results/feature_configs.json", "file"),
            ("results/figures/muon_comparison.png", "results/figures/muon_comparison.png", "file"),
        ],
    },
    {
        "id": "v4_valtest",
        "branch": "v4-valtest",
        "title": "v4 · 4+1 协议（AdamW，7 模型 × 3 划分，876 维）",
        "base": "5b1e838",
        "base_desc": "muon-optimizer @ 5b1e838",
        "intro": "把协议改成 4+1（4 折训练 / 1 折同时做验证与测试），在 7 模型 × 3 划分上跑 105 次训练；同折早停使 OOF 偏乐观，但作为后续 4+1 的基线。",
        "code": [
            "`src/train_valtest_sweep.py`：4+1 AdamW sweep",
            "`tools/analyze_valtest.py`：汇总",
            "`src/common.py`、`src/models.py`、`src/extra_models.py`",
        ],
        "configs": [
            "`results/valtest_sweep/{split}/{model}/metrics.json`：每 run 的配置/结果",
            "`results/valtest_sweep/oof_losses_valtest.csv`：21 个 OOF 全表",
            "`results/feature_configs.json`：876 维 base 特征定义",
        ],
        "weights": [
            "`results/valtest_sweep/{drug_group,Dplus,E}/{model}/fold_{k}_best.pt`：7 × 3 × 5 = **105** 个",
        ],
        "results": [
            "`results/valtest_sweep/oof_losses_valtest.csv`",
            "`results/valtest_sweep/oof_losses_pivot_valtest_206.csv`、`..._203.csv`",
            "`results/valtest_sweep/valtest_vs_old_21.csv`（与 3 折角色对比）",
        ],
        "repro": [
            "python src/train_valtest_sweep.py",
            "python tools/analyze_valtest.py",
        ],
        "notes": [
            "4+1 是乐观口径（早停看评分折）；不能与 3 折角色结果直接混比。",
            "Muon 4+1 见 v3 分支的 `results/muon_sweep/valtest/`。",
        ],
        "copies": [
            ("results/valtest_sweep", "results/valtest_sweep", "exclude_npy"),
            ("results/feature_configs.json", "results/feature_configs.json", "file"),
            ("results/figures/valtest_protocol.png", "results/figures/valtest_protocol.png", "file"),
        ],
    },
    {
        "id": "v5_supp",
        "branch": "v5-loss-fusion",
        "title": "v5 · 补充实验：损失函数 / 折加权 / 辅助融合（3 折角色，876 维）",
        "base": "99174ef",
        "base_desc": "muon-optimizer @ 99174ef",
        "intro": "三组补充实验：(a) proj_1dcnn 上 4 种损失 × 3 划分 × 3 种子；(b) 5 折测试预测按 n_fit/n_outer 加权；(c) MLP 显式标签关系融合 + α 校准。",
        "code": [
            "`src/train_loss_experiments.py`：损失对照（BCE / label smoothing / class weight / both）",
            "`tools/fold_weighting.py`：折加权",
            "`src/aux_fusion.py`、`src/calibrate_aux_alpha.py`：辅助融合与 α 校准",
            "`tools/plot_loss_experiments.py`",
        ],
        "configs": [
            "`results/aux_fusion/seed42/{split}/mlp/metrics.json`（融合实验）",
            "`results/loss_experiments/{split}/{loss}/seed{s}/metrics.json`",
            "`results/fold_weighting/weights.csv`",
            "`results/feature_configs.json`",
        ],
        "weights": [
            "`results/aux_fusion/seed42/{split}/mlp/fold_{k}_best.pt`：3 划分 × 5 折 = **15** 个",
            "`loss_experiments` / `fold_weighting` **未保存 `.pt`**（只保存 OOF/metrics/submission）",
        ],
        "results": [
            "`results/aux_fusion/seed42/oof_losses_21.csv`",
            "`results/loss_experiments/summary_mean.csv`、`summary.csv`",
            "`results/fold_weighting/summary.csv`",
        ],
        "repro": [
            "python src/train_loss_experiments.py",
            "python tools/fold_weighting.py",
            "python src/aux_fusion.py",
        ],
        "notes": [
            "损失对照中 BCE 最好；标签平滑/类别加权/both 在该设置下明显更差（见 summary_mean.csv）。",
            "折加权只影响测试预测，不改变 OOF（OOF 是各折 outer 预测拼起来的）。",
            "辅助融合整体不如旧多任务/预训练，未进入最终 14 格。",
        ],
        "copies": [
            ("results/aux_fusion", "results/aux_fusion", "exclude_npy"),
            ("results/loss_experiments", "results/loss_experiments", "exclude_npy"),
            ("results/fold_weighting", "results/fold_weighting", "exclude_npy"),
            ("results/feature_configs.json", "results/feature_configs.json", "file"),
            ("results/figures/loss_experiments.png", "results/figures/loss_experiments.png", "file"),
        ],
    },
    {
        "id": "v6_final_handoff_v1",
        "branch": "v6-handoff-dg-953",
        "title": "v6 · Final handoff v1（7 模型，drug_group 3 折角色，953 维 + smoothing 0.001）",
        "base": "a9b49ad",
        "base_desc": "final-handoff-v1-weights @ a9b49ad",
        "intro": "第一个最终交付版本：7 模型统一用 953 维 `base_pca_stats` + 0.001 label smoothing + HPO final 配置，`drug_group` 3 折角色；配套 baseline check 与 res_mlp 对照。",
        "code": [
            "`src/train_final_handoff.py`：`--protocol three --config-set final --smoothing 0.001`",
            "`tools/check_final_effects.py`：baseline 对照",
            "`src/build_features.py`：953 维特征",
        ],
        "configs": [
            "`results/final_handoff/selected_best_config.json`：每模型选中的配置",
            "`results/final_handoff/config_check.csv`：配置核对",
            "`results/final_handoff/summary.csv`：7 模型 OOF206/203",
            "`results/final_handoff_baseline_check/summary.csv`、`results/final_handoff_res_base/summary.csv`：对照",
        ],
        "weights": [
            "`results/final_handoff/{model}/fold_{k}_best.pt`：7 × 5 = **35** 个",
            "`results/final_handoff_baseline_check/{model}/fold_{k}_best.pt`：**25** 个（5 模型 baseline 对照）",
            "`results/final_handoff_res_base/res_mlp/fold_{k}_best.pt`：**5** 个（res_mlp baseline 对照）",
            "合计 **65** 个 `.pt`",
        ],
        "results": [
            "`results/final_handoff/summary.csv`",
            "`results/final_handoff/final_vs_base.csv`、`effect_decomposition.csv`",
            "`results/final_handoff/selected_best_config.json`",
        ],
        "repro": [
            "python src/build_features.py",
            "python src/train_final_handoff.py --protocol three --config-set final --smoothing 0.001",
            "python tools/check_final_effects.py",
        ],
        "notes": [
            "3 折角色；`drug_group` 无同药重叠。",
            "v6 是 handoff v1，后来被 v7（4+1 drug_group）和 v8（4+1 E）取代；当前 `handoff/base_models/` 是 v8，不在本分支。",
        ],
        "copies": [
            ("results/final_handoff", "results/final_handoff", "exclude_npy"),
            ("results/final_handoff_baseline_check", "results/final_handoff_baseline_check", "exclude_npy"),
            ("results/final_handoff_res_base", "results/final_handoff_res_base", "exclude_npy"),
            ("results/transformers", "results/transformers", "default"),
            ("results/feature_configs.json", "results/feature_configs.json", "file"),
        ],
    },
    {
        "id": "v7_final_handoff_v2",
        "branch": "v7-handoff-4plus1-dg",
        "title": "v7 · Final handoff v2（4+1 + drug_group，953 维，AdamW/Muon 候选 + 876 基线）",
        "base": "1bd2a18",
        "base_desc": "final-handoff-v2-4plus1 @ 1bd2a18",
        "intro": "把最终交付切到 4+1 + `drug_group`；每模型比较 4 个候选（AdamW/Muon × 953 `base_pca_stats`+0.001 / 876 base），按 206 OOF 选最佳。",
        "code": [
            "`src/train_final_handoff.py`：`--protocol valtest --optimizer adamw|muon`",
            "`tools/build_final_4plus1_handoff.py`：候选比较与选中打包",
            "`tools/check_final_effects.py`",
        ],
        "configs": [
            "`results/final_4plus1/selected_best_config.json`：每模型选中的候选与候选分数",
            "`results/final_4plus1/selected_summary.csv`：7 模型选中结果",
            "`results/final_4plus1/adamw/summary.csv`、`muon/summary.csv`：两优化器候选明细",
        ],
        "weights": [
            "`results/final_4plus1/adamw/{model}/fold_{k}_best.pt`：7 × 5 = **35** 个",
            "`results/final_4plus1/muon/{model}/fold_{k}_best.pt`：7 × 5 = **35** 个",
            "合计 **70** 个候选 `.pt`；每模型选中 1 个候选（5 折）",
        ],
        "results": [
            "`results/final_4plus1/selected_summary.csv`",
            "`results/final_4plus1/selected_best_config.json`",
            "`results/final_4plus1/adamw/summary.csv`、`muon/summary.csv`",
        ],
        "repro": [
            "python src/train_final_handoff.py --protocol valtest --optimizer adamw --config-set final --smoothing 0.001",
            "python src/train_final_handoff.py --protocol valtest --optimizer muon --config-set final --smoothing 0.001",
            "python tools/build_final_4plus1_handoff.py",
        ],
        "notes": [
            "4+1 是乐观口径；`drug_group` 无同药重叠。",
            "v7 后来被 v8（4+1 E）取代；当前 `handoff/base_models/` 是 v8。",
        ],
        "copies": [
            ("results/final_4plus1", "results/final_4plus1", "exclude_npy"),
            ("results/transformers", "results/transformers", "default"),
            ("results/feature_configs.json", "results/feature_configs.json", "file"),
        ],
    },
    {
        "id": "v8_final_handoff_v3",
        "branch": "v8-handoff-4plus1-e",
        "title": "v8 · Final handoff v3（4+1 + E，953 维，AdamW/Muon 候选 + 876 基线；当前 handoff）",
        "base": "eae94d9",
        "base_desc": "final-handoff-v3-E-4plus1 @ eae94d9（当前 HEAD）",
        "intro": "当前最终基模 handoff：4+1 + `E` 划分；每模型比较 4 个候选（AdamW/Muon × 953+0.001 / 876 base），按 206 OOF 选最佳；6/7 选中 953+0.001，`res_mlp` 选中旧 876。",
        "code": [
            "`src/build_features_e.py`：E 的 953 维特征",
            "`src/train_final_handoff.py`：`--protocol valtest --out-dir results/final_E`",
            "`tools/build_final_e_handoff.py`：选中打包到 `handoff/base_models/`",
            "`handoff/base_models/inference.py`：handoff 推理脚本",
        ],
        "configs": [
            "`handoff/base_models/best_config.json`：每模型候选分数与最终选择",
            "`handoff/base_models/configs.json`、`feature_configs.json`、`manifest.json`",
            "`results/final_E/adamw/summary.csv`、`muon/summary.csv`",
        ],
        "weights": [
            "`results/final_E/adamw/{model}/fold_{k}_best.pt`：**35** 个",
            "`results/final_E/muon/{model}/fold_{k}_best.pt`：**35** 个",
            "`handoff/base_models/weights/{model}/fold_{k}_best.pt`：选中的 **35** 个（与 final_E 选中候选重复）",
            "候选合计 **70** 个 `.pt`；选中包 35 个",
        ],
        "results": [
            "`handoff/base_models/best_config.json`",
            "`handoff/base_models/summary.csv`、`fold_metrics.csv`、`metrics_*.json`",
            "`results/final_E/adamw/summary.csv`、`muon/summary.csv`",
            "`handoff/base_models/predictions/submission_res_mlp.csv`（一个示例提交）",
        ],
        "repro": [
            "python src/build_features_e.py",
            "python src/train_final_handoff.py --protocol valtest --out-dir results/final_E",
            "python tools/build_final_e_handoff.py",
            "python handoff/base_models/inference.py",
        ],
        "notes": [
            "4+1 + E 是双重乐观口径（同折早停 + E 有同药重叠：约 7.6% 记录 / 13.1% 阳性）。",
            "当前 `handoff/base_models/` 即本分支选中包；v6/v7 的旧 handoff 在各自分支。",
        ],
        "copies": [
            ("results/final_E", "results/final_E", "exclude_npy"),
            ("handoff/base_models", "handoff/base_models", "exclude_npy"),
            ("results/transformers_E", "results/transformers_E", "default"),
            ("results/feature_configs.json", "results/feature_configs.json", "file"),
        ],
    },
    {
        "id": "v9_v4",
        "branch": "v9-v4-final",
        "title": "v9 · v4 新特征 + 新配方（4+1，7 模型 × 2 划分，3 种子）",
        "base": "eae94d9",
        "base_desc": "final_handoff @ eae94d9 + v4 新增代码/结果",
        "intro": "在 4+1 下对 7 模型 × {drug_group, E} 系统尝试 brainstorm 第 1/2/3 项：raw PCA / raw+stats / cnn_* 特征、预训练+换头微调、EMA、标签平滑、裁剪与 3 种子平均；最终 14 格全部优于旧基线。",
        "code": [
            "`src/train_v4.py`：7 模型 + AdamW/Muon + 4+1 + EMA + 平滑 + joint/pretrain + 裁剪评估",
            "`src/build_features_v4.py`：27 组 fit-only 特征（两套划分）",
            "`src/probe_v4.py`、`src/summarize_v4.py`：特征探针与汇总",
            "`tools/v4_configs.py`、`tools/finalize_v4.py`、`tools/make_selections.py`、`tools/analyze_v4.py`",
            "`tools/load_v4_model.py`：加载 `results/v4/final_weights/` 的 checkpoint 并预测",
            "`tools/build_extra_nostd_specs.py`、`tools/collect_v4_final_weights.py`、`tools/build_v4_report.py`、`tools/build_model_versions.py`",
        ],
        "configs": [
            "`results/v4/configs/final_fast.json`、`final_lr.json`、`final_slowE.json`、`final_slowDG_direct.json`、`final_slowDG_rest.json`：最终 14 格 × 3 种子的配置",
            "`results/v4/configs/selections_all.json`：14 格最终选择",
            "`results/v4/final_weights/<split>/<model>/config.json`、`manifest.json`：seed-42 每格配置",
            "`results/v4/configs/` 下另有 feature screen / fullval / HPO 配置",
        ],
        "weights": [
            "`results/v4/final_weights/{split}/{model}/fold_{0..4}_best.pt`：14 格 × 5 折 = **70** 个（**seed 42**）",
            "`results/v4/final_weights/manifest.json`：每格 run_id、配置、OOF、sha256",
            "注意：14 个最终结果是 seeds 42/43/44 的 **3 种子平均**；本分支权重是 seed 42。seed 43/44 权重可用 `results/v4/configs/final_*.json` + `save_checkpoints=true` 重训。",
        ],
        "results": [
            "`results/v4/final/summary_14.csv`（14 格最终结果，含 206/203、baseline、Δ、clip、avg、aux）",
            "`results/v4/final/summary_14.md`、`results/v4/final/submissions_14.zip`",
            "`results/v4/final/<split>/<model>/metrics.json`、`label_metrics.csv`（逐格 OOF/203 指标）",
            "`results/v4/final_weights/<split>/<model>/fold_metrics.csv`（seed-42 每折验证 loss）",
            "`results/v4/REPORT.md`（完整方法、特征/HPO 发现、14 结果、口径）",
            "`results/v4_probe/`（特征探针的 summary/pivot，无 `.pt`）",
        ],
        "repro": [
            "python src/build_features_v4.py --splits drug_group,E --specs all",
            "python tools/build_extra_nostd_specs.py",
            "python src/train_v4.py --configs results/v4/configs/final_fast.json --out-dir results/v4/runs --features-root results/v4 --mapping-root results/v4/mappings",
            "python src/train_v4.py --configs results/v4/configs/final_lr.json ...",
            "python src/train_v4.py --configs results/v4/configs/final_slowE.json ...",
            "python src/train_v4.py --configs results/v4/configs/final_slowDG_direct.json ...",
            "python src/train_v4.py --configs results/v4/configs/final_slowDG_rest.json ...",
            "python tools/make_selections.py --configs ... --out results/v4/configs/selections_all.json",
            "python tools/finalize_v4.py --selections results/v4/configs/selections_all.json --out-dir results/v4/final",
        ],
        "notes": [
            "4+1 是乐观口径；E 是混合/有泄露划分；14 格在同一 OOF 上按格选最佳，有选择偏差。",
            "本分支不包含 17 GB 特征缓存（`results/v4/features_*`）与 4.7 GB 中间 runs；只保留最终权重、配置、metrics、submission 与报告。",
            "加载 checkpoint 用 `tools/load_v4_model.py`；已验证 fold val loss 与 `fold_metrics.csv` 完全一致。",
        ],
        "copies": [
            ("results/v4/final_weights", "results/v4/final_weights", "exclude_npy"),
            ("results/v4/configs", "results/v4/configs", "default"),
            ("results/v4/final", "results/v4/final", "v4_final"),
            ("results/v4_probe", "results/v4_probe", "exclude_npy"),
            ("results/v4/REPORT.md", "results/v4/REPORT.md", "file"),
        ],
    },
    {
        "id": "lightgbm",
        "branch": "lightgbm-handoff",
        "title": "LightGBM 队友交付（drug_group 3 折角色，888 维 base_stats）",
        "base": "eae94d9",
        "base_desc": "final_handoff @ eae94d9",
        "intro": "队友的 LightGBM 交付包：888 维 base_stats，5 折 drug_group；包含训练脚本、数据契约、回传 OOF/metrics 与集成说明。",
        "code": [
            "`handoff/lightgbm/train_lightgbm.py`：训练脚本",
            "`src/pack_lightgbm_handoff.py`：打包脚本",
            "`src/build_features.py`：特征生成（如需重建）",
        ],
        "configs": [
            "`handoff/lightgbm/manifest.json`：数据/特征/分折契约",
            "`handoff/lightgbm/README.md`：交付说明",
            "`handoff/lightgbm/lightgbm_results/metrics.json`：训练参数与指标",
        ],
        "weights": [
            "**未保存 LightGBM 模型文件**（0 个权重）；`handoff/lightgbm/lightgbm_results/` 有 metrics / fold_metrics / label_metrics（OOF/test `.npy` 未入库）。",
            "训练数据/特征 npz 未入库（原始数据需 Kaggle 下载，按 `handoff/lightgbm/README.md` 重建）。",
        ],
        "results": [
            "`handoff/lightgbm/lightgbm_results/metrics.json`（OOF206 0.027475 / OOF203 0.020883）",
            "`handoff/lightgbm/lightgbm_results/fold_metrics.csv`、`label_metrics.csv`",
        ],
        "repro": [
            "python handoff/lightgbm/train_lightgbm.py",
        ],
        "notes": [
            "LightGBM 是独立基模型/融合对照，不属于 7 个 PyTorch 基模的 v0–v9 版本序列。",
            "没有模型权重文件；只有结果与训练脚本。",
        ],
        "copies": [
            ("handoff/lightgbm", "handoff/lightgbm", "lightgbm"),
            ("src/pack_lightgbm_handoff.py", "src/pack_lightgbm_handoff.py", "file"),
            ("src/build_features.py", "src/build_features.py", "file"),
        ],
    },
]

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def run(cmd: list[str], cwd: Path = ROOT, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd))
    return subprocess.run(cmd, cwd=str(cwd), check=check, text=True, capture_output=capture, encoding="utf-8", errors="replace")


def git_out(args: list[str], cwd: Path = ROOT) -> str:
    return subprocess.check_output(["git", *args], cwd=str(cwd), text=True, encoding="utf-8", errors="replace")


def branch_exists(name: str) -> bool:
    return bool(git_out(["branch", "--list", name]).strip())


def ignore_for(mode: str):
    def ignore(dir_path: str, names: list[str]):
        out = set()
        for n in names:
            if n in {"__pycache__", ".git", ".pytest_cache"} or n.endswith(".pyc"):
                out.add(n)
            elif mode in {"exclude_npy", "v4_final", "lightgbm"} and n.endswith(".npy"):
                out.add(n)
            elif mode == "v4_final" and n == "submission.csv":
                out.add(n)
            elif mode == "lightgbm" and (n.endswith(".npz") or n in {"folds.csv"} or n.startswith("targets_")):
                out.add(n)
        return out
    return ignore


def copy_path(src_rel: str, dest_rel: str, mode: str, wt: Path) -> None:
    src = ROOT / src_rel
    dst = wt / dest_rel
    if not src.exists():
        print(f"  [skip] missing {src_rel}")
        return
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=ignore_for(mode))


def extract_base(base: str, wt: Path) -> None:
    tree = git_out(["ls-tree", "-r", "--name-only", base]).splitlines()
    prefixes = ("src/", "tools/", "data/processed/", "MoA_CV_v1_seed42(1)/")
    root_files = {"requirements.txt", "run_overnight.py"}
    paths = []
    for p in tree:
        if p.startswith(prefixes) or p in root_files or ("/" not in p and p.endswith(".md")):
            paths.append(p)
    if not paths:
        raise RuntimeError(f"no paths selected for base {base}")
    archive = SCRATCH / f"base_{base}.zip"
    run(["git", "archive", "--format=zip", "-o", str(archive), base, *paths])
    with zipfile.ZipFile(archive) as z:
        z.extractall(wt)
    # Preserve the original project README under a separate name; our version README replaces README.md.
    orig = wt / "README.md"
    if orig.exists():
        orig.replace(wt / "PROJECT_README.md")


def fmt_table(df: pd.DataFrame, cols: list[str], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                vals.append("—" if pd.isna(v) else f"{v:.6f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def results_section(spec: dict, long: pd.DataFrame) -> str:
    vid = spec["id"]
    lines: list[str] = []
    if vid == "v1_hpo":
        hpo = pd.read_csv(ROOT / "results/hpo/summary.csv")
        t = hpo[["model", "baseline_oof206", "best_oof206", "delta_206", "Dplus_oof206", "E_oof206", "best_config"]].copy()
        t.columns = ["model", "baseline206", "best206", "Δ206", "D+206", "E206", "best_config"]
        lines.append(fmt_table(t, list(t.columns), list(t.columns)))
        lines.append("\n- 完整 206/203：`results/hpo/summary.csv`、`results/hpo/oof_losses_best_21.csv`。")
        return "\n".join(lines)
    if vid == "v5_supp":
        aux = pd.read_csv(ROOT / "results/aux_fusion/seed42/oof_losses_21.csv")
        t = aux[["split", "model", "oof_logloss_206", "oof_logloss_203_excl_dominant", "oof_direct_logloss", "oof_indirect_logloss", "legacy_aux_oof_logloss"]].copy()
        t.columns = ["split", "model", "fused206", "fused203", "direct206", "indirect206", "legacy_aux206"]
        lines.append("**辅助融合（mlp，seed 42，3 折角色）**\n")
        lines.append(fmt_table(t, list(t.columns), list(t.columns)))
        loss = pd.read_csv(ROOT / "results/loss_experiments/summary_mean.csv")
        lp = loss.pivot_table(index="loss", columns="split", values="oof206_mean").reset_index()
        lp = lp.rename(columns={"Dplus": "D+", "drug_group": "drug_group", "E": "E"})
        cols = ["loss"] + [c for c in ["drug_group", "D+", "E"] if c in lp.columns]
        lines.append("\n**损失函数对照（proj_1dcnn，3 seeds 均值，OOF206）**\n")
        lines.append(fmt_table(lp, cols, cols))
        fw = pd.read_csv(ROOT / "results/fold_weighting/summary.csv")
        lines.append(f"\n**折加权**：`results/fold_weighting/summary.csv`（{len(fw)} 行；OOF 不变，只改 test 5 折预测加权）。")
        return "\n".join(lines)
    if vid == "v9_v4":
        s = pd.read_csv(ROOT / "results/v4/final/summary_14.csv")
        t = s[["split", "model", "feature", "optimizer", "seeds", "oof_logloss_206", "oof_logloss_203_excl_dominant", "clip", "avg_kind", "aux_mode"]].copy()
        t.columns = ["split", "model", "feature", "opt", "seeds", "OOF206", "OOF203", "clip", "avg", "aux"]
        lines.append(fmt_table(t, list(t.columns), list(t.columns)))
        lines.append("\n- 7 模型均值：E **0.017770**、drug_group **0.019922**（旧基线 0.018606 / 0.020901）。")
        lines.append("- 完整说明见 `results/v4/REPORT.md`；每格指标见 `results/v4/final/<split>/<model>/metrics.json`。")
        return "\n".join(lines)
    # generic
    d = long[long.version_id == vid].copy()
    if vid == "v2_aux":
        d["oof206"] = d["oof206"].map(lambda v: f"{v:.6f}")
        d["oof206_std"] = d["oof206_std"].map(lambda v: f"{v:.6f}")
        d["oof203"] = d["oof203"].map(lambda v: f"{v:.6f}")
        t = d[["split", "model", "oof206", "oof206_std", "oof203"]].copy()
        t.columns = ["split", "model", "206 mean", "206 std", "203 mean"]
        lines.append(fmt_table(t, list(t.columns), list(t.columns)))
    else:
        t = d[["split", "model", "protocol", "features", "optimizer", "oof206", "oof203"]].copy()
        t.columns = ["split", "model", "protocol", "features", "optimizer", "OOF206", "OOF203"]
        lines.append(fmt_table(t, list(t.columns), list(t.columns)))
    # summary line
    sub = long[long.version_id == vid]
    if len(sub):
        best = sub.sort_values("oof206").iloc[0]
        if vid != "lightgbm":
            means = sub.groupby("split")["oof206"].mean().to_dict()
            mean_txt = "；".join(f"{k}={v:.6f}" for k, v in means.items())
            lines.append(f"\n- 7 模型均值 OOF206：{mean_txt}")
        lines.append(f"- 最佳单模型：`{best['model']}`（{best['split']}，{best['oof206']:.6f}）")
    return "\n".join(lines)


def build_readme(spec: dict, long: pd.DataFrame) -> str:
    lines = [
        f"# {spec['title']}",
        "",
        f"> 分支：`{spec['branch']}` · 基于 `{spec['base']}`（{spec['base_desc']}） · 生成：2026-12-21",
        "",
        "## 这个分支做什么",
        "",
        spec["intro"],
        "",
        "## 代码路径",
        "",
    ]
    lines += [f"- {x}" for x in spec["code"]]
    lines += ["", "## 配置路径", ""]
    lines += [f"- {x}" for x in spec["configs"]]
    lines += ["", "## 权重路径", ""]
    lines += [f"- {x}" for x in spec["weights"]]
    lines += ["", "## 结果", ""]
    lines.append(results_section(spec, long))
    lines += ["", "结果文件：", ""]
    lines += [f"- {x}" for x in spec["results"]]
    lines += ["", "## 复现", "", "```powershell"]
    lines += spec["repro"]
    lines += ["```", "", "## 口径与注意", ""]
    lines += [f"- {x}" for x in spec["notes"]]
    lines += [
        "",
        "## 目录说明",
        "",
        "- `src/`、`tools/`：该版本的代码快照；`data/processed/`、`MoA_CV_v1_seed42(1)/`：分折与标签（原始 `lish-moa/` 需从 Kaggle 下载）。",
        "- `results/`：该版本的配置、权重、metrics/summary；为控制分支体积，`oof.npy` / `test_mean.npy` / 特征缓存未入库，可按代码与配置重建。",
        "- `PROJECT_README.md`：原仓库 README（保留项目总览与历史说明）。",
        "",
    ]
    return "\n".join(lines)


def build_branch(spec: dict, long: pd.DataFrame) -> None:
    branch = spec["branch"]
    if branch_exists(branch):
        raise RuntimeError(f"branch already exists: {branch}")
    wt = SCRATCH / branch
    if wt.exists():
        shutil.rmtree(wt)
    wt.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "worktree", "add", "--orphan", "-b", branch, str(wt)])
    try:
        extract_base(spec["base"], wt)
        if spec["id"] == "v9_v4":
            # v4 code is newer than the base commit; copy the current code snapshot.
            for d in ["src", "tools"]:
                copy_path(d, d, "default", wt)
            copy_path("requirements.txt", "requirements.txt", "file", wt)
        for src_rel, dest_rel, mode in spec["copies"]:
            copy_path(src_rel, dest_rel, mode, wt)
        # minimal .gitignore so weights/results are not hidden by the historical ignore rules
        (wt / ".gitignore").write_text(
            "venv/\nlish-moa/\nlish-moa.zip\n__pycache__/\n*.py[cod]\n.scratch/\n*.npy\n*.npz\n",
            encoding="utf-8",
        )
        (wt / "README.md").write_text(build_readme(spec, long), encoding="utf-8")
        run(["git", "add", "-A"], cwd=wt)
        n_staged = len(git_out(["diff", "--cached", "--name-only"]).splitlines()) if False else None
        run(["git", "commit", "-m", f"{spec['title']}（{branch}）"], cwd=wt)
        n_pt = len(list(wt.rglob("*.pt")))
        print(f"[done] {branch}: {n_pt} .pt, commit {git_out(['rev-parse', '--short', 'HEAD'], cwd=wt).strip()}")
    finally:
        run(["git", "worktree", "remove", "--force", str(wt)], check=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="version ids to build (default: all)")
    args = ap.parse_args(argv)
    long = pd.read_csv(LONG)
    specs = SPECS
    if args.only:
        want = set(args.only)
        specs = [s for s in SPECS if s["id"] in want or s["branch"] in want]
        if not specs:
            raise SystemExit(f"no matching versions: {args.only}")
    for spec in specs:
        print(f"\n=== {spec['id']} -> {spec['branch']} ===")
        build_branch(spec, long)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

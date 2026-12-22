# v4 · 4+1 协议（AdamW，7 模型 × 3 划分，876 维）

> 分支：`v4-valtest` · 基于 `5b1e838`（muon-optimizer @ 5b1e838） · 生成：2026-12-21

## 这个分支做什么

把协议改成 4+1（4 折训练 / 1 折同时做验证与测试），在 7 模型 × 3 划分上跑 105 次训练；同折早停使 OOF 偏乐观，但作为后续 4+1 的基线。

## 代码路径

- `src/train_valtest_sweep.py`：4+1 AdamW sweep
- `tools/analyze_valtest.py`：汇总
- `src/common.py`、`src/models.py`、`src/extra_models.py`

## 配置路径

- `results/valtest_sweep/{split}/{model}/metrics.json`：每 run 的配置/结果
- `results/valtest_sweep/oof_losses_valtest.csv`：21 个 OOF 全表
- `results/feature_configs.json`：876 维 base 特征定义

## 权重路径

- `results/valtest_sweep/{drug_group,Dplus,E}/{model}/fold_{k}_best.pt`：7 × 3 × 5 = **105** 个

## 结果

| split | model | protocol | features | optimizer | OOF206 | OOF203 |
|---|---|---|---|---|---|---|
| drug_group | lr | 4+1 (AdamW) | base 876 | AdamW | 0.023667 | 0.022794 |
| drug_group | mlp | 4+1 (AdamW) | base 876 | AdamW | 0.020534 | 0.019266 |
| drug_group | res_mlp | 4+1 (AdamW) | base 876 | AdamW | 0.020211 | 0.019443 |
| drug_group | proj_1dcnn | 4+1 (AdamW) | base 876 | AdamW | 0.020790 | 0.019056 |
| drug_group | direct_1dcnn | 4+1 (AdamW) | base 876 | AdamW | 0.022249 | 0.020549 |
| drug_group | clustered_branch_1dcnn | 4+1 (AdamW) | base 876 | AdamW | 0.023026 | 0.021177 |
| drug_group | deepinsight_2dcnn | 4+1 (AdamW) | base 876 | AdamW | 0.022220 | 0.020086 |
| Dplus | lr | 4+1 (AdamW) | base 876 | AdamW | 0.023950 | 0.022929 |
| Dplus | mlp | 4+1 (AdamW) | base 876 | AdamW | 0.020530 | 0.019540 |
| Dplus | res_mlp | 4+1 (AdamW) | base 876 | AdamW | 0.020163 | 0.019318 |
| Dplus | proj_1dcnn | 4+1 (AdamW) | base 876 | AdamW | 0.020734 | 0.019139 |
| Dplus | direct_1dcnn | 4+1 (AdamW) | base 876 | AdamW | 0.022616 | 0.020627 |
| Dplus | clustered_branch_1dcnn | 4+1 (AdamW) | base 876 | AdamW | 0.022939 | 0.021194 |
| Dplus | deepinsight_2dcnn | 4+1 (AdamW) | base 876 | AdamW | 0.021665 | 0.020189 |
| E | lr | 4+1 (AdamW) | base 876 | AdamW | 0.021544 | 0.021507 |
| E | mlp | 4+1 (AdamW) | base 876 | AdamW | 0.017886 | 0.017886 |
| E | res_mlp | 4+1 (AdamW) | base 876 | AdamW | 0.017998 | 0.017991 |
| E | proj_1dcnn | 4+1 (AdamW) | base 876 | AdamW | 0.017986 | 0.017967 |
| E | direct_1dcnn | 4+1 (AdamW) | base 876 | AdamW | 0.020112 | 0.019872 |
| E | clustered_branch_1dcnn | 4+1 (AdamW) | base 876 | AdamW | 0.020690 | 0.020409 |
| E | deepinsight_2dcnn | 4+1 (AdamW) | base 876 | AdamW | 0.018476 | 0.018431 |

- 7 模型均值 OOF206：Dplus=0.021799；E=0.019242；drug_group=0.021814
- 最佳单模型：`mlp`（E，0.017886）

结果文件：

- `results/valtest_sweep/oof_losses_valtest.csv`
- `results/valtest_sweep/oof_losses_pivot_valtest_206.csv`、`..._203.csv`
- `results/valtest_sweep/valtest_vs_old_21.csv`（与 3 折角色对比）

## 复现

```powershell
python src/train_valtest_sweep.py
python tools/analyze_valtest.py
```

## 口径与注意

- 4+1 是乐观口径（早停看评分折）；不能与 3 折角色结果直接混比。
- Muon 4+1 见 v3 分支的 `results/muon_sweep/valtest/`。

## 目录说明

- `src/`、`tools/`：该版本的代码快照；`data/processed/`、`MoA_CV_v1_seed42(1)/`：分折与标签（原始 `lish-moa/` 需从 Kaggle 下载）。
- `results/`：该版本的配置、权重、metrics/summary；为控制分支体积，`oof.npy` / `test_mean.npy` / 特征缓存未入库，可按代码与配置重建。
- `PROJECT_README.md`：原仓库 README（保留项目总览与历史说明）。

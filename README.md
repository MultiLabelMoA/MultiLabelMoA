# v3 · Muon 优化器对照（7 模型 × 3 划分 × 2 协议，876 维）

> 分支：`v3-muon` · 基于 `5b1e838`（muon-optimizer @ 5b1e838（4+1 checkpoints + Muon）） · 生成：2026-12-21

## 这个分支做什么

实现 Muon（2D 权重 Newton-Schulz 正交化 + 1D 参数 AdamW），在 3 折角色与 4+1 两套协议下对 7 模型 × 3 划分做对照；同时包含 Muon 学习率 / weight decay 的 pilot 探索。

## 代码路径

- `src/muon.py`：MuonAdamW
- `src/train_muon_sweep.py`：`--protocol three|valtest`
- `tools/analyze_muon.py`：汇总与对比
- `src/train_valtest_sweep.py`：4+1 AdamW 对照（见 v4）

## 配置路径

- `results/muon_sweep/{three,valtest}/{split}/{model}/metrics.json`：每 run 的配置/结果
- `results/muon_sweep/combined_21.csv`：Muon vs AdamW 对照
- `results/muon_pilot/<trial>/<protocol>/<split>/<model>/metrics.json`：pilot 配置

## 权重路径

- `results/muon_sweep/three/{split}/{model}/fold_{k}_best.pt`：7 × 3 × 5 = **105** 个（3 折角色）
- `results/muon_sweep/valtest/{split}/{model}/fold_{k}_best.pt`：7 × 3 × 5 = **105** 个（4+1）
- `results/muon_pilot/<trial>/<protocol>/<split>/<model>/fold_{k}_best.pt`：**275** 个探索权重
- 合计 **485** 个 `.pt`

## 结果

| split | model | protocol | features | optimizer | OOF206 | OOF203 |
|---|---|---|---|---|---|---|
| Dplus | clustered_branch_1dcnn | 3-role (Muon) | base 876 | Muon | 0.022618 | 0.020561 |
| Dplus | clustered_branch_1dcnn | 4+1 (Muon) | base 876 | Muon | 0.022022 | 0.020430 |
| Dplus | deepinsight_2dcnn | 3-role (Muon) | base 876 | Muon | 0.021791 | 0.020486 |
| Dplus | deepinsight_2dcnn | 4+1 (Muon) | base 876 | Muon | 0.020780 | 0.020029 |
| Dplus | direct_1dcnn | 3-role (Muon) | base 876 | Muon | 0.021954 | 0.020523 |
| Dplus | direct_1dcnn | 4+1 (Muon) | base 876 | Muon | 0.021678 | 0.020411 |
| Dplus | lr | 3-role (Muon) | base 876 | Muon | 0.028597 | 0.027118 |
| Dplus | lr | 4+1 (Muon) | base 876 | Muon | 0.025762 | 0.024913 |
| Dplus | mlp | 3-role (Muon) | base 876 | Muon | 0.022083 | 0.020752 |
| Dplus | mlp | 4+1 (Muon) | base 876 | Muon | 0.021456 | 0.020146 |
| Dplus | proj_1dcnn | 3-role (Muon) | base 876 | Muon | 0.021052 | 0.019502 |
| Dplus | proj_1dcnn | 4+1 (Muon) | base 876 | Muon | 0.020378 | 0.019317 |
| Dplus | res_mlp | 3-role (Muon) | base 876 | Muon | 0.022742 | 0.021506 |
| Dplus | res_mlp | 4+1 (Muon) | base 876 | Muon | 0.022646 | 0.021485 |
| E | clustered_branch_1dcnn | 3-role (Muon) | base 876 | Muon | 0.020307 | 0.019648 |
| E | clustered_branch_1dcnn | 4+1 (Muon) | base 876 | Muon | 0.019533 | 0.019365 |
| E | deepinsight_2dcnn | 3-role (Muon) | base 876 | Muon | 0.019500 | 0.018981 |
| E | deepinsight_2dcnn | 4+1 (Muon) | base 876 | Muon | 0.018854 | 0.018793 |
| E | direct_1dcnn | 3-role (Muon) | base 876 | Muon | 0.020480 | 0.019848 |
| E | direct_1dcnn | 4+1 (Muon) | base 876 | Muon | 0.019477 | 0.019297 |
| E | lr | 3-role (Muon) | base 876 | Muon | 0.025664 | 0.025182 |
| E | lr | 4+1 (Muon) | base 876 | Muon | 0.023455 | 0.023404 |
| E | mlp | 3-role (Muon) | base 876 | Muon | 0.020213 | 0.019632 |
| E | mlp | 4+1 (Muon) | base 876 | Muon | 0.018828 | 0.018770 |
| E | proj_1dcnn | 3-role (Muon) | base 876 | Muon | 0.019006 | 0.018486 |
| E | proj_1dcnn | 4+1 (Muon) | base 876 | Muon | 0.017944 | 0.017839 |
| E | res_mlp | 3-role (Muon) | base 876 | Muon | 0.020728 | 0.020263 |
| E | res_mlp | 4+1 (Muon) | base 876 | Muon | 0.020189 | 0.020100 |
| drug_group | clustered_branch_1dcnn | 3-role (Muon) | base 876 | Muon | 0.022622 | 0.020566 |
| drug_group | clustered_branch_1dcnn | 4+1 (Muon) | base 876 | Muon | 0.021976 | 0.020358 |
| drug_group | deepinsight_2dcnn | 3-role (Muon) | base 876 | Muon | 0.022616 | 0.020401 |
| drug_group | deepinsight_2dcnn | 4+1 (Muon) | base 876 | Muon | 0.021034 | 0.019963 |
| drug_group | direct_1dcnn | 3-role (Muon) | base 876 | Muon | 0.022627 | 0.020296 |
| drug_group | direct_1dcnn | 4+1 (Muon) | base 876 | Muon | 0.021768 | 0.020336 |
| drug_group | lr | 3-role (Muon) | base 876 | Muon | 0.029696 | 0.026895 |
| drug_group | lr | 4+1 (Muon) | base 876 | Muon | 0.025809 | 0.024890 |
| drug_group | mlp | 3-role (Muon) | base 876 | Muon | 0.022899 | 0.020969 |
| drug_group | mlp | 4+1 (Muon) | base 876 | Muon | 0.021624 | 0.020026 |
| drug_group | proj_1dcnn | 3-role (Muon) | base 876 | Muon | 0.021533 | 0.019494 |
| drug_group | proj_1dcnn | 4+1 (Muon) | base 876 | Muon | 0.020398 | 0.018919 |
| drug_group | res_mlp | 3-role (Muon) | base 876 | Muon | 0.023251 | 0.021334 |
| drug_group | res_mlp | 4+1 (Muon) | base 876 | Muon | 0.022543 | 0.021238 |

- 7 模型均值 OOF206：Dplus=0.022540；E=0.020298；drug_group=0.022885
- 最佳单模型：`proj_1dcnn`（E，0.017944）

结果文件：

- `results/muon_sweep/combined_21.csv`
- `results/muon_sweep/summary_muon_vs_adam.csv`
- `results/muon_sweep/pivot_muon_three_206.csv`、`pivot_muon_valtest_206.csv`

## 复现

```powershell
python src/train_muon_sweep.py --protocol three
python src/train_muon_sweep.py --protocol valtest
python tools/analyze_muon.py
```

## 口径与注意

- Muon 在 direct_1dcnn 等模型上更好，在 lr / mlp / res_mlp 上更差；4+1 权重与 3 折角色权重不可混比。
- `muon_pilot` 是探索性 trial，保留供参考；正式 Muon 结果是 `muon_sweep` 的 210 个。

## 目录说明

- `src/`、`tools/`：该版本的代码快照；`data/processed/`、`MoA_CV_v1_seed42(1)/`：分折与标签（原始 `lish-moa/` 需从 Kaggle 下载）。
- `results/`：该版本的配置、权重、metrics/summary；为控制分支体积，`oof.npy` / `test_mean.npy` / 特征缓存未入库，可按代码与配置重建。
- `PROJECT_README.md`：原仓库 README（保留项目总览与历史说明）。

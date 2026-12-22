#!/usr/bin/env python3
"""Build results/v4/REPORT.md from the final 14-row summary."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "v4" / "final"
OUT = ROOT / "results" / "v4" / "REPORT.md"

METHOD = r"""# v4 实验报告：7 个基模 × {drug_group, E} 的 4+1 复现与提升

> 本报告对应 `results/v4/`：在既有 4+1（4 折训练 / 1 折验证+测试）协议下，对 7 个基模在 `drug_group` 与 `E` 两套划分上系统尝试 brainstorm 的第 1/2/3 项，并做特征筛选、超参搜索与 3 种子平均。最终 14 个结果 = 7 模型 × 2 划分，每格取该格最佳配置的 3 种子平均 OOF（`summary_14.csv`）。

## 1. 协议与基线

- **划分**：`data/processed/folds_drug_group.csv` 与 `MoA_CV_v1_seed42(1)/folds_E.csv`。
- **4+1**：第 k 折 `fit = outer_fold != k`（80%），`val+test = outer_fold == k`；早停、最佳 epoch、OOF 与测试预测都在同一折上（与既有 `final_E` / `final_4plus1` 相同，属于**乐观口径**）。
- **特征**：所有 scaler / PCA / QuantileTransformer / 行统计 / 聚类顺序 / DeepInsight 映射都只在当折 4 折 `fit` 上拟合；测试集只 transform。E 的 `std_pca_stats` 与旧 `results/features_E` 逐位一致（max abs diff = 0）。
- **基线**（每模型在既有交付包中选中的 4+1 OOF206）：E = `final_E` 选中候选；drug_group = `final_4plus1` 选中候选（其 drug_group 特征为旧 3 折-fit 缓存，与本轮 4 折-fit 缓存略有口径差异，见 §6）。
- **训练**：`WeightedSmoothedBCE(smoothing=0.001)`；早停/OOF/测试用硬标签 206 列 BCE；batch 512；plateau scheduler；grad clip 5.0；seed 42/43/44。
- **`ctl_vehicle`**：训练只含 `trt_cp`（旧流水线已如此）；测试 358 条 ctl 行预测置 0；本轮未改。

## 2. 第 1 项：损失 / 种子 / EMA / 裁剪

- **标签平滑**：0.001 为主；fold-0 扫过 0 / 0.0005 / 0.001 / 0.002 / 0.005；0.002 以上明显变差，0.001 与 0.0005 接近。保留 0.001。
- **预测裁剪**：对种子平均 OOF 在 `{0, 1e-5, 3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 7e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2}` 上选全局 clip；`lr` 收益最大（~5e-4），其余模型 0–1e-4；最终表中 `clip` 列为选中值，同时保留 raw 列。
- **多种子平均**：每格 3 个种子（42/43/44）；同时比较概率平均与 logit 平均，取 OOF 更优者（`avg_kind` 列）。种子平均相对单种子通常再降 1e-4–4e-4。
- **EMA**：`ema_decay=0.98`（另测 0.99）；EMA 权重与 raw 权重同时评估、保留更优状态。对 `res_mlp` 稳定有效（E/DG 最终都选中 EMA 0.98）；对 mlp 基本无效；对部分 CNN 有 0–1e-4 收益。
- **Muon**：沿用既有 `MuonAdamW`（2D 权重正交化 + 1D AdamW）；在 `direct_1dcnn`（drug_group）上明显优于 AdamW（最终选中），在 `lr/mlp/res_mlp` 上明显更差，`proj_1dcnn` 在 E 上略差。
- **结论**：3 种子 + EMA + 裁剪是低风险稳定收益；标签平滑 0.001 保留。

## 3. 第 2 项：特征预处理

本轮为两套 4+1 划分各构建了 27 组 fit-only 特征（`src/build_features_v4.py`，共 ~17 GB），并额外构建 5 组 unstandardized PCA 特征（`tools/build_extra_nostd_specs.py`）。主要发现：

1. **raw PCA-only 不是普适，但收益很大**：`lr` 上 E 从 0.0215 → 0.0186（−0.0029）、drug_group 从 0.0236 → 0.0207（−0.0029）；`proj_1dcnn` 上 E 0.0180 → 0.0176；`direct_1dcnn` 上 E 0.0199 → 0.0184（raw_pca_g30_c10）。
2. **unstandardized PCA 往往更好**：`raw_pca_nostd`（不逐主成分标准化）在 `mlp` 上 E/DG 都最好（E 0.017678、DG 0.019730，对比 953d 的 0.017847/0.020506），在 `proj_1dcnn` E 也最好；`std_pca_nostd` 不如 `raw_pca_nostd`，说明“原始值 PCA + 不标准化得分”是关键，而非单纯去掉标准化。
3. **CNNs 仍偏好 953d / raw PCA + stats 的布局**：`clustered_branch_1dcnn` 在 E 用 `cnn_raw_pca_stats`、DG 用 `cnn_rg_pca_stats`；`deepinsight_2dcnn` 在 E 用 `cnn_raw_pca_stats`、DG 用 `cnn_rg_pca_stats`。`cnn_953` 仍是强基线。
4. **RankGauss/QuantileTransformer**：`rg_pca` 普遍不如 `raw_pca`；`rg_pca_stats` 在部分 CNN/划分（如 DG clustered/deep）有用，但整体不是主收益来源。
5. **256 维 PCA**：`raw_pca256_stats`（200+40+stats+cond）和 `std_pca256_stats` 在 E 的 mlp/proj/lr 上均明显差于 69 维 raw PCA 或 953d；本轮没有复现“256 维输入更好”的方向（如果 256 维指另一套构造，需要单独定义）。
6. **行统计**：`stats`（12 维）与 `stats_extra`（20 维：分位数、零/正比例、L2、MAD）在 `raw_stats`/`raw_stats_extra` 上对 `res_mlp` 有稳定小收益（E `raw_stats`、DG `raw_stats_extra` 成为最佳特征）；对 mlp/proj/lr 不如 raw PCA。
7. **特征选择随划分变化**：例如 `direct_1dcnn` E 偏好 raw PCA，而 DG 偏好 953d + Muon；`clustered/deep` E 偏好 raw PCA + stats，DG 偏好 rg PCA + stats。最终 14 格按格选择。

## 4. 第 3 项：非评分标签迁移

两种方式：

- **联合多任务（joint）**：输出 608 维，损失 = scored BCE + `aux_weight` × aux BCE；早停/OOF 仍只看 206。fold-0 与全 5 折都试过；`mlp` 上 `aux_weight=0.5` 约 −5e-5，弱于预训练；`proj` 上 joint 约 −1.5e-4（弱于预训练）。
- **预训练 + 换头微调（pretrain）**：先用 608 输出 + `aux_weight` 预训练若干 epoch，再把输出头裁成 206 行（复制 scored 行），以 `finetune_lr_scale=0.5` 微调。**这是本轮最稳定的第 3 项收益**：
  - `mlp` E：953d 上 0.017847 → 0.017713（pre10/w0.2）；但 raw_pca_nostd 下预训练收益变小（0.017678 → 0.017682 附近），最终 E mlp 未用预训练。
  - `mlp` DG：raw_pca_nostd 0.019730 → 0.019690（pre10/w0.2），最终选中。
  - `proj` DG：raw_pca_stats 0.019854 → 0.019572（pre20/w0.5，含 ch96/le24），最终选中；E proj 0.017542 → 0.017520（pre20/w0.5），最终选中。
  - `lr` E/DG：预训练带来 ~6e-5 至 3e-4 收益，最终选中。
  - `res_mlp`/`clustered`/`deep`：预训练收益不稳定，最终未选或仅作候选。
- **结论**：预训练+微调是有效的第 3 项；joint 多任务收益较小；aux 权重 0.2–0.5、预训练 10–20 epoch 是较稳区间。

## 5. 调参摘要（按模型）

- **`lr`**：特征 raw PCA（E `raw_pca_g30_c10`，DG `raw_pca`）；lr=0.03/wd=0.01；预训练（E pre10/w0.2，DG pre20/w0.5）；AdamW。E 0.0185 → 种子平均 0.01836；DG 0.0207 → 0.02015。
- **`mlp`**：特征 `raw_pca_nostd`。E 选 `hidden=128, n_layers=4, lr=2e-3, dropout=0.3`（0.017474 单种子）；DG 选 `hidden=256, n_layers=3, lr=1e-3, dropout=0.2 + pre10/w0.2`（0.019690）。E 小容量+高 lr+高 dropout，DG 大容量+预训练。
- **`res_mlp`**：E `raw_stats` + EMA 0.98；DG `raw_stats_extra` + EMA 0.98；其余保持 `hidden=1024, lr=5e-4, dropout=0.2`。Muon 明显更差。
- **`proj_1dcnn`**：E `raw_pca_nostd, lr=2e-3, dropout=0.3, pre20/w0.5`；DG `raw_pca_stats, proj_channels=96, proj_length=24, pre20/w0.5`。E 的 Muon 不如 AdamW，DG 的 Muon 0.05 也不如预训练。
- **`direct_1dcnn`**：E `raw_pca_g30_c10, lr=2e-3, dropout=0.1`（AdamW）；DG `raw_pca_g30_c10, Muon lr=0.005`（Muon 明显优于 AdamW，且 44 维序列比 953 维快得多）。
- **`clustered_branch_1dcnn`**：E `cnn_raw_pca_stats, kernel=5, head_hidden=128, dropout=0.2`；DG `cnn_rg_pca_stats, kernel=5, dropout=0.1`；AdamW。
- **`deepinsight_2dcnn`**：E `cnn_raw_pca_stats, img=48, pca=30, perplexity=20, kernel=5`；DG `cnn_rg_pca_stats` 默认映射（img=32/pca=50/perp=30/kernel=5；img48 全 5 折因并发 OOM 未完成，故保留默认映射）；AdamW。

## 6. 最终 14 个结果

{final_table}

### 6.1 与既有基线的对比

{baseline_table}

## 7. 边界与注意事项

1. **4+1 是乐观口径**：早停直接看评分折；不能与 3 折主结果混比。
2. **E 是混合/有泄露划分**：8 个大药物按记录摊到 5 折，同药重叠约 7.6% 记录 / 13.1% 阳性；`drug_group` 无同药重叠。
3. **选择偏差**：特征/超参/裁剪/概率或 logit 平均均在同一 OOF 上选择；14 格是“每格最佳”，不是无偏估计。严格评估需嵌套 CV。
4. **种子噪声**：同一配置同 seed 重跑存在 ~1e-4–2e-4 的 GPU 非确定性（conv 类更明显）；因此最终用 3 种子平均，单次 fullval 的 <1e-4 差异不应过度解读。
5. **drug_group 基线口径**：既有 `final_4plus1` 的 drug_group 特征来自旧 3 折-fit 缓存，本轮为 4 折-fit；两者特征略有差异，delta 含少量口径差。
6. **部分 slow HPO 未跑满**：DG deep 的 img48/部分映射、DG clustered 的 Muon/pretrain 因并发 GPU OOM 未全部完成；E/DG 慢模型仍有进一步搜索空间。
7. **测试无标签**：不能声称本包在 Kaggle 测试集上一定优于旧包；需提交后看 LB。

## 8. 文件与复现

- 特征：`src/build_features_v4.py`、`tools/build_extra_nostd_specs.py`；缓存 `results/v4/features_{drug_group,E}/`。
- 训练器：`src/train_v4.py`（7 模型、AdamW/Muon、4+1、EMA、平滑、joint/pretrain、裁剪评估）。
- 配置：`results/v4/configs/`（feature screen、fullval、HPO、final seeds）。
- 运行：`results/v4/runs/<run_id>/`（metrics/OOF/test/config）。
- 最终 14 格：`results/v4/final/<split>/<model>/{oof.npy,oof_clipped.npy,test_mean.npy,test_mean_clipped.npy,submission.csv,metrics.json}` 与 `results/v4/final/summary_14.csv`。
- 汇总：`tools/finalize_v4.py`、`tools/make_selections.py`、`tools/analyze_v4.py`、`tools/recover_v4_run.py`。

### 关键命令

```powershell
# 特征（两套 4+1 缓存；约 26 分钟，17 GB）
.\venv\Scripts\python.exe src\build_features_v4.py --splits drug_group,E --specs all
.\venv\Scripts\python.exe tools\build_extra_nostd_specs.py
# 最终 3 种子（fast / slow）
.\venv\Scripts\python.exe src\train_v4.py --configs results\v4\configs\final_fast.json --out-dir results\v4\runs --features-root results\v4 --mapping-root results\v4\mappings
.\venv\Scripts\python.exe src\train_v4.py --configs results\v4\configs\final_lr.json ...
.\venv\Scripts\python.exe src\train_v4.py --configs results\v4\configs\final_slowE.json ...
.\venv\Scripts\python.exe src\train_v4.py --configs results\v4\configs\final_slowDG_direct.json ...
.\venv\Scripts\python.exe src\train_v4.py --configs results\v4\configs\final_slowDG_rest.json ...
# 汇总 14 行
.\venv\Scripts\python.exe tools\make_selections.py --configs results\v4\configs\final_fast.json results\v4\configs\final_lr.json results\v4\configs\final_slowE.json results\v4\configs\final_slowDG_direct.json results\v4\configs\final_slowDG_rest.json --out results\v4\configs\selections_all.json
.\venv\Scripts\python.exe tools\finalize_v4.py --selections results\v4\configs\selections_all.json --out-dir results\v4\final
```
"""


def main() -> int:
    df = pd.read_csv(FINAL / "summary_14.csv")
    cols = [
        "split", "model", "feature", "optimizer", "seeds", "n_features",
        "oof_logloss_206", "oof_logloss_203_excl_dominant", "baseline_206",
        "delta_vs_baseline", "clip", "ema_decay", "aux_mode", "pretrain_epochs",
    ]
    lines = [
        "| split | model | feature | opt | seeds | dim | OOF206 | OOF203 | baseline | Δ206 | clip | EMA | aux | pre |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['split']} | {r['model']} | {r['feature']} | {r['optimizer']} | {r['seeds']} | "
            f"{int(r['n_features'])} | **{r['oof_logloss_206']:.6f}** | {r['oof_logloss_203_excl_dominant']:.6f} | "
            f"{r['baseline_206']:.6f} | {r['delta_vs_baseline']:+.6f} | {r['clip']:g} | {r['ema_decay']:g} | "
            f"{r['aux_mode']} | {int(r['pretrain_epochs'])} |"
        )
    final_table = "\n".join(lines)
    # means
    means = df.groupby("split")[["oof_logloss_206", "baseline_206", "delta_vs_baseline"]].mean()
    mean_lines = ["| split | 7 模型均值 OOF206 | 基线均值 | 平均 Δ |", "|---|---:|---:|---:|"]
    for split, r in means.iterrows():
        mean_lines.append(f"| {split} | {r['oof_logloss_206']:.6f} | {r['baseline_206']:.6f} | {r['delta_vs_baseline']:+.6f} |")
    final_table += "\n\n" + "\n".join(mean_lines)

    bl = df[["split", "model", "baseline_206", "oof_logloss_206", "delta_vs_baseline"]].copy()
    bl = bl.sort_values(["split", "baseline_206"])
    blines = ["| split | model | 旧基线 | 本轮 | Δ |", "|---|---|---:|---:|---:|"]
    for _, r in bl.iterrows():
        blines.append(f"| {r['split']} | {r['model']} | {r['baseline_206']:.6f} | {r['oof_logloss_206']:.6f} | {r['delta_vs_baseline']:+.6f} |")
    baseline_table = "\n".join(blines)

    text = METHOD.replace("{final_table}", final_table).replace("{baseline_table}", baseline_table)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

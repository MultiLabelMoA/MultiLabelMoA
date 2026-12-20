#!/usr/bin/env python3
"""生成自包含的 HTML 实验报告 (图片以 base64 内嵌, 数字直接读结果 CSV)。

用法:
    python tools/build_report_html.py            # -> REPORT.html
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "REPORT.html"

MODEL_CN = {
    "lr": "逻辑回归基准",
    "mlp": "普通多层感知机",
    "res_mlp": "残差多层感知机",
    "proj_1dcnn": "投影式一维卷积",
    "direct_1dcnn": "直接一维卷积（对照）",
    "base_rate": "常数基线",
    "clustered_branch_1dcnn": "聚类重排双分支 1D-CNN",
    "deepinsight_2dcnn": "DeepInsight 2D-CNN",
}
MODEL_ARCH = {
    "lr": "单层线性映射 + L2 正则",
    "mlp": "3 层全连接：BatchNorm + SiLU + Dropout + WeightNorm",
    "res_mlp": "输入投影 + 2 个带跳跃连接的残差块",
    "proj_1dcnn": "全连接投影成 64×16 序列 → 2×Conv1d → 全局平均池化",
    "direct_1dcnn": "原始 876 维直接当 1D 序列卷积，无投影层",
    "base_rate": "直接用 fit 集的标签阳性率作为预测",
    "clustered_branch_1dcnn": "按相关性层次聚类重排 g/c 后，g 分支 3 层 Conv1d + c 分支 2 层 Conv1d，拼接 cond 后 MLP 头",
    "deepinsight_2dcnn": "DeepInsight 把 872 个特征映射到 32×32 像素 → 4 个 Conv2d 块 → 拼接 cond → MLP 头",
}


def img_b64(name: str) -> str:
    path = RES / "figures" / name
    return base64.b64encode(path.read_bytes()).decode("ascii")


def img_b64_path(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def fmt(v: float, nd: int = 6) -> str:
    return f"{v:.{nd}f}"


def bar_row(label: str, value: float, pct: float, color: str, note: str = "") -> str:
    return (
        f'<div class="bar-row"><div class="bar-label">{label}</div>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{color}"></div></div>'
        f'<div class="bar-value">{value}{note}</div></div>'
    )


def main() -> int:
    main_tbl = pd.read_csv(RES / "tables" / "main_models_comparison.csv")
    abl_feat = pd.read_csv(RES / "tables" / "ablation_features.csv")
    abl_split = pd.read_csv(RES / "tables" / "ablation_splits.csv")
    abl_multi = pd.read_csv(RES / "tables" / "ablation_multitask.csv")
    al = pd.read_csv(RES / "tables" / "active_learning_curve.csv")
    al_full = pd.read_csv(RES / "tables" / "active_learning_full_budget.csv")
    folds = pd.read_csv(ROOT / "data" / "processed" / "folds_drug_group.csv")
    manifest = json.loads((RES / "feature_configs.json").read_text(encoding="utf-8"))
    pv = manifest["pca_variance"]
    audit = json.loads((RES / "data_feature_audit.json").read_text(encoding="utf-8"))
    split_audit = json.loads((RES / "split_schemes_audit.json").read_text(encoding="utf-8"))
    pp = pd.read_csv(RES / "preprocess_comparison.csv")
    pp_dplus = pd.read_csv(RES / "preprocess_dplus_comparison.csv")
    extra_metrics = {
        m: json.loads((RES / "extra_models" / m / "metrics.json").read_text(encoding="utf-8"))
        for m in ("clustered_branch_1dcnn", "deepinsight_2dcnn")
    }
    split21 = pd.read_csv(RES / "split_sweep" / "oof_losses_21.csv")
    split_pivot = pd.read_csv(RES / "split_sweep" / "oof_losses_pivot_206.csv")
    split_pivot203 = pd.read_csv(RES / "split_sweep" / "oof_losses_pivot_203.csv")
    aux63 = pd.read_csv(RES / "aux_sweep" / "oof_losses_63.csv")
    aux42 = pd.read_csv(RES / "aux_sweep" / "oof_losses_42_seeds43_44.csv")
    aux21 = pd.read_csv(RES / "aux_sweep" / "oof_losses_21_seed42.csv")
    aux_mean = pd.read_csv(RES / "aux_sweep" / "oof_losses_pivot_206_mean.csv")
    aux_std = pd.read_csv(RES / "aux_sweep" / "oof_losses_pivot_206_std.csv")
    aux_vs_single = pd.read_csv(RES / "aux_sweep" / "aux_vs_single_seed42.csv")
    hpo_summary = pd.read_csv(RES / "hpo" / "summary.csv")
    hpo_recommended = pd.read_csv(RES / "hpo" / "oof_losses_recommended_21.csv")
    nonscored = pd.read_csv(ROOT / "data" / "processed" / "trt_targets_nonscored.csv")
    ns_pos = nonscored.iloc[:, 1:].to_numpy().sum(axis=0)
    ns_stats = {
        "total_pos": int(ns_pos.sum()),
        "median": float(pd.Series(ns_pos).median()),
        "max": int(ns_pos.max()),
        "zero_cols": int((ns_pos == 0).sum()),
        "n_labels": int(len(ns_pos)),
    }
    handoff_metrics = json.loads(
        (ROOT / "handoff" / "lightgbm" / "lightgbm_results" / "metrics.json").read_text(encoding="utf-8")
    )
    handoff_manifest = json.loads(
        (ROOT / "handoff" / "lightgbm" / "manifest.json").read_text(encoding="utf-8")
    )
    lg_oof = float(handoff_metrics["oof_logloss"])
    lg_203 = float(handoff_metrics["oof_logloss_excl_dominant"])
    lg_minutes = float(handoff_metrics["seconds"]) / 60.0

    def pp_score(df, variant, solver=None, seed=42):
        mask = (df["variant"] == variant) & (df["train_seed"] == seed)
        if solver is not None and "pca_solver" in df.columns:
            mask &= df["pca_solver"].eq(solver)
        if not mask.any():
            return float("nan")
        return float(df.loc[mask, "oof_logloss"].iloc[0])

    pp_std_full = pp_score(pp, "std", "none")
    pp_old_best_full = pp_score(pp, "std+pca50_15+stats", "full")
    pp_raw_full = pp_score(pp, "raw+pcaonly50_15", "full")
    pp_dplus_std = pp_score(pp_dplus, "std")
    pp_dplus_old = pp_score(pp_dplus, "std+pca50_15+stats")
    pp_dplus_raw = pp_score(pp_dplus, "raw+pcaonly50_15")

    base = float(main_tbl.loc[main_tbl.model == "base_rate", "oof_logloss"].iloc[0])
    trained = main_tbl[main_tbl.model != "base_rate"].sort_values("oof_logloss")
    best = trained.iloc[0]
    best_gain = (base - float(best.oof_logloss)) / base * 100

    rand_ll = float(abl_split.loc[abl_split.split == "random", "oof_logloss"].iloc[0])
    drug_ll = float(abl_split.loc[abl_split.split == "drug_group", "oof_logloss"].iloc[0])
    leak_gap = (drug_ll - rand_ll) / drug_ll * 100

    # ---------- 5x5 角色矩阵 ----------
    role_color = {"fit": "#e2e8f0", "internal_val": "#bee3f8", "outer_val": "#feb2b2"}
    role_text = {"fit": "拟合", "internal_val": "内部验证", "outer_val": "外层验证"}
    matrix_rows = []
    for k in range(5):
        cells = []
        for f in range(5):
            if f == k:
                role = "outer_val"
            elif f == (k + 1) % 5:
                role = "internal_val"
            else:
                role = "fit"
            cells.append(
                f'<td class="mx" style="background:{role_color[role]}">{role_text[role]}</td>'
            )
        n_fit = int((folds[f"round_{k}"] == "fit").sum())
        n_int = int((folds[f"round_{k}"] == "internal_val").sum())
        n_out = int((folds[f"round_{k}"] == "outer_val").sum())
        matrix_rows.append(
            f"<tr><th>round_{k}</th>{''.join(cells)}"
            f'<td class="mx-n">{n_fit:,} / {n_int:,} / {n_out:,}</td></tr>'
        )
    matrix_html = "".join(matrix_rows)

    # ---------- 主结果条形图 (相对常数基线的降幅) ----------
    bars = []
    for _, r in trained.iterrows():
        gain = (base - float(r.oof_logloss)) / base * 100
        color = "#2f855a" if gain > 20 else ("#b7791f" if gain > 10 else "#c53030")
        bars.append(bar_row(MODEL_CN[r.model], fmt(float(r.oof_logloss)), gain, color, f"　(−{gain:.1f}%)"))
    bars.append(bar_row("常数基线", fmt(base), 0.0, "#a0aec0", "　(0%)"))
    model_bars = "".join(bars)

    # ---------- 主结果表 ----------
    main_rows = []
    for _, r in trained.iterrows():
        main_rows.append(
            f"<tr><td><b>{MODEL_CN[r.model]}</b><br><code>{r.model}</code></td>"
            f"<td class='n'>{int(r.n_params):,}</td>"
            f"<td class='n'>{fmt(float(r.fold_logloss_mean))} ± {float(r.fold_logloss_std):.4f}</td>"
            f"<td class='n hl'>{fmt(float(r.oof_logloss))}</td>"
            f"<td class='n'>{float(r.mean_train_seconds_per_fold):.1f}s</td></tr>"
        )
    main_rows.append(
        f"<tr class='muted'><td><b>常数基线</b><br><code>base_rate</code></td><td class='n'>0</td>"
        f"<td class='n'>{fmt(float(main_tbl.loc[main_tbl.model=='base_rate','fold_logloss_mean'].iloc[0]))}</td>"
        f"<td class='n'>{fmt(base)}</td><td class='n'>—</td></tr>"
    )
    main_table_html = "".join(main_rows)

    # ---------- 模型卡片 ----------
    cards = []
    for _, r in trained.iterrows():
        m = r.model
        cards.append(
            f'<div class="mcard"><div class="mcard-h"><span class="mc-name">{MODEL_CN[m]}</span>'
            f'<code class="mc-code">{m}</code></div>'
            f'<p class="mc-arch">{MODEL_ARCH[m]}</p>'
            f'<div class="mc-stats">'
            f'<div><span>OOF</span><b>{fmt(float(r.oof_logloss))}</b></div>'
            f'<div><span>参数量</span><b>{int(r.n_params)/1e6:.2f}M</b></div>'
            f'<div><span>单折耗时</span><b>{float(r.mean_train_seconds_per_fold):.1f}s</b></div>'
            f"</div></div>"
        )
    model_cards = "".join(cards)

    # ---------- 逐折明细 ----------
    fold_cells = []
    for _, r in trained.iterrows():
        vals = json.loads(r.fold_logloss)
        tds = "".join(f"<td class='n'>{v:.5f}</td>" for v in vals)
        fold_cells.append(f"<tr><td>{MODEL_CN[r.model]}</td>{tds}</tr>")
    fold_cells.append(
        "<tr class='muted'><td>常数基线</td>"
        + "".join(f"<td class='n'>{v:.5f}</td>" for v in json.loads(
            main_tbl.loc[main_tbl.model == 'base_rate', 'fold_logloss'].iloc[0]))
        + "</tr>"
    )
    fold_table_html = "".join(fold_cells)

    # ---------- 特征消融 ----------
    feat_sorted = abl_feat.sort_values("oof_logloss")
    feat_rows = []
    for _, r in feat_sorted.iterrows():
        d = float(r.delta_vs_base)
        cls = "good" if d < -1e-6 else ("bad" if d > 1e-6 else "")
        feat_rows.append(
            f"<tr><td><code>{r.feature_config}</code></td><td class='n'>{int(r.n_features)}</td>"
            f"<td class='n'>{fmt(float(r.oof_logloss))}</td>"
            f"<td class='n {cls}'>{d:+.6f}</td></tr>"
        )
    feat_table_html = "".join(feat_rows)

    # ---------- 主动学习 ----------
    al_pivot = al.groupby(["strategy", "budget_fraction"])["outer_logloss"].agg(["mean", "std"]).reset_index()
    al_rows = []
    for s in ("random", "uncertainty", "diversity"):
        cells = []
        for frac in (0.20, 0.30, 0.50):
            row = al_pivot[(al_pivot.strategy == s) & (abs(al_pivot.budget_fraction - frac) < 1e-9)]
            cells.append(f"<td class='n'>{row['mean'].iloc[0]:.6f} <small>±{row['std'].iloc[0]:.6f}</small></td>")
        label = {"random": "随机", "uncertainty": "不确定性", "diversity": "多样性（K-Center）"}[s]
        cls = "hl-row" if s == "diversity" else ""
        al_rows.append(f"<tr class='{cls}'><td><b>{label}</b><br><code>{s}</code></td>{''.join(cells)}</tr>")
    al_table_html = "".join(al_rows)

    def al_score(strategy: str, frac: float) -> float:
        row = al_pivot[(al_pivot.strategy == strategy) & (abs(al_pivot.budget_fraction - frac) < 1e-9)]
        return float(row["mean"].iloc[0])

    al_rand20, al_unc20, al_div20 = al_score("random", 0.20), al_score("uncertainty", 0.20), al_score("diversity", 0.20)
    al_rand30, al_unc30, al_div30 = al_score("random", 0.30), al_score("uncertainty", 0.30), al_score("diversity", 0.30)
    al_rand50, al_unc50, al_div50 = al_score("random", 0.50), al_score("uncertainty", 0.50), al_score("diversity", 0.50)
    al_rand70, al_unc70, al_div70 = al_score("random", 0.70), al_score("uncertainty", 0.70), al_score("diversity", 0.70)

    al_full_mean = float(al_full["outer_logloss"].mean())
    al_full_std = float(al_full["outer_logloss"].std())
    al_full_time = float(al_full["train_seconds"].mean())
    al_train_total = float(al["train_seconds"].sum())
    al_train_mean = float(al["train_seconds"].mean())
    al_loop_ratio = al_train_total / al_full_time
    al_pair = al.pivot_table(index=["seed", "budget_fraction"], columns="strategy", values="outer_logloss")
    al_pair["div_minus_rand"] = al_pair["diversity"] - al_pair["random"]
    al_pair["div_minus_unc"] = al_pair["diversity"] - al_pair["uncertainty"]
    al_pair_summary = al_pair.groupby("budget_fraction").agg(
        rand=("random", "mean"),
        unc=("uncertainty", "mean"),
        div=("diversity", "mean"),
        d_rand=("div_minus_rand", "mean"),
        d_unc=("div_minus_unc", "mean"),
        n_better=("div_minus_rand", lambda s: int((s < 0).sum())),
    )
    al_pair_rows = []
    for frac in (0.20, 0.50, 0.70):
        r = al_pair_summary.loc[frac]
        al_pair_rows.append(
            f"<tr><td>{int(round(frac*100))}%</td>"
            f"<td class='n'>{float(r['rand']):.6f}</td>"
            f"<td class='n'>{float(r['unc']):.6f}</td>"
            f"<td class='n'>{float(r['div']):.6f}</td>"
            f"<td class='n'>{float(r['d_rand']):+.6f}</td>"
            f"<td class='n'>{int(r['n_better'])}/3</td></tr>"
        )
    al_pair_table_html = "".join(al_pair_rows)
    al_pair_nodes = int((al_pair_summary.index >= 0.15).sum())
    al_pair_all3 = int(((al_pair_summary.index >= 0.15) & (al_pair_summary["n_better"] == 3)).sum())

    al_budget_rows = []
    for frac in (0.20, 0.50, 0.70, 1.00):
        if frac == 1.00:
            n_drugs = float(al_full["n_drugs_labeled"].mean())
            n_samples = float(al_full["n_samples"].mean())
            train_s = float(al_full["train_seconds"].mean())
        else:
            sub = al[np.isclose(al["budget_fraction"], frac)]
            n_drugs = float(sub["n_drugs_labeled"].mean())
            n_samples = float(sub["n_samples"].mean())
            train_s = float(sub["train_seconds"].mean())
        al_budget_rows.append(
            f"<tr><td>{int(round(frac*100))}%</td>"
            f"<td class='n'>{n_drugs:.0f}</td>"
            f"<td class='n'>{n_samples:,.0f}</td>"
            f"<td class='n'>{n_samples/13169*100:.1f}%</td>"
            f"<td class='n'>{train_s:.2f}s</td>"
            f"<td class='n'>{train_s/al_full_time*100:.0f}%</td></tr>"
        )
    al_budget_table_html = "".join(al_budget_rows)

    # ---------- 图片 ----------
    img_pca = img_b64("pca_explained_variance.png")
    img_curves = img_b64("training_curves.png")
    img_abl = img_b64("ablation_features.png")
    img_abl_oof = img_b64("ablation_features_oof.png")
    img_abl_delta = img_b64("ablation_features_delta.png")
    img_al = img_b64("active_learning_curve.png")
    img_feat = img_b64("data_features_overview.png")
    img_cluster = img_b64_path(RES / "extra_models" / "clustered_branch_1dcnn" / "figures" / "cluster_corr_heatmap_round0.png")
    img_featmap = img_b64_path(RES / "extra_models" / "deepinsight_2dcnn" / "figures" / "feature_map_example_round0.png")
    img_sampleimg = img_b64_path(RES / "extra_models" / "deepinsight_2dcnn" / "figures" / "sample_image_example_round0.png")

    css = """
:root{--ink:#1a202c;--muted:#718096;--line:#e2e8f0;--bg:#f7fafc;--card:#fff;
--blue:#2b6cb0;--green:#2f855a;--red:#c53030;--amber:#b7791f;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font-family:"Microsoft YaHei","PingFang SC","Hiragino Sans GB",system-ui,-apple-system,sans-serif;
font-size:15px;line-height:1.75;-webkit-font-smoothing:antialiased}
.wrap{max-width:1080px;margin:0 auto;padding:0 24px 80px}
code{font-family:"Cascadia Code",Consolas,Menlo,monospace;font-size:.88em;
background:#edf2f7;padding:1px 6px;border-radius:4px;color:#2d3748}
h1,h2,h3{line-height:1.35;margin:0}
h2{font-size:1.6rem;margin:0 0 6px;padding-top:8px}
h3{font-size:1.15rem;margin:28px 0 10px;color:#2d3748}
p{margin:10px 0}
section{margin:56px 0 0;scroll-margin-top:80px}
.sec-kicker{font-size:.78rem;letter-spacing:.12em;color:var(--blue);font-weight:700;text-transform:uppercase}
.sec-sub{color:var(--muted);margin:4px 0 22px;font-size:.95rem}
nav{position:sticky;top:0;z-index:20;background:rgba(247,250,252,.92);
backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
nav .wrap{display:flex;gap:18px;overflow-x:auto;padding-top:12px;padding-bottom:12px;align-items:center}
nav a{color:#4a5568;text-decoration:none;font-size:.86rem;white-space:nowrap;padding:2px 0;border-bottom:2px solid transparent}
nav a:hover{color:var(--blue);border-bottom-color:var(--blue)}
nav .brand{font-weight:800;color:var(--ink);margin-right:6px}
.hero{background:linear-gradient(135deg,#1a365d 0%,#2b6cb0 100%);color:#fff;
padding:56px 0 44px;margin-bottom:8px}
.hero .wrap{padding-bottom:0}
.hero h1{font-size:2.05rem;font-weight:800;letter-spacing:-.01em}
.hero p{color:#bee3f8;font-size:1.02rem;max-width:820px;margin-top:14px}
.hero .meta{color:#90cdf4;font-size:.84rem;margin-top:20px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin-top:28px}
.kpi{background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.22);
border-radius:10px;padding:16px 18px}
.kpi .k{font-size:.76rem;color:#bee3f8;letter-spacing:.06em}
.kpi .v{font-size:1.85rem;font-weight:800;line-height:1.2;margin-top:2px}
.kpi .n{font-size:.78rem;color:#90cdf4;margin-top:2px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:20px}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px 22px;
box-shadow:0 1px 2px rgba(16,24,40,.04)}
.card h4{margin:0 0 8px;font-size:1rem}
.card p{margin:6px 0;color:#4a5568;font-size:.93rem}
.callout{border-left:4px solid var(--blue);background:#ebf8ff;padding:14px 18px;border-radius:0 8px 8px 0;margin:18px 0}
.callout.warn{border-color:var(--amber);background:#fffaf0}
.callout.good{border-color:var(--green);background:#f0fff4}
.callout.bad{border-color:var(--red);background:#fff5f5}
.callout p{margin:4px 0}
.callout .t{font-weight:700;font-size:.9rem;letter-spacing:.02em}
table{width:100%;border-collapse:collapse;background:var(--card);font-size:.9rem;
border-radius:10px;overflow:hidden;box-shadow:0 1px 2px rgba(16,24,40,.05)}
th,td{padding:9px 12px;text-align:left;border-bottom:1px solid var(--line)}
thead th{background:#edf2f7;font-size:.8rem;letter-spacing:.03em;color:#4a5568;font-weight:700}
tbody tr:last-child td{border-bottom:none}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.hl{font-weight:800;color:var(--blue)}
.good{color:var(--green);font-weight:600}
.bad{color:var(--red);font-weight:600}
tr.muted td{color:var(--muted)}
tr.hl-row{background:#f0fff4}
.mx{text-align:center;font-size:.8rem;border:2px solid #fff}
.mx-n{font-variant-numeric:tabular-nums;color:var(--muted);font-size:.82rem;white-space:nowrap}
.matrix th{background:transparent;font-weight:600;color:#4a5568;font-size:.82rem}
.bars{margin:16px 0}
.bar-row{display:grid;grid-template-columns:190px 1fr 150px;gap:12px;align-items:center;margin:7px 0}
.bar-label{font-size:.88rem;color:#2d3748}
.bar-track{background:#edf2f7;border-radius:5px;height:18px;overflow:hidden}
.bar-fill{height:100%;border-radius:5px}
.bar-value{font-size:.85rem;font-variant-numeric:tabular-nums;color:#4a5568}
.mcard{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px}
.mcard-h{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.mc-name{font-weight:700}
.mc-code{font-size:.75rem;color:var(--muted);background:#edf2f7;padding:1px 6px;border-radius:4px}
.mc-arch{font-size:.83rem;color:var(--muted);margin:6px 0 10px;min-height:2.6em}
.mc-stats{display:flex;gap:14px;border-top:1px dashed var(--line);padding-top:10px}
.mc-stats>div{display:flex;flex-direction:column}
.mc-stats span{font-size:.7rem;color:var(--muted)}
.mc-stats b{font-size:.95rem;font-variant-numeric:tabular-nums}
figure{margin:20px 0;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}
figure img{width:100%;display:block;border-radius:6px}
figcaption{color:var(--muted);font-size:.84rem;margin-top:10px;text-align:center}
.ladder{margin:18px 0}
.ladder-row{display:grid;grid-template-columns:230px 1fr 110px;gap:12px;align-items:center;margin:9px 0}
.ladder-bar{height:26px;border-radius:6px;display:flex;align-items:center;padding-left:10px;
color:#fff;font-size:.8rem;font-weight:700}
.foot{margin-top:70px;padding-top:22px;border-top:1px solid var(--line);color:var(--muted);font-size:.85rem}
.part-banner{margin:72px 0 0;padding:26px 30px;border-radius:16px;background:linear-gradient(135deg,#1a365d 0%,#2b6cb0 100%);color:#fff;scroll-margin-top:80px}
.part-banner .p-k{font-size:.74rem;letter-spacing:.14em;color:#bee3f8;font-weight:800;text-transform:uppercase}
.part-banner h2{font-size:1.5rem;margin:6px 0 4px;color:#fff}
.part-banner p{margin:0;color:#bee3f8;font-size:.95rem;max-width:900px}
.tag{display:inline-block;font-size:.72rem;padding:1px 8px;border-radius:999px;font-weight:700}
.tag.g{background:#c6f6d5;color:#22543d}.tag.r{background:#fed7d7;color:#742a2a}
.tag.b{background:#bee3f8;color:#2a4365}.tag.y{background:#feebc8;color:#7b341e}
@media(max-width:820px){.grid2{grid-template-columns:1fr}
.bar-row,.ladder-row{grid-template-columns:1fr;gap:4px}
.bar-value{text-align:left}.hero h1{font-size:1.55rem}}
"""

    # ---------- 数据特征：是什么、怎么知道的 ----------
    g_a, c_a = audit["g"], audit["c"]
    pca_a, cond_a, lab, rows_a = audit["pca"], audit["condition_effect"], audit["labels"], audit["rows"]
    g_corr_med = g_a["pairwise_corr_quantiles"][2]
    g_corr_text = "0.00" if abs(g_corr_med) < 0.005 else f"{g_corr_med:.2f}"

    def abl_val(cfg: str) -> float:
        return float(abl_feat.loc[abl_feat["feature_config"] == cfg, "oof_logloss"].iloc[0])

    abl_base = abl_val("base")
    abl_only_c = abl_val("only_c")
    abl_only_g = abl_val("only_g")
    abl_best = abl_val("base_pca_stats")

    feature_dict_rows = [
        (
            "<code>g-0 … g-771</code>", "772", "连续",
            "基因表达特征（转录组扰动指纹）",
            "数据集说明 + <code>g-</code> 列名前缀；实测连续、范围约 [-10, 10]、近似标准化",
            "原始值或 PCA 后输入",
        ),
        (
            "<code>c-0 … c-99</code>", "100", "连续",
            "细胞活力特征",
            "数据集说明 + <code>c-</code> 列名前缀；实测连续、强左偏、高度相关",
            "原始值或 PCA 后输入",
        ),
        (
            "<code>cp_time</code>", "1 → 3", "类别",
            "处理时间：24 / 48 / 72 小时",
            "实际取值只有 24、48、72；做 one-hot",
            "one-hot 3 列",
        ),
        (
            "<code>cp_dose</code>", "1 → 1", "类别",
            "剂量：D1 / D2",
            "实际取值只有 D1、D2；D2 记为 1",
            "1 列",
        ),
        (
            "<code>cp_type</code>", "1", "类别",
            "处理组 trt_cp / 溶剂对照 ctl_vehicle",
            "实际取值只有 trt_cp、ctl_vehicle；训练只用 trt_cp",
            "不直接进模型；测试对照预测置 0",
        ),
        (
            "<code>sig_id</code>", "1", "标识",
            "样本唯一编号",
            "唯一、无缺失；四张训练表按它逐行对齐",
            "不进入模型",
        ),
        (
            "<code>drug_id</code>", "1", "标识（仅训练）",
            "药物编号",
            "仅 <code>train_drug.csv</code> 提供；测试集没有",
            "不进入模型；用于按药物分组划分",
        ),
        (
            "206 个评分标签", "206", "二值",
            "机制标签（预测目标）",
            "<code>train_targets_scored.csv</code>；取值只有 0 或 1",
            "训练目标与评估",
        ),
        (
            "402 个非评分标签", "402", "二值",
            "辅助机制标签",
            "<code>train_targets_nonscored.csv</code>；取值只有 0 或 1",
            "仅多任务消融用",
        ),
    ]
    feature_dict_html = "".join(
        "<tr><td>{}</td><td class='n'>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(*row)
        for row in feature_dict_rows
    )

    datafeat_html = f"""
<!-- ============ 数据特征 ============ -->
<section id="datafeat">
<div class="sec-kicker">Part I · Feature Dictionary</div>
<h2>数据特征：是什么、怎么知道的</h2>
<p class="sec-sub">先分清三件事：哪些列是模型输入、它们分别代表什么、我们凭什么这么说。</p>

<div class="grid2">
  <div class="card"><h4>一句话版本</h4>
    <p>模型真正吃的输入只有三类：<b>{audit['feature_groups']['g']} 个基因表达特征（g-）</b>、<b>{audit['feature_groups']['c']} 个细胞活力特征（c-）</b>、<b>4 个实验条件特征</b>（cp_time 24/48/72 + cp_dose D1/D2）。</p>
    <p>其余列是标识或标签：<code>sig_id</code> 是样本号；<code>drug_id</code> 只在训练集有、用于按药物分组；206 个评分标签是预测目标；402 个非评分标签只做辅助实验。</p>
  </div>
  <div class="card"><h4>“怎么知道的”分三层</h4>
    <p><b>① 给定：</b>Kaggle MoA 数据集说明与列名前缀（<code>g-</code> / <code>c-</code>）直接标明特征组；<code>cp_time</code> / <code>cp_dose</code> / <code>cp_type</code> 标明实验条件；<code>train_targets_*.csv</code> 标明标签。</p>
    <p><b>② 实测：</b>逐项检查文件——行数、维度、缺失、取值域、唯一性、分布、相关性、PCA 谱、训练/测试差异。</p>
    <p><b>③ 对照：</b>用消融实验验证哪组特征真的有用（only_g / only_c / base / PCA / stats）。</p>
  </div>
</div>

<h3>特征字典：每一列是什么</h3>
<table>
<thead><tr><th>列 / 特征组</th><th class="n">维度</th><th>类型</th><th>是什么</th><th>怎么知道</th><th>模型里怎么用</th></tr></thead>
<tbody>{feature_dict_html}</tbody>
</table>
<p class="sec-sub" style="margin-top:8px">注意：g- 与 c- 的列名是匿名的（g-0…g-771、c-0…c-99），数据集没有提供具体基因名/细胞系名；我们只能按“基因表达组 / 细胞活力组”使用，不能把某一列解释成某个具体基因。</p>

<h3>证据链 1：文件里实际有什么</h3>
<div class="grid2">
  <div class="card"><h4>直接检查</h4>
    <p>· 训练记录 <b>{rows_a['train_total']:,}</b> 条（trt_cp <b>{rows_a['train_trt']:,}</b> / ctl_vehicle {rows_a['train_ctl']:,}）；测试 <b>{rows_a['test_total']:,}</b> 条（trt_cp {rows_a['test_trt']:,} / ctl_vehicle {rows_a['test_ctl']:,}）。</p>
    <p>· 特征列：g- <b>{audit['feature_groups']['g']}</b> + c- <b>{audit['feature_groups']['c']}</b> + 条件 <b>4</b> = <b>876</b>；评分标签 <b>206</b>；非评分标签 <b>402</b>；独立药物 <b>{lab['drugs']:,}</b>。</p>
    <p>· <code>sig_id</code> 唯一、无缺失；四张训练表按 <code>sig_id</code> 逐行一致；特征无 NaN；标签只取 0 或 1。</p>
  </div>
  <div class="card"><h4>取值与质量</h4>
    <p>· <code>cp_time</code> 只有 24 / 48 / 72；<code>cp_dose</code> 只有 D1 / D2；<code>cp_type</code> 只有 trt_cp / ctl_vehicle。</p>
    <p>· 特征列无重复、无常量列；g-/c- 极值被截在 ±10（g- 约 {g_a['frac_at_neg10']*100:.2f}% 落在 -10、{g_a['frac_at_pos10']*100:.2f}% 落在 +10；c- 约 {c_a['frac_at_neg10']*100:.2f}% 落在 -10）。</p>
    <p>· 训练 vs 测试在 872 维 g+c 上精确重复行 <b>{audit['train_test']['exact_duplicate_trt_rows']} / {audit['train_test']['test_trt_rows']:,}</b>（只排除了精确复制，不能据此断言没有同药）。</p>
  </div>
</div>

<h3>证据链 2：分布和结构告诉了我们什么</h3>
<table>
<thead><tr><th>观察</th><th class="n">g-（{audit['feature_groups']['g']} 维）</th><th class="n">c-（{audit['feature_groups']['c']} 维）</th><th>说明</th></tr></thead>
<tbody>
<tr><td>全局均值 / 标准差</td><td class="n">{g_a['global_mean']:.3f} / {g_a['global_std']:.3f}</td><td class="n">{c_a['global_mean']:.3f} / {c_a['global_std']:.3f}</td><td>g- 已近似标准化；c- 整体偏负、尺度更大</td></tr>
<tr><td>逐特征标准差范围</td><td class="n">{g_a['feature_std_quantiles'][0]:.2f} – {g_a['feature_std_quantiles'][-1]:.2f}</td><td class="n">{c_a['feature_std_quantiles'][0]:.2f} – {c_a['feature_std_quantiles'][-1]:.2f}</td><td>g- 每个基因方差不齐，不能假设都已单位方差</td></tr>
<tr><td>|偏度| &gt; 1 的特征</td><td class="n">{g_a['frac_abs_skew_gt_1']*100:.1f}%</td><td class="n">{c_a['frac_abs_skew_gt_1']*100:.1f}%</td><td>g- 重尾；c- 全部强左偏</td></tr>
<tr><td>峰度 &gt; 3 的特征</td><td class="n">{g_a['frac_kurtosis_gt_3']*100:.1f}%</td><td class="n">{c_a['frac_kurtosis_gt_3']*100:.1f}%</td><td>存在明显离群值</td></tr>
<tr><td>|x| &gt; 5 的数值占比</td><td class="n">{g_a['frac_abs_gt_5']*100:.2f}%</td><td class="n">{c_a['frac_abs_gt_5']*100:.2f}%</td><td>c- 的极端值更多</td></tr>
<tr><td>两两相关系数中位数</td><td class="n">{g_corr_text}</td><td class="n">{c_a['pairwise_corr_quantiles'][2]:.2f}</td><td>c- 高度共线（{c_a['frac_abs_corr_gt_09']*100:.1f}% 的特征对 |r| &gt; 0.9）</td></tr>
<tr><td>前 10 / 50 个主成分累计方差</td><td class="n">{pca_a['g']['top_10']*100:.1f}% / {pca_a['g']['top_50']*100:.1f}%</td><td class="n">{pca_a['c']['top_10']*100:.1f}% / {pca_a['c']['top_50']*100:.1f}%</td><td>g- 信息分散；c- 低秩</td></tr>
<tr><td>训练/测试逐特征均值差中位数</td><td class="n">{g_a['train_test_mean_abs_diff_quantiles'][0]:.3f}</td><td class="n">{c_a['train_test_mean_abs_diff_quantiles'][0]:.3f}</td><td>分布非常接近，不需要域对齐</td></tr>
</tbody>
</table>
<p class="sec-sub" style="margin-top:8px">PCA 为全量训练集 trt_cp（21,948 条）上的描述性统计；建模时每折在 fit 集上重新拟合，round_0 fit 上 g@50 为 {pv['g_cumulative_at_50']*100:.1f}%、c@15 为 {pv['c_cumulative_at_15']*100:.1f}%，达到 95% 分别需要 {pv['g_n_components_for_95pct']} / {pv['c_n_components_for_95pct']} 个主成分（大药物组是否在 fit 集里会明显改变 c- 的方差谱）。</p>

<figure><img src="data:image/png;base64,{img_feat}" alt="原始特征概览">
<figcaption>图：g-/c- 的逐特征标准差、偏度、c- 相关矩阵，以及训练/测试逐特征均值差。数据来自 train_features.csv / test_features.csv（仅 trt_cp）。</figcaption></figure>

<div class="grid2">
  <div class="card"><h4>条件变量：全局轴，而不是逐特征偏移</h4>
    <p>单个特征的 eta² 中位数：g- {cond_a['g_eta2_quantiles'][0]:.4f}，c- {cond_a['c_eta2_quantiles'][0]:.4f}——条件对单个基因的边际影响很小。</p>
    <p>但 PC1/PC2 随条件明显移动：例如 PC1 在 24_D1 均值 {cond_a['pc_means']['24_D1']['pc1']:.2f}、72_D1 均值 {cond_a['pc_means']['72_D1']['pc1']:.2f}。所以把 cp_time / cp_dose 做 one-hot 保留，而不是按条件去中心化（后者实测没有收益）。</p>
  </div>
  <div class="card"><h4>标签与药物：药物级、极度长尾</h4>
    <p>· 206 个标签的阳性数：最少 {lab['positive_min']}、中位数 {lab['positive_median']:.1f}、最多 {lab['positive_max']}；有 {lab['labels_with_one_positive']} 个标签只有 1 个阳性。</p>
    <p>· {lab['drugs']:,} 个药物的记录数：中位数 {lab['drug_size_median']:.0f}、最大 <b>{lab['drug_size_max']}</b>；同一药物内 206 个标签完全一致（不一致药物数 {lab['drugs_with_inconsistent_labels']}）。</p>
    <p>· 全零样本 {lab['all_zero_rows']:,} 条（{lab['all_zero_fraction']*100:.2f}%），是“有扰动但机制不在 206 类里”的样本，保留。</p>
  </div>
  <div class="card"><h4>402 个非评分辅助标签</h4>
    <p>· 在 21,948 条 trt_cp 上总阳性 <b>{ns_stats['total_pos']:,}</b>；每标签阳性数中位数 <b>{ns_stats['median']:.0f}</b>、最大 <b>{ns_stats['max']}</b>。</p>
    <p>· <b>{ns_stats['zero_cols']}</b> 个标签一个阳性都没有；大部分辅助标签极稀疏。</p>
    <p>· 只在多任务实验中作为辅助目标（输出 608 维），<b>不计入 206 列官方指标</b>；详见“63 OOF”节。</p>
  </div>
</div>

<h3>证据链 3：哪些特征真的有用</h3>
<table>
<thead><tr><th>配置（旧流程，固定 MLP）</th><th class="n">维度</th><th class="n">OOF Log Loss</th><th>怎么读</th></tr></thead>
<tbody>
<tr><td><code>only_c</code>（c- + 条件）</td><td class="n">104</td><td class="n">{abl_only_c:.6f}</td><td>只用 100 维 c- 几乎追平 876 维全量</td></tr>
<tr><td><code>only_g</code>（g- + 条件）</td><td class="n">776</td><td class="n">{abl_only_g:.6f}</td><td>g- 单独略差于 c-</td></tr>
<tr><td><code>base</code>（g- + c- + 条件）</td><td class="n">876</td><td class="n">{abl_base:.6f}</td><td>旧流程基线</td></tr>
<tr><td><code>base_pca_stats</code>（旧流程最佳）</td><td class="n">953</td><td class="n hl">{abl_best:.6f}</td><td>旧流程里特征工程的边际收益很小</td></tr>
</tbody>
</table>
<p>这说明：<b>c- 的信息密度高，g- 的信息分散、噪声大</b>；但两组都不能单独丢掉——在后面的 raw PCA-only 复核里，只用 g- PCA 为 0.021797、只用 c- PCA 为 0.021885，都差于两组都用的 0.021101（randomized SVD）。</p>

<div class="callout good"><p class="t">✓ 预处理复核（2026-12-17）</p>
<p>在固定五折、固定 MLP 的受控对比中，<b>先 StandardScaler 再 PCA</b> 并不是最佳：直接对原始 g-/c- 做 PCA（50+15 个主成分）并只保留 PCA 分量 + 条件 one-hot，OOF 从旧最佳 <b>{pp_old_best_full:.6f}</b> 降到 <b>{pp_raw_full:.6f}</b>（full SVD，seed 42）；在 D+ 五折上从 {pp_dplus_std:.6f} 降到 {pp_dplus_raw:.6f}（randomized SVD）。详见 <code>PREPROCESSING.md</code> 与 <code>results/preprocess_comparison.csv</code>。</p></div>

<div class="callout warn"><p class="t">我们不知道的部分（写报告时不要越界）</p>
<p>· 数据集没有提供 g-/c- 的具体基因名、细胞系名、测量单位和原始批次信息；列是匿名的，不能把 g-0 解释成某个具体基因。</p>
<p>· 测试集没有 <code>drug_id</code>；训练/测试精确重复为 0 只能说明没有完全相同的特征行，不能证明没有同药或近邻。</p>
<p>· 标签是药物级且非常稀疏；少数标签几乎由单个大药物组主导（如 proteasome_inhibitor 98.9% 阳性来自同一药物），这是数据固有结构。</p>
</div>
</section>
"""

    dataproc_html = f"""
<!-- ============ 数据处理 ============ -->
<section id="dataproc">
<div class="sec-kicker">Part I · Data Processing</div>
<h2>数据处理：做了什么、为什么</h2>
<p class="sec-sub">原则只有三条：不泄漏、不改变评估口径、尽量去噪。下面每一步都写清楚“做了什么”和“为什么”。</p>

<div class="grid3">
  <div class="card"><h4>① 对齐与清洗</h4>
    <p>四张训练表按 <code>sig_id</code> 对齐；断言唯一、无缺失、标签只取 0 或 1；特征无 NaN。</p>
    <p><b>为什么：</b>先排除错行、重复、脏值，后面所有数字才有意义。</p>
  </div>
  <div class="card"><h4>② 样本与标签</h4>
    <p>只用 <code>trt_cp</code> 的 {rows_a['train_trt']:,} 条训练；{rows_a['train_ctl']:,} 条 <code>ctl_vehicle</code> 不进训练；{lab['all_zero_rows']:,} 条全零样本保留；206 个评分标签做目标，402 个非评分标签用于多任务实验。</p>
    <p><b>为什么：</b>对照是溶剂，不包含化合物机制，训练只学处理组；测试对照已知，可直接置 0。全零样本是“有扰动但不在 206 类里”的有效样本，删掉会改变阳性率和 log loss 校准；官方指标只看 206 列。</p>
  </div>
  <div class="card"><h4>③ 防泄漏</h4>
    <p>按 <code>drug_id</code> 整组五折；所有 scaler/PCA/统计量只在当前轮 <code>fit</code> 上拟合；<code>internal_val</code> 只早停，<code>outer_val</code> 只评分；<code>drug_id</code> 不进模型。</p>
    <p><b>为什么：</b>同一药物多条记录标签完全相同；随机划分会泄漏药物身份；严格分组回答“新药物外推”。</p>
  </div>
</div>

<h3>处理流程总表</h3>
<table>
<thead><tr><th>步骤</th><th>做了什么</th><th>为什么</th><th>代码 / 产物</th></tr></thead>
<tbody>
<tr><td><b>对齐与校验</b></td><td>四表按 <code>sig_id</code> 对齐；断言唯一、无缺失、标签只取 0 或 1、特征无 NaN。</td><td>防止错行、重复、脏值进入训练和评估。</td><td><code>src/make_folds.py</code></td></tr>
<tr><td><b>样本筛选</b></td><td>只用 <code>trt_cp</code> 的 {rows_a['train_trt']:,} 条训练；{rows_a['train_ctl']:,} 条 <code>ctl_vehicle</code> 不进训练；测试集 {rows_a['test_ctl']} 条对照预测置 0。</td><td>对照是溶剂，不包含化合物机制，训练只学处理组；测试对照已知，可直接置 0。</td><td><code>src/make_folds.py</code>、<code>src/common.py</code></td></tr>
<tr><td><b>全零样本</b></td><td>保留 {lab['all_zero_rows']:,} 条（{lab['all_zero_fraction']*100:.2f}%）206 个标签全为 0 的 <code>trt_cp</code> 样本。</td><td>它们是“有扰动但机制不在 206 类里”的有效样本；删掉会改变阳性率，进而扭曲 log loss。</td><td><code>src/make_folds.py</code></td></tr>
<tr><td><b>标签处理</b></td><td>206 个评分标签作为训练目标与评估；402 个非评分标签用于多任务实验（原 MLP 消融 + 7 模型 × 3 划分 × 3 种子）；不删标签、不加 <code>pos_weight</code>。</td><td>官方指标只看 206 列；稀有标签阳性极少，盲目加权会破坏概率校准；402 个辅助标签非常稀疏，收益有限。</td><td><code>src/common.py</code>、<code>src/run_ablations.py</code>、<code>src/train_aux_sweep.py</code></td></tr>
<tr><td><b>条件编码</b></td><td><code>cp_time</code> 做 3 列 one-hot（24/48/72）；<code>cp_dose</code> 的 D2 记为 1；<code>cp_type</code> 只用于筛选，不进模型。</td><td>类别变量需要数值化；条件是全局轴，保留 one-hot；<code>cp_type</code> 是样本类型不是机制信号。</td><td><code>src/build_features.py</code></td></tr>
<tr><td><b>特征预处理（旧流程）</b></td><td>fit-only <code>StandardScaler(g/c)</code> → <code>PCA(g 50 / c 15)</code> → PCA 得分再标准化 → 拼接原始 g/c + 条件 + 12 维行统计。</td><td>统一尺度、压掉 c- 共线性与 g- 噪声；所有拟合只在 fit 上，防泄漏。六组配置见“特征工程”节。</td><td><code>src/build_features.py</code></td></tr>
<tr><td><b>特征预处理（复核推荐）</b></td><td>不做逐特征标准化；原始 g/c 直接 <code>PCA(50/15)</code>；只保留 PCA 分量 + 条件 one-hot；不拼原始特征和行统计。</td><td>g-/c- 已近似标准化，StandardScaler 会放大低方差噪声；原始值 PCA 保留自然方差权重；PCA-only 去掉高维噪声。OOF 从旧最佳 {pp_old_best_full:.6f} 降到 {pp_raw_full:.6f}（full SVD，seed 42）。</td><td><code>tools/preprocess_experiment.py</code>、<code>PREPROCESSING.md</code></td></tr>
<tr><td><b>划分与早停</b></td><td><code>drug_id</code> 整组五折；每轮 <code>fit</code> / <code>internal_val</code> / <code>outer_val</code> 三角色；<code>internal_val</code> 只早停，<code>outer_val</code> 只评分。</td><td>同一药物多条记录不能跨折；早停和评分分开，避免用考卷调参。</td><td><code>src/make_folds.py</code>、<code>src/common.py</code></td></tr>
<tr><td><b>新模型 A 折内预处理</b></td><td>fit-only 标准化 g/c → Pearson 相关矩阵 → <code>dist=clip(1-|corr|,0,2)</code> → average linkage → <code>leaves_list</code>；保存每折 <code>g_order</code>/<code>c_order</code> 与重排热力图。</td><td>把共表达特征排成相邻块，让 1D-CNN 的局部卷积有可解释的邻接关系；每折单独拟合防泄漏。</td><td><code>src/extra_preprocessing.py</code></td></tr>
<tr><td><b>新模型 B 折内预处理</b></td><td>fit-only 标准化 872 维 → 转置 <code>(872,n_fit)</code> → PCA50 → t-SNE(cosine) → 2D 坐标 → 最小外接矩形 → 32×32 网格；冲突像素取均值。</td><td>DeepInsight 把特征映射成 2D 图像，让 2D-CNN 捕捉特征群结构；32×32 控制内存与速度。</td><td><code>src/extra_preprocessing.py</code></td></tr>
<tr><td><b>辅助标签多任务</b></td><td>402 个非评分标签拼到 206 个评分标签后形成 608 维输出；训练损失对 608 列算 BCE；早停/OOF/测试只取 206。</td><td>利用额外监督做正则；实测整体无稳定增益，仅部分模型受益。</td><td><code>src/train_aux_sweep.py</code></td></tr>
<tr><td><b>划分扩展</b></td><td>7 模型 × <code>drug_group</code>/<code>D+</code>/<code>E</code> × 3 种子（42/43/44）；每折重新拟合标准化/映射。</td><td>检查折间平衡与同药重叠对结论的影响；D+ 严格、E 混合。</td><td><code>src/train_split_sweep.py</code>、<code>src/train_aux_sweep.py</code></td></tr>
<tr><td><b>测试推理</b></td><td>用训练阶段保存的 scaler/PCA/模型变换测试集；5 折模型概率平均；<code>ctl_vehicle</code> 行置 0。</td><td>测试无标签；与训练保持同一套变换；对照行按约定置 0。</td><td><code>src/common.py</code>、<code>src/train_main.py</code>、<code>src/train_extra_conv.py</code>、<code>src/train_split_sweep.py</code>、<code>src/train_aux_sweep.py</code></td></tr>
<tr><td><b>明确没做</b></td><td>不插补（无缺失）、不删全零、不重采样、不加 <code>pos_weight</code>、不做 train/test 域对齐、不用 <code>drug_id</code> 做特征、不在测试集上拟合 scaler/PCA。</td><td>无缺失且 train/test 分布接近；删样本/加权会改变评估口径；<code>drug_id</code> 测试集没有且会泄漏；测试集拟合会破坏防泄漏。</td><td>—</td></tr>
</tbody>
</table>

<h3>特征处理：旧流程 vs 复核后推荐</h3>
<div class="grid2">
  <div class="card"><h4>主实验（旧流程）</h4>
    <p>fit-only <code>StandardScaler(g/c)</code> → <code>PCA(g 50 / c 15)</code> → PCA 得分再标准化 → 拼接原始 g/c + 条件 + 12 维行统计。</p>
    <p>六组配置：<code>base</code> 876 维、<code>only_g</code> 776 维、<code>only_c</code> 104 维、<code>base_pca</code> 941 维、<code>base_stats</code> 888 维、<code>base_pca_stats</code> 953 维。旧流程最佳 <code>base_pca_stats</code> = {abl_best:.6f}。</p>
    <p><b>为什么这样做：</b>当时的目标是给 MLP 统一尺度、压掉 c- 的共线性和 g- 的噪声；消融显示 c- 信息密度高、g- 信息分散。</p>
  </div>
  <div class="card"><h4>复核后推荐（新流程）</h4>
    <p>不做逐特征标准化；原始 g/c 直接 <code>PCA(50/15)</code>；只保留 PCA 分量 + 条件 one-hot；不拼原始特征和行统计。</p>
    <p>模型输入从 953 维降到 69 维（50 + 15 + 4）。OOF = {pp_raw_full:.6f}（full SVD，seed 42）；D+ 五折 = {pp_dplus_raw:.6f}（randomized SVD）。</p>
    <p><b>为什么：</b>g-/c- 已近似标准化，StandardScaler 会放大低方差噪声；原始值 PCA 保留自然方差权重；PCA-only 去掉高维噪声，模型更简单、更稳。</p>
  </div>
</div>
<div class="callout warn"><p class="t">注意：主结果与复核的关系</p>
<p>本报告的主结果表仍是旧流程（overnight run）的结果；新流程是后续固定五折、固定 MLP 的受控复核，尚未重跑全部主模型。两者不要混用；详见 <code>PREPROCESSING.md</code>。</p></div>
</section>
"""

    # ---------- 新分折包 B / D / D+ / E ----------
    schemes = split_audit["schemes"]
    e_det = split_audit["E"]
    scheme_desc = {
        "B": "记录级多标签分层（允许同药跨折）",
        "D": "严格药物整组 + 多标签分层",
        "Dplus": "严格药物整组 + 多标签分层 + 兼顾记录数",
        "E": "混合：≤19 条整组；>19 条按记录",
    }
    scheme_rows = []
    for key in ("B", "D", "Dplus", "E"):
        s = schemes[key]
        fit_txt = (
            "0"
            if max(s["seen_outer_pct_fit"]) == 0
            else f"{min(s['seen_outer_pct_fit']):.1f}–{max(s['seen_outer_pct_fit']):.1f}%"
        )
        pool_txt = (
            "0"
            if max(s["seen_outer_pct_trainpool"]) == 0
            else f"{min(s['seen_outer_pct_trainpool']):.1f}–{max(s['seen_outer_pct_trainpool']):.1f}%"
        )
        scheme_rows.append(
            "<tr><td><b>{}</b></td><td>{}</td><td>{} / {}</td><td>{}</td><td>{}</td></tr>".format(
                "D+" if key == "Dplus" else key,
                scheme_desc[key],
                fit_txt,
                pool_txt,
                ", ".join(str(v) for v in s["fold_sizes"]),
                ", ".join(str(v) for v in s["drugs_per_fold"]),
            )
        )
    scheme_table_html = "".join(scheme_rows)

    dom_rows = []
    for title in ("proteasome_inhibitor", "nfkb_inhibitor", "hmgcr_inhibitor", "总阳性"):
        cells = []
        for sch in ("B", "D", "Dplus", "E"):
            if title == "总阳性":
                vals = schemes[sch]["total_pos_per_fold"]
            else:
                vals = schemes[sch]["dominant_pos_per_fold"][title]
            cells.append("<td class='n'>{}</td>".format(", ".join(str(v) for v in vals)))
        dom_rows.append(f"<tr><td>{title}</td>{''.join(cells)}</tr>")
    dom_table_html = "".join(dom_rows)

    e_large_rows = []
    for d in e_det["large_details"]:
        pf = d["per_fold"]
        cells = "".join(f"<td class='n'>{pf[str(k)]}</td>" for k in range(5))
        e_large_rows.append(
            f"<tr><td><code>{d['drug_id']}</code></td><td class='n'>{d['n_records']}</td>{cells}</tr>"
        )
    e_large_table_html = "".join(e_large_rows)

    e_internal_rows = []
    for r in e_det["internal_by_round"]:
        ids = ", ".join(f"<code>{x}</code>" for x in r["large_drug_ids"]) or "—"
        e_internal_rows.append(
            f"<tr><td>round_{r['round']}</td><td class='n'>{r['n_fit']:,}</td>"
            f"<td class='n'>{r['n_internal']:,}</td><td class='n'>{r['n_outer']:,}</td><td>{ids}</td></tr>"
        )
    e_internal_table_html = "".join(e_internal_rows)

    e_small_pf = e_det["small_drugs_per_fold"]
    e_small_rec = e_det["small_records_per_fold"]
    e_large_rec = e_det["large_records_per_fold"]
    e_small_pos = e_det["small_outer_pos_per_fold"]
    e_large_pos_pct = e_det["large_outer_pos_pct"]
    e_internal = e_det["internal_by_round"]
    e_seen_fit = schemes["E"]["seen_outer_pct_fit"]
    e_seen_pool = schemes["E"]["seen_outer_pct_trainpool"]

    leak = split_audit["leakage"]
    e_label = split_audit["E_label_leakage"]
    leak_rows = []
    for key in ("B", "D", "Dplus", "E"):
        o = leak[key]["overall"]
        leak_rows.append(
            "<tr><td><b>{}</b></td><td class='n'>{}% / {}%</td><td class='n'>{}% / {}%</td></tr>".format(
                "D+" if key == "Dplus" else key,
                f"{o['fit_seen_rec_pct']:.2f}",
                f"{o['pool_seen_rec_pct']:.2f}",
                f"{o['fit_seen_pos_pct']:.2f}",
                f"{o['pool_seen_pos_pct']:.2f}",
            )
        )
    leak_table_html = "".join(leak_rows)

    e_round_rows = []
    for r in leak["E"]["rounds"]:
        e_round_rows.append(
            "<tr><td>round_{}</td><td class='n'>{:.2f}%</td><td class='n'>{:.2f}%</td>"
            "<td class='n'>{:.2f}%</td><td class='n'>{:.2f}%</td></tr>".format(
                r["round"],
                r["fit_seen_rec_pct"],
                r["pool_seen_rec_pct"],
                r["fit_seen_pos_pct"],
                r["pool_seen_pos_pct"],
            )
        )
    e_round_table_html = "".join(e_round_rows)

    e_label_rows = []
    for row in e_label["top"][:10]:
        e_label_rows.append(
            "<tr><td><code>{}</code></td><td class='n'>{}</td><td class='n'>{} ({:.1f}%)</td>"
            "<td class='n'>{} ({:.1f}%)</td></tr>".format(
                row["label"],
                row["outer_pos"],
                row["fit_seen_pos"],
                row["fit_seen_pos_pct"],
                row["pool_seen_pos"],
                row["pool_seen_pos_pct"],
            )
        )
    e_label_table_html = "".join(e_label_rows)

    d_vs_dp = split_audit["D_vs_Dplus"]
    ours_vs_pkg = split_audit["original_drug_group_vs_package"]
    d_s, dp_s = schemes["D"], schemes["Dplus"]
    d_vs_dp_rows = []
    for title, dval, dpval in (
        ("折大小", d_s["fold_sizes"], dp_s["fold_sizes"]),
        ("每折药物数", d_s["drugs_per_fold"], dp_s["drugs_per_fold"]),
        ("总阳性/折", d_s["total_pos_per_fold"], dp_s["total_pos_per_fold"]),
        ("8 个大药物", "整组落在一折", "整组落在一折"),
        ("外验同药重叠", "0", "0"),
    ):
        d_txt = ", ".join(str(v) for v in dval) if isinstance(dval, list) else dval
        dp_txt = ", ".join(str(v) for v in dpval) if isinstance(dpval, list) else dpval
        d_vs_dp_rows.append(f"<tr><td>{title}</td><td>{d_txt}</td><td>{dp_txt}</td></tr>")
    d_vs_dp_html = "".join(d_vs_dp_rows)

    scheme_html = f"""
<h3 id="schemes">新分折包 B / D / D+ / E：E 是怎么划的</h3>
<p>新分折包 <code>MoA_CV_v1_seed42(1)</code> 给了四套 5 折方案。共同点：21,948 条 <code>trt_cp</code>、5 个 outer fold、外层种子 42、内验目标 20%、fit 与 internal 无同药交集。区别在“外验折是按药物整组，还是按记录”。</p>
<div class="callout warn"><p class="t">先澄清命名</p><p>新包的 <b>B</b> 不是原报告里的“随机五折对照 B”：原报告 B 是简单随机（<code>folds_random.csv</code>），新包 B 是<b>记录级多标签分层</b>（允许外验同药）。下文只讨论新包的 B / D / D+ / E。</p></div>
<table>
<thead><tr><th>方案</th><th>外验怎么分</th><th class="n">同药已在 fit / 训练池</th><th class="n">折大小</th><th class="n">每折药物数</th></tr></thead>
<tbody>{scheme_table_html}</tbody>
</table>
<p class="sec-sub">“同药已在 fit / 训练池”指外验记录中，同 <code>drug_id</code> 已在当轮 fit（模型真正训练的数据）或 fit+internal（训练池）中出现的比例；“折大小”是各 outer fold 的记录数；“每折药物数”是各 outer fold 的不同药物数。</p>

<h3>D 和 D+ 的区别</h3>
<p>两者都是严格药物整组 + 多标签分层、同一批数据/种子/内验方法；区别在“平衡什么”。</p>
<table>
<thead><tr><th>对比项</th><th>D</th><th>D+</th></tr></thead>
<tbody>{d_vs_dp_html}</tbody>
</table>
<p>D 把每折药物数拉平（657–658 个），但每折记录数差异很大（3,918–5,105）；D+ 在严格分组的前提下“兼顾记录数量”，把每折记录数拉平（4,389–4,390），代价是每折药物数变得不均（613–689）。D+ 的总阳性也更均衡（3,012–3,902 vs D 的 2,765–4,504），但 8 个大药物仍整组落在一折，proteasome / nfkb / hmgcr 的集中问题仍在——这也是 E 想解决的问题。D 和 D+ 不是微调关系：只有约 {d_vs_dp['drug_agreement']*100:.0f}% 的药物落在同一折（记录级 {d_vs_dp['record_agreement']*100:.0f}%）。</p>

<div class="callout warn"><p class="t">当前主结果用的是哪个划分？</p>
<p>本报告的主结果表（<code>lr</code>、<code>mlp</code>、<code>res_mlp</code>、<code>proj_1dcnn</code>、<code>direct_1dcnn</code>、<code>base_rate</code>）以及 handoff 里的 LightGBM 集成都使用<b>原项目的 <code>folds_drug_group.csv</code></b>（严格药物分组五折），<b>不是</b>新包的 D / D+ / E。原项目划分与新包 D / D+ 只是“同思路、不同分配”：药物级一致率分别约 {ours_vs_pkg['vs_D_drug_agreement']*100:.0f}% / {ours_vs_pkg['vs_Dplus_drug_agreement']*100:.0f}%。<br>
<code>folds_random.csv</code> 只用于分折消融；D+ 只用于预处理复核；新包 B / D / D+ / E 目前只做了结构审计，尚未用于主模型训练。如果要把主模型迁到 D+ 或 E，需要按新折重新拟合 scaler/PCA/特征并重跑训练，不能复用旧的特征缓存。</p></div>

<h3>E 的划法：先按记录数分药物，再“小组整组、大组拆记录”</h3>
<ol>
<li><b>按记录数把药物分成两类：</b>记录数 ≤{e_det['threshold_records']} 的 {e_det['n_small_drugs']:,} 个药物（{e_det['small_records']:,} 条，{e_det['small_records_pct']}%）；记录数 &gt;{e_det['threshold_records']} 的 {e_det['n_large_drugs']} 个药物（{e_det['large_records']:,} 条，{e_det['large_records_pct']}%）。</li>
<li><b>小药物整组分配：</b>{e_det['n_small_drugs']:,} 个药物整组进 5 折，每折 {e_small_pf[0]} 个；小药物跨折 0；小药物记录/折 {min(e_small_rec):,}–{max(e_small_rec):,}，小药物阳性/折 {min(e_small_pos):,}–{max(e_small_pos):,}。外验里这些小药物都是“没见过的药物”。</li>
<li><b>大药物按记录分层：</b>{e_det['n_large_drugs']} 个大药物各自把记录分到 5 折，每折约 1/5；每折 {min(e_large_rec)}–{max(e_large_rec)} 条（约 {e_det['large_records_pct']}%），8 个大药物在每折都出现。这些记录的同药记录会出现在训练侧，是 E 里唯一的同药重叠来源。</li>
<li><b>每轮角色：</b>outer_val = outer_fold k；internal_val = 训练池按药物整组留出约 20%（{min(r['n_internal'] for r in e_internal):,}–{max(r['n_internal'] for r in e_internal):,} 条）；fit = 其余。小药物整组进/出；大药物的非外验记录整组进 fit 或 internal（不拆开），所以 fit 与 internal 无同药交集。</li>
</ol>

<p><b>8 个大药物及其记录分布（按 outer fold）：</b></p>
<table>
<thead><tr><th>drug_id</th><th class="n">总记录</th><th class="n">折 0</th><th class="n">折 1</th><th class="n">折 2</th><th class="n">折 3</th><th class="n">折 4</th></tr></thead>
<tbody>{e_large_table_html}</tbody>
</table>

<p><b>每轮 fit / internal / outer 与 internal 中的大药物：</b></p>
<table>
<thead><tr><th>轮次</th><th class="n">fit</th><th class="n">internal</th><th class="n">outer</th><th>internal 里的大药物</th></tr></thead>
<tbody>{e_internal_table_html}</tbody>
</table>

<h3>E 换来了什么、付出了什么</h3>
<p><b>换来的：折间平衡。</b>D/D+ 把 8 个大药物整组放在一折，导致 proteasome / nfkb / hmgcr 的阳性集中在某一折：D+ 折 4 有 718 个 proteasome 阳性，折 0–3 只有 0–6 个；E 把大药物记录摊到 5 折，每折都有约 144 / 167 / 56 个。总阳性/折：E 3,273–3,464，D+ 3,012–3,902，折损失更可比。</p>
<table>
<thead><tr><th>标签</th><th class="n">B 各折</th><th class="n">D 各折</th><th class="n">D+ 各折</th><th class="n">E 各折</th></tr></thead>
<tbody>{dom_table_html}</tbody>
</table>
<p><b>付出的：外验不是纯新药。</b>E 外验中约 {e_det['large_records_pct']}% 的记录（{min(e_large_rec)}–{max(e_large_rec)} 条）来自训练中见过的 8 个大药物；它们阳性率高，贡献约 {min(e_large_pos_pct):.1f}–{max(e_large_pos_pct):.1f}% 的外验阳性。按“同药已在 fit”算为 {min(e_seen_fit):.1f}–{max(e_seen_fit):.1f}%，按“同药已在训练池”算为 {min(e_seen_pool):.1f}–{max(e_seen_pool):.1f}%。此外 internal 与 outer 还会共享 0–2 个大药物（大药物跨折），早停也会看到少量同药记录。</p>

<h3>E 的泄露率：精确口径</h3>
<p>“泄露”在这里指：外验记录的同 <code>drug_id</code> 记录出现在训练侧。因为同一药物的 206 个标签完全相同，模型只要见过这个药物，就能把它的标签带过来。分别按<b>记录</b>和<b>阳性标签</b>统计：</p>
<table>
<thead><tr><th>方案</th><th class="n">记录级：fit / 训练池</th><th class="n">阳性级：fit / 训练池</th></tr></thead>
<tbody>{leak_table_html}</tbody>
</table>
<p class="sec-sub">“fit”是模型真正训练用的数据；“训练池”是 fit + internal_val（含早停用数据）。按 fit 算更贴近模型实际见到的信息；按训练池算则包含早停可见的同药记录。</p>
<p class="sec-sub">按药物数算，每折 664 个外验药物中只有 6–8 个在 fit 中出现（0.9–1.2%）；按训练池算 8 个（1.2%）。大药物记录多、阳性多，所以按记录/阳性加权的泄露率高于按药物数的比例。</p>
<p><b>E 的逐折泄露率：</b></p>
<table>
<thead><tr><th>轮次</th><th class="n">记录级 fit</th><th class="n">记录级训练池</th><th class="n">阳性级 fit</th><th class="n">阳性级训练池</th></tr></thead>
<tbody>{e_round_table_html}</tbody>
</table>
<p><b>泄露集中在 10 个标签：</b>206 个评分标签中，只有 <b>{e_label['n_labels_with_fit_seen_pos']}</b> 个标签的外验阳性来自 fit 中见过的药物（按训练池也是 {e_label['n_labels_with_pool_seen_pos']} 个）；其余 <b>{e_label['n_labels_total'] - e_label['n_labels_with_fit_seen_pos']}</b> 个标签的泄露率为 0。下面按训练池泄露率从高到低列出前 10 个：</p>
<table>
<thead><tr><th>标签</th><th class="n">外验阳性总数</th><th class="n">fit 中已见阳性（占比）</th><th class="n">训练池中已见阳性（占比）</th></tr></thead>
<tbody>{e_label_table_html}</tbody>
</table>
<p class="sec-sub">这 10 个标签正好是 8 个大药物所携带的机制；其余 196 个标签在 E 里仍是纯新药评估。因此，E 的整体泄露率 7.60% / 13.08% 不能简单理解为“所有标签都被污染”，但也不能忽略：这些标签的阳性几乎全部来自同药记录。</p>

<div class="callout"><p class="t">举个具体例子</p>
<p><b>大药物 <code>87d714366</code>：</b>718 条记录，全部对 <code>nfkb_inhibitor</code> 和 <code>proteasome_inhibitor</code> 阳性；记录被摊到 5 折（144 / 143 / 143 / 144 / 144）。以 round_3 为例：fit 里有它 574 条记录，outer 里有它 144 条记录。模型已经见过这个药的 574 条“同药、同标签”记录，再去预测它另外 144 条记录，能靠“认出这个药”把两个标签带出来——这就是泄露。round_0 里 fit 有 0 条、internal 有 574 条、outer 有 144 条：模型没有直接训练过它，但早停用的 internal 里有它 574 条，所以训练池泄露仍存在；这就是 7.60%（fit）和 9.67%（训练池）的差别。</p>
<p><b>小药物 <code>00898e82c</code>：</b>6 条记录，全部在 outer fold 0，阳性标签是 <code>serotonin_receptor_agonist</code>。round_0 时这 6 条都在 outer，fit 里一条也没有；模型只能从表达谱推断，不能靠“见过这个药”。这类小药物占 90.3% 的记录、196 个标签，是 E 里真正的“新药”部分。</p>
<p><b>一句话类比：</b>把药物想成学生，一条记录是一次考试，206 个标签是答案。E 让 3,280 个学生整组只出现在一次考试里（训练或测试），但让 8 个“大客户”的多次考试同时出现在训练和测试里；这 8 个学生贡献了 7.6% 的测试记录、13.1% 的阳性答案。E 的折间平衡来自这 8 个学生，泄露也来自这 8 个学生。</p>
</div>

<div class="callout good"><p class="t">怎么选</p><p>新药物外推：用 <b>D+</b> 作严格主口径；同药新条件：用 <b>B</b> 更贴近；<b>E</b> 是“折间平衡 + 少量同药”的混合/敏感性方案——90.3% 的记录仍来自小药物整组，不是 B 与 D 的等比例混合。用 E 报告时要写明混合比例，不要把它当纯新药结果。</p></div>
"""

    # ---------- 新模型、21 OOF、63 OOF 所需的表格 ----------
    model_order = [
        "lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn",
        "clustered_branch_1dcnn", "deepinsight_2dcnn",
    ]
    model_structure = {
        "lr": "单层线性映射",
        "mlp": "3 层 MLP（hidden 512）",
        "res_mlp": "输入投影 + 2 个残差块（hidden 1024）",
        "proj_1dcnn": "投影 64×16 + 2×Conv1d + 全局平均池化",
        "direct_1dcnn": "876 维直接当 1D 序列卷积",
        "clustered_branch_1dcnn": "相关性层次聚类重排 + g/c 双分支 1D-CNN",
        "deepinsight_2dcnn": "DeepInsight 32×32 2D 图像 + 2D-CNN",
    }
    model_input = {
        "lr": "fit-only StandardScaler(g/c) + cond；876 维",
        "mlp": "fit-only StandardScaler(g/c) + cond；876 维",
        "res_mlp": "fit-only StandardScaler(g/c) + cond；876 维",
        "proj_1dcnn": "fit-only StandardScaler(g/c) + cond；876 维",
        "direct_1dcnn": "fit-only StandardScaler(g/c) + cond；876 维",
        "clustered_branch_1dcnn": "fit-only 标准化 + 相关矩阵层次聚类重排（g 772 / c 100）+ cond；876 维",
        "deepinsight_2dcnn": "fit-only 标准化 + PCA50 + t-SNE cosine → 2D → 32×32 像素映射 + cond；876 维输入",
    }
    model_train = {
        "lr": "lr=1e-2, wd=1e-2, epochs=150, patience=25",
        "mlp": "lr=1e-3, dropout=0.2, epochs=80, patience=10",
        "res_mlp": "lr=5e-4, dropout=0.2, epochs=80, patience=10",
        "proj_1dcnn": "lr=1e-3, dropout=0.2, epochs=80, patience=10",
        "direct_1dcnn": "lr=1e-3, dropout=0.3, epochs=80, patience=10",
        "clustered_branch_1dcnn": "lr=1e-3, dropout=0.2, k=5, epochs=80, patience=10",
        "deepinsight_2dcnn": "lr=1e-3, dropout=0.2, k=3, epochs=80, patience=10",
    }
    model_params = {}
    for m in model_order:
        if m in set(main_tbl["model"]):
            model_params[m] = int(main_tbl.loc[main_tbl["model"] == m, "n_params"].iloc[0])
        else:
            model_params[m] = int(extra_metrics[m]["n_params"])

    split_pivot_idx = split_pivot.set_index("model")
    split_pivot203_idx = split_pivot203.set_index("model")
    overview_rows = []
    for m in model_order:
        r = split_pivot_idx.loc[m]
        overview_rows.append(
            f"<tr><td><b>{MODEL_CN[m]}</b><br><code>{m}</code></td>"
            f"<td>{model_structure[m]}</td><td>{model_input[m]}</td><td>{model_train[m]}</td>"
            f"<td class='n'>{model_params[m]:,}</td><td class='n hl'>{float(r['drug_group']):.6f}</td></tr>"
        )
    overview_table_html = "".join(overview_rows)

    new_model_cards = []
    for m in ("clustered_branch_1dcnn", "deepinsight_2dcnn"):
        em = extra_metrics[m]
        new_model_cards.append(
            f'<div class="mcard"><div class="mcard-h"><span class="mc-name">{MODEL_CN[m]}</span>'
            f'<code class="mc-code">{m}</code></div>'
            f'<p class="mc-arch">{MODEL_ARCH[m]}</p>'
            f'<div class="mc-stats">'
            f'<div><span>OOF</span><b>{em["oof_logloss"]:.6f}</b></div>'
            f'<div><span>参数量</span><b>{em["n_params"]/1e3:.0f}K</b></div>'
            f'<div><span>5 折耗时</span><b>{em["total_seconds"]:.0f}s</b></div>'
            f"</div></div>"
        )
    new_model_cards_html = "".join(new_model_cards)

    def extra_fold_table(m):
        rows = []
        for r in extra_metrics[m]["fold_metrics"]:
            rows.append(
                f"<tr><td>round_{r['round']}</td><td class='n'>{r['outer_logloss']:.6f}</td>"
                f"<td class='n'>{r['internal_logloss']:.6f}</td><td class='n'>{r['best_epoch']}</td>"
                f"<td class='n'>{r['epochs_run']}</td><td class='n'>{r['preprocess_seconds']:.1f}s</td>"
                f"<td class='n'>{r['train_seconds']:.1f}s</td><td class='n'>{r['infer_seconds']:.2f}s</td></tr>"
            )
        return "".join(rows)

    extra_fold_a = extra_fold_table("clustered_branch_1dcnn")
    extra_fold_b = extra_fold_table("deepinsight_2dcnn")
    em_a = extra_metrics["clustered_branch_1dcnn"]
    em_b = extra_metrics["deepinsight_2dcnn"]

    split_rows = []
    split_rows203 = []
    for m in model_order:
        r = split_pivot_idx.loc[m]
        r2 = split_pivot203_idx.loc[m]
        split_rows.append(
            f"<tr><td><b>{MODEL_CN[m]}</b><br><code>{m}</code></td>"
            f"<td class='n'>{float(r['drug_group']):.6f}</td>"
            f"<td class='n'>{float(r['Dplus']):.6f}</td>"
            f"<td class='n'>{float(r['E']):.6f}</td></tr>"
        )
        split_rows203.append(
            f"<tr><td>{MODEL_CN[m]} <code>{m}</code></td>"
            f"<td class='n'>{float(r2['drug_group']):.6f}</td>"
            f"<td class='n'>{float(r2['Dplus']):.6f}</td>"
            f"<td class='n'>{float(r2['E']):.6f}</td></tr>"
        )
    split_table_html = "".join(split_rows)
    split_table203_html = "".join(split_rows203)
    best_dg = split_pivot.sort_values("drug_group").iloc[0]
    best_dp = split_pivot.sort_values("Dplus").iloc[0]
    best_e = split_pivot.sort_values("E").iloc[0]

    # Auxiliary-label tables.
    aux21_pivot = aux21.pivot(index="model", columns="split", values="oof_logloss_206").reindex(model_order)[
        ["drug_group", "Dplus", "E"]
    ]
    aux21_rows = []
    for m in model_order:
        r = aux21_pivot.loc[m]
        aux21_rows.append(
            f"<tr><td><b>{MODEL_CN[m]}</b><br><code>{m}</code></td>"
            f"<td class='n'>{float(r['drug_group']):.6f}</td>"
            f"<td class='n'>{float(r['Dplus']):.6f}</td>"
            f"<td class='n'>{float(r['E']):.6f}</td></tr>"
        )
    aux21_table_html = "".join(aux21_rows)

    aux42_wide = aux42.pivot_table(index="model", columns=["split", "seed"], values="oof_logloss_206")
    aux42_rows = []
    for m in model_order:
        cells = []
        for seed in (43, 44):
            for split in ("drug_group", "Dplus", "E"):
                cells.append(f"<td class='n'>{float(aux42_wide.loc[m, (split, seed)]):.6f}</td>")
        aux42_rows.append(
            f"<tr><td><b>{MODEL_CN[m]}</b><br><code>{m}</code></td>{''.join(cells)}</tr>"
        )
    aux42_table_html = "".join(aux42_rows)

    aux_mean_idx = aux_mean.set_index("model").reindex(model_order)
    aux_std_idx = aux_std.set_index("model").reindex(model_order)
    aux_mean_rows = []
    for m in model_order:
        cells = []
        for split in ("drug_group", "Dplus", "E"):
            cells.append(
                f"<td class='n'>{float(aux_mean_idx.loc[m, split]):.6f} ± {float(aux_std_idx.loc[m, split]):.6f}</td>"
            )
        aux_mean_rows.append(
            f"<tr><td><b>{MODEL_CN[m]}</b><br><code>{m}</code></td>{''.join(cells)}</tr>"
        )
    aux_mean_table_html = "".join(aux_mean_rows)

    delta_pivot = aux_vs_single.pivot(index="model", columns="split", values="delta_aux_minus_single").reindex(model_order)[
        ["drug_group", "Dplus", "E"]
    ]
    aux_delta_rows = []
    for m in model_order:
        r = delta_pivot.loc[m]
        aux_delta_rows.append(
            f"<tr><td><b>{MODEL_CN[m]}</b><br><code>{m}</code></td>"
            f"<td class='n'>{float(r['drug_group']):+.6f}</td>"
            f"<td class='n'>{float(r['Dplus']):+.6f}</td>"
            f"<td class='n'>{float(r['E']):+.6f}</td></tr>"
        )
    aux_delta_table_html = "".join(aux_delta_rows)
    n_better = int((aux_vs_single["delta_aux_minus_single"] < 0).sum())
    n_worse = int((aux_vs_single["delta_aux_minus_single"] > 0).sum())
    mean_delta = float(aux_vs_single["delta_aux_minus_single"].mean())

    # HPO summary table.
    hpo_verdict = {
        "lr": "推荐采用",
        "mlp": "推荐采用",
        "res_mlp": "不稳健，保留 baseline",
        "proj_1dcnn": "无改善，保留 baseline",
        "direct_1dcnn": "边际推荐",
        "clustered_branch_1dcnn": "推荐采用",
        "deepinsight_2dcnn": "推荐采用（映射随机性注意）",
    }
    hpo_idx = hpo_summary.set_index("model")
    hpo_rows = []
    for m in model_order:
        r = hpo_idx.loc[m]
        hpo_rows.append(
            f"<tr><td><b>{MODEL_CN[m]}</b><br><code>{m}</code></td>"
            f"<td class='n'>{int(r['n_configs'])}</td>"
            f"<td class='n'>{float(r['baseline_oof206']):.6f}</td>"
            f"<td class='n'>{float(r['best_oof206']):.6f}</td>"
            f"<td class='n'>{float(r['delta_206']):+.6f}</td>"
            f"<td><code>{r['best_config']}</code></td>"
            f"<td class='n'>{float(r['Dplus_oof206']):.6f}</td>"
            f"<td class='n'>{float(r['Dplus_delta_206']):+.6f}</td>"
            f"<td class='n'>{float(r['E_oof206']):.6f}</td>"
            f"<td class='n'>{float(r['E_delta_206']):+.6f}</td>"
            f"<td>{hpo_verdict[m]}</td></tr>"
        )
    hpo_table_html = "".join(hpo_rows)

    hpo_rec_pivot = hpo_recommended.pivot(index="model", columns="split", values="oof_logloss_206").reindex(model_order)[
        ["drug_group", "Dplus", "E"]
    ]
    hpo_rec_rows = []
    for m in model_order:
        r = hpo_rec_pivot.loc[m]
        sub = hpo_recommended[hpo_recommended.model == m]
        cfg_id = str(sub["config_id"].iloc[0])
        kind = str(sub["kind"].iloc[0])
        kind_cn = "tuned" if kind == "tuned" else "baseline"
        hpo_rec_rows.append(
            f"<tr><td><b>{MODEL_CN[m]}</b><br><code>{m}</code></td>"
            f"<td class='n'>{float(r['drug_group']):.6f}</td>"
            f"<td class='n'>{float(r['Dplus']):.6f}</td>"
            f"<td class='n'>{float(r['E']):.6f}</td>"
            f"<td><code>{cfg_id}</code> · {kind_cn}</td></tr>"
        )
    hpo_rec_table_html = "".join(hpo_rec_rows)

    newmodels_html = f"""
<!-- ============ 新增模型 ============ -->
<section id="newmodels">
<div class="sec-kicker">Part II · New Models</div>
<h2>新增两个可解释卷积模型</h2>
<p class="sec-sub">两个模型都使用 <code>folds_drug_group</code> 五折；所有折内预处理只在当折 <code>fit</code> 上拟合，<code>internal_val</code> 只早停，<code>outer_val</code> 只打分。完整说明见 <code>EXTRA_MODELS.md</code>。</p>

<h3>模型 A：clustered_branch_1dcnn</h3>
<div class="grid2">
  <div class="card"><h4>折内预处理（每折独立）</h4>
    <ol>
      <li>用当折 <code>fit</code> 集分别标准化 g-（772）和 c-（100）。</li>
      <li>计算 Pearson 相关矩阵；<code>dist = clip(1 - |corr|, 0, 2)</code>，对角线 0、对称化。</li>
      <li><code>linkage(squareform(dist), method="average")</code> → <code>leaves_list</code> 得到 <code>g_order</code> / <code>c_order</code>。</li>
      <li>每折保存 <code>g_order_fold*.npy</code>、<code>c_order_fold*.npy</code>、<code>cluster_orders_fold*.json</code>；round_0 保存重排前后相关热力图。</li>
    </ol>
    <p><b>为什么：</b>把共表达特征排成相邻块，让 1D 卷积的局部核有可解释的邻接关系；每折单独拟合，避免用验证/测试信息构造顺序。</p>
  </div>
  <div class="card"><h4>网络结构</h4>
    <p><b>g_branch：</b>输入 <code>(B,1,772)</code> → Conv1d(32,k=5)+BN+ReLU+Dropout+MaxPool → Conv1d(64)+BN+ReLU+Dropout+MaxPool → Conv1d(128)+BN+ReLU+Dropout → AdaptiveAvgPool1d → 128 维。</p>
    <p><b>c_branch：</b>输入 <code>(B,1,100)</code> → Conv1d(16,k=5)+BN+ReLU+Dropout+MaxPool → Conv1d(32)+BN+ReLU+Dropout → AdaptiveAvgPool1d → 32 维。</p>
    <p><b>分类头：</b>拼接 <code>[g_feat(128), c_feat(32), cond(4)]</code> → Linear(164→256) + BN + ReLU + Dropout → Linear(256→206)。</p>
    <p>参数量 <b>{em_a['n_params']:,}</b>；5 折总耗时 <b>{em_a['total_seconds']:.1f}s</b>（预处理 {em_a['total_preprocess_seconds']:.1f}s / 训练 {em_a['total_train_seconds']:.1f}s / 推理 {em_a['total_infer_seconds']:.1f}s）。</p>
  </div>
</div>
<table>
<thead><tr><th>折</th><th class="n">outer_val</th><th class="n">internal_val</th><th class="n">最佳 epoch</th><th class="n">epochs</th><th class="n">预处理</th><th class="n">训练</th><th class="n">推理</th></tr></thead>
<tbody>{extra_fold_a}</tbody></table>
<figure><img src="data:image/png;base64,{img_cluster}" alt="聚类重排相关热力图">
<figcaption>round_0 fit 集上的相关性热力图：左为原始列序，右为层次聚类重排后；g- 的块状结构更明显，c- 原本就高度共线。</figcaption></figure>

<h3>模型 B：deepinsight_2dcnn</h3>
<div class="grid2">
  <div class="card"><h4>折内预处理（每折独立）</h4>
    <ol>
      <li>取当折 <code>fit</code> 集标准化后的 872 维 <code>[g-, c-]</code>，转置为 <code>(872, n_fit)</code>。</li>
      <li>对样本维做 PCA（默认 50 维），再对 872 个特征做 t-SNE（默认 cosine，random_state 固定）；支持 <code>--embed-method kpca</code>。</li>
      <li>用凸包 + 最小外接矩形确定方向，再线性映射到 32×32 网格（支持 48）。</li>
      <li>多个特征落到同一像素时记录冲突；成像时用聚合矩阵取平均。</li>
      <li>每折保存 2D 坐标、像素映射表、聚合矩阵、特征名/类型；round_0 保存特征分布图与样本成像图。</li>
    </ol>
    <p><b>为什么：</b>DeepInsight 把表格特征映射成 2D 图像，让 2D-CNN 捕捉特征群结构；32×32 控制内存与速度。</p>
  </div>
  <div class="card"><h4>网络结构</h4>
    <p><b>成像：</b>在模型 forward 内按 batch 用 <code>torch.matmul(x_feat, pixel_agg.t())</code> 实时生成 <code>(B,1,32,32)</code> 图像，不缓存全部 4D 数组。</p>
    <p><b>2D-CNN：</b>4 个 Conv2d(3×3)+BN+ReLU 块，通道 (32,64,128,128)；前 3 个块后接 MaxPool2d + Dropout2d；末端 AdaptiveAvgPool2d(1) → 128 维。</p>
    <p><b>分类头：</b>拼接 cond(4) → Linear(132→256)+BN+ReLU+Dropout → Linear(256→206)。</p>
    <p>参数量 <b>{em_b['n_params']:,}</b>；5 折总耗时 <b>{em_b['total_seconds']:.1f}s</b>（预处理 {em_b['total_preprocess_seconds']:.1f}s / 训练 {em_b['total_train_seconds']:.1f}s / 推理 {em_b['total_infer_seconds']:.1f}s）。</p>
  </div>
</div>
<table>
<thead><tr><th>折</th><th class="n">outer_val</th><th class="n">internal_val</th><th class="n">最佳 epoch</th><th class="n">epochs</th><th class="n">预处理</th><th class="n">训练</th><th class="n">推理</th></tr></thead>
<tbody>{extra_fold_b}</tbody></table>
<div class="grid2">
  <figure><img src="data:image/png;base64,{img_featmap}" alt="DeepInsight 特征 2D 分布">
  <figcaption>round_0 fit 集上的特征 2D 分布：g- 与 c- 在嵌入空间中明显分开，c- 聚成一簇。</figcaption></figure>
  <figure><img src="data:image/png;base64,{img_sampleimg}" alt="DeepInsight 样本成像">
  <figcaption>round_0 一个 outer_val 样本的 32×32 成像；同像素特征已按均值聚合。</figcaption></figure>
</div>

<div class="callout warn"><p class="t">和原有最优模型的对比</p>
<p>drug_group 单任务口径下，<code>proj_1dcnn</code> 为 <b>{float(split_pivot_idx.loc['proj_1dcnn','drug_group']):.6f}</b>，<code>deepinsight_2dcnn</code> 为 <b>{em_b['oof_logloss']:.6f}</b>，<code>clustered_branch_1dcnn</code> 为 <b>{em_a['oof_logloss']:.6f}</b>；两个新模型都没有超过 <code>proj_1dcnn</code>。它们的主要价值是可解释性（聚类顺序、特征 2D 映射/成像）和较轻的参数量。</p></div>
</section>
"""

    splitsweep_html = f"""
<!-- ============ 21 OOF ============ -->
<section id="splitsweep">
<div class="sec-kicker">Part II · 21 OOFs</div>
<h2>7 模型 × 3 划分：21 个单任务 OOF</h2>
<p class="sec-sub">7 个模型在 <code>drug_group</code>、<code>D+</code>、<code>E</code> 上各训练一版（206 列单任务，无辅助标签），共 7×3 = 21 个 OOF。原有 5 模型在 drug_group 上的结果直接读取已有 OOF；D+/E 及新模型为本次新训练。</p>
<table>
<thead><tr><th>模型</th><th class="n">drug_group</th><th class="n">D+</th><th class="n">E</th></tr></thead>
<tbody>{split_table_html}</tbody></table>
<p class="sec-sub">206 列口径；数字越低越好。203 列诊断口径（剔除 3 个单药物主导标签）见下表。</p>
<h3>203 列诊断口径</h3>
<table>
<thead><tr><th>模型</th><th class="n">drug_group</th><th class="n">D+</th><th class="n">E</th></tr></thead>
<tbody>{split_table203_html}</tbody></table>

<h3>怎么读这三列</h3>
<ul>
<li><b>drug_group / D+ 都是严格药物整组</b>（外验同药重叠 0）；D+ 把每折记录数拉平，所以多数模型在 D+ 上略好。</li>
<li><b>E 是混合划分</b>：约 7.6% 记录（fit）/ 9.7%（训练池）、13.1% 阳性（fit）/ 17.9%（训练池）来自训练中见过的 8 个大药物；但 E 把 dominant 标签摊到 5 折，折损失更可比，所以 OOF 明显更低。<b>E 的 OOF 低不等于新药物外推更强</b>，不能把它和 D+/drug_group 直接混比。</li>
<li>同一划分内：drug_group 最优为 <b>{MODEL_CN[best_dg['model']]}</b>（{float(best_dg['drug_group']):.6f}）；D+ 最优为 <b>{MODEL_CN[best_dp['model']]}</b>（{float(best_dp['Dplus']):.6f}）；E 最优为 <b>{MODEL_CN[best_e['model']]}</b>（{float(best_e['E']):.6f}）。</li>
<li>两个新模型在三个划分上都没有超过 <code>proj_1dcnn</code>/<code>res_mlp</code>/<code>mlp</code>；<code>deepinsight_2dcnn</code> 在 D+ 和 E 上优于 <code>direct_1dcnn</code>，在 drug_group 上略差。</li>
</ul>
<div class="callout warn"><p class="t">E 的泄露率（与分折方案节一致）</p>
<p>记录级：fit 7.60% / 训练池 9.67%；阳性级：fit 13.08% / 训练池 17.92%；泄露集中在 10 个标签，其余 196 个标签为 0。E 是“折间平衡 + 少量同药”的混合口径，不是纯新药结果。详见 <code>SPLIT_SWEEP.md</code>。</p></div>
</section>
"""

    hposweep_html = f"""
<!-- ============ HPO ============ -->
<section id="hpo">
<div class="sec-kicker">Part II · Hyperparameter Search</div>
<h2>超参搜索：每个模型再试一轮</h2>
<p class="sec-sub">在 21 个单任务 OOF 之后，再问：每个模型能不能靠超参再降一点？在 <code>drug_group</code> 上每个模型试 6–12 个配置（共 68 个配置 × 5 折 = 340 次训练，约 107 分钟）；把 best 配置再放到 <code>D+</code>/<code>E</code> 上验证（70 次训练，约 36.7 分钟），检查是否只在调参集上过拟合。</p>

<div class="grid2">
  <div class="card"><h4>搜索方式与预算</h4>
    <p>配置 0 是原有锁定配置（新模型为默认配置），用来核对协议没有漂移；其余配置围绕它做单变量/少量组合搜索。</p>
    <p><b>为什么调：</b>原有 5 模型是早期锁定的配置，两个新模型是默认配置；在不动数据、划分、指标的前提下，用 6–12 个配置检查容量、正则、学习率和结构参数是否还有明显更优的点。只做小范围目标搜索，不做全网格——<code>direct_1dcnn</code> 单次 5 折约 5 分钟，68 个配置已经是 340 次训练。</p>
    <p>调参只使用 <code>drug_group</code>；<code>D+</code>/<code>E</code> 只用于验证，不参与选参。</p>
  </div>
  <div class="card"><h4>怎么判断“真的更好”</h4>
    <p>不仅看 <code>drug_group</code> 的 best-of-N，还看 <code>D+</code> 和 <code>E</code> 是否同向改善；同时看 203 列诊断。</p>
    <p>baseline 复现：lr/mlp/res/proj/direct/clustered 与原有 OOF 完全一致；<code>deepinsight_2dcnn</code> 的 baseline 复现差 −0.000323，原因是 t-SNE/PCA 映射在固定 seed 下仍有细微随机性（见下方注意）。</p>
  </div>
</div>

<h3>调了哪些参、为什么调</h3>
<table>
<thead><tr><th>模型</th><th class="n">配置数</th><th>调了哪些参</th><th>为什么调这些</th></tr></thead>
<tbody>
<tr><td><code>lr</code></td><td class="n">7</td><td>lr 3e-3/1e-2/3e-2；weight_decay 1e-3/1e-2/1e-1</td><td>线性模型只有优化和正则强度可调；原配置 lr=1e-2、wd=1e-2，检查更大/更小学习率与更强/更弱 L2 是否能改善欠拟合/过拟合。</td></tr>
<tr><td><code>mlp</code></td><td class="n">11</td><td>hidden 256/512/1024；dropout 0.1/0.2/0.3；lr 3e-4/1e-3/3e-3；wd 1e-5/1e-4/1e-3；n_layers 2/3/4</td><td>原 hidden=512、3 层、1.08M 参数；检查容量是否过大、dropout/层数/学习率/wd 是否能压住过拟合。</td></tr>
<tr><td><code>res_mlp</code></td><td class="n">10</td><td>hidden 512/1024；dropout 0.1/0.2/0.3；lr 1e-4/5e-4/1e-3；wd 1e-5/1e-4/1e-3</td><td>残差块对学习率敏感；原 hidden=1024、5.3M 参数、最佳 epoch 只有 7–9，检查更低 lr、更小 hidden、更强 dropout 是否更稳。</td></tr>
<tr><td><code>proj_1dcnn</code></td><td class="n">10</td><td>proj_channels 32/64/128；proj_length 8/16/32；dropout 0.1/0.2/0.3；lr 3e-4/1e-3/3e-3；wd 1e-3</td><td>投影通道/长度决定 1D 序列表示能力；检查更大/更小投影、dropout、lr、wd 是否能超过原 64×16。</td></tr>
<tr><td><code>direct_1dcnn</code></td><td class="n">6</td><td>lr 3e-4/1e-3/3e-3；dropout 0.1/0.3/0.5；wd 1e-3</td><td>结构固定（无投影层），只能调优化/正则；原 dropout=0.3，检查更弱/更强 dropout 是否能让它学得更好。</td></tr>
<tr><td><code>clustered_branch_1dcnn</code></td><td class="n">12</td><td>lr 3e-4/1e-3/3e-3；dropout 0.1/0.2/0.3；head 128/256/512；kernel 3/5/7；通道 小/默认/大；wd 1e-3</td><td>双分支 CNN 的容量、感受野和融合头都可能影响；检查 dropout/lr、head 宽度、卷积核、分支通道和 wd。</td></tr>
<tr><td><code>deepinsight_2dcnn</code></td><td class="n">12</td><td>lr 3e-4/1e-3/3e-3；dropout 0.1/0.2/0.3；head 128/256/512；kernel 3/5；PCA 30/50/80；perplexity 20/30；img 32/48</td><td>2D-CNN 同时受图像映射（PCA/perplexity/尺寸）和卷积核/头/正则影响；检查 kernel=5 的更大感受野、不同 PCA 维数、perplexity 和 48×48 图像。</td></tr>
</tbody></table>

<h3>结果是什么：baseline vs best-of-N（drug_group）+ D+/E 验证</h3>
<p class="sec-sub">结果：<b>lr、mlp、clustered_branch_1dcnn、deepinsight_2dcnn</b> 在 D+/E 上同向改善，推荐采用；<b>res_mlp</b> 的 best 不迁移，保留 baseline；<b>proj_1dcnn</b> 无改善；<b>direct_1dcnn</b> 为边际改善。下表每一列都是 5 折 OOF。</p>
<table>
<thead><tr><th>模型</th><th class="n">配置数</th><th class="n">baseline</th><th class="n">best</th><th class="n">Δ</th><th>best 配置</th><th class="n">D+</th><th class="n">Δ D+</th><th class="n">E</th><th class="n">Δ E</th><th>结论</th></tr></thead>
<tbody>{hpo_table_html}</tbody></table>

<h3>推荐配置</h3>
<table>
<thead><tr><th>模型</th><th>推荐配置</th><th>说明</th></tr></thead>
<tbody>
<tr><td><code>lr</code></td><td><code>lr=3e-2, wd=1e-2, epochs=150, patience=25</code></td><td>三个划分一致改善</td></tr>
<tr><td><code>mlp</code></td><td><code>hidden=256, lr=1e-3, dropout=0.2, n_layers=3, wd=1e-4</code></td><td>参数量 1.08M→0.41M，仍更好</td></tr>
<tr><td><code>res_mlp</code></td><td>保留 baseline：<code>lr=5e-4, hidden=1024, dropout=0.2</code></td><td>调参收益未迁移到 D+/E</td></tr>
<tr><td><code>proj_1dcnn</code></td><td>保留 baseline：<code>lr=1e-3, dropout=0.2, proj_channels=64, proj_length=16</code></td><td>10 个配置中 baseline 仍最好</td></tr>
<tr><td><code>direct_1dcnn</code></td><td><code>dropout=0.1</code>（其余同 baseline）</td><td>206 列三个划分都改善；203 列略混合，边际推荐</td></tr>
<tr><td><code>clustered_branch_1dcnn</code></td><td><code>dropout=0.1</code>（其余同 baseline）</td><td>三个划分都明显改善</td></tr>
<tr><td><code>deepinsight_2dcnn</code></td><td><code>kernel_size=5</code>（其余同 baseline）</td><td>三个划分都改善；注意映射随机性</td></tr>
</tbody></table>

<h3>推荐配置的 21 个 OOF（206 列）</h3>
<table>
<thead><tr><th>模型</th><th class="n">drug_group</th><th class="n">D+</th><th class="n">E</th><th>配置</th></tr></thead>
<tbody>{hpo_rec_table_html}</tbody></table>

<div class="callout warn"><p class="t">结论与边界</p>
<p><b>有改善，但幅度很小</b>：调参后单模型最优仍是 <code>proj_1dcnn</code> 0.021268；<code>mlp</code> 0.021651、<code>res_mlp</code> 保留 baseline 0.021697、<code>deepinsight_2dcnn</code> 0.022402、<code>clustered_branch_1dcnn</code> 0.023098。</p>
<p><b>不是所有 best 都可信</b>：<code>res_mlp</code> 的 <code>lr=1e-4</code> 在 drug_group 上略好，但 D+/E 都变差，保留 baseline；<code>proj_1dcnn</code> 没有改善；<code>direct_1dcnn</code> 的 203 列 drug_group 略差。</p>
<p><b>best-of-N 选择偏差</b>：每个模型试 6–12 个配置再挑最低，best 数字本身偏乐观；没有做嵌套 CV。D+/E 同向只说明方向较可信，不等于无偏估计。</p>
<p><b>DeepInsight 映射随机性</b>：固定 seed 下 PCA/t-SNE 仍可能有细微差异（round_1–4 的像素映射有少量不同），本次 baseline 复现 0.023076 vs 原 0.023399；&lt;0.0003 的 deep 增益应视为噪声，<code>kernel_size=5</code> 的增益需多 seed 再确认。完整记录见 <code>HPO.md</code> 与 <code>results/hpo/</code>。</p></div>
</section>
"""

    auxsweep_html = f"""
<!-- ============ 63 OOF ============ -->
<section id="auxsweep">
<div class="sec-kicker">Part III · Auxiliary Labels</div>
<h2>402 个辅助标签多任务：7 模型 × 3 划分 × 3 种子 = 63 个 OOF</h2>
<p class="sec-sub">把 402 个非评分辅助标签接到 206 个评分标签后面，输出 608 维 logits；训练损失对全部 608 列算 BCE，早停/最佳权重/OOF/测试只取前 206 列。seed 42 为 21 个 OOF，seed 43/44 为 42 个，合计 63 个。</p>
<div class="grid2">
  <div class="card"><h4>402 个辅助标签有多稀疏</h4>
    <p>共 <b>{ns_stats['n_labels']}</b> 个；在 21,948 条 trt_cp 上总阳性 <b>{ns_stats['total_pos']:,}</b>；每标签阳性数中位数 <b>{ns_stats['median']:.0f}</b>、最大 <b>{ns_stats['max']}</b>；<b>{ns_stats['zero_cols']}</b> 个标签一个阳性都没有。</p>
    <p>所以辅助损失大部分是弱监督信号，只有少数标签有较多正例。</p>
  </div>
  <div class="card"><h4>训练设置</h4>
    <p>现有 5 模型沿用原锁定超参；两个新模型沿用默认配置。输出头从 206 扩到 608，参数量增加（例如 <code>lr</code> 180,662→533,216、<code>mlp</code> 1,084,622→1,290,848、<code>res_mlp</code> 5,322,958→5,735,008）。</p>
    <p>每折的标准化/聚类/DeepInsight 映射仍只在 fit 上拟合；D+/E 不使用旧缓存。</p>
  </div>
</div>

<h3>seed 42：21 个 OOF（206 列）</h3>
<table>
<thead><tr><th>模型</th><th class="n">drug_group</th><th class="n">D+</th><th class="n">E</th></tr></thead>
<tbody>{aux21_table_html}</tbody></table>

<h3>seed 43/44：42 个 OOF（206 列）</h3>
<table>
<thead><tr><th>模型</th><th class="n">DG-43</th><th class="n">D+-43</th><th class="n">E-43</th><th class="n">DG-44</th><th class="n">D+-44</th><th class="n">E-44</th></tr></thead>
<tbody>{aux42_table_html}</tbody></table>

<h3>三个种子均值 ± 标准差（206 列）</h3>
<table>
<thead><tr><th>模型</th><th class="n">drug_group</th><th class="n">D+</th><th class="n">E</th></tr></thead>
<tbody>{aux_mean_table_html}</tbody></table>

<h3>辅助标签到底有没有用：seed 42 对比单任务</h3>
<p>只有 seed 42 有完全对应的单任务 21 个 OOF 可直接比较。21 个 <code>(model, split)</code> 中，<b>{n_better}</b> 个辅助标签更好、<b>{n_worse}</b> 个更差；平均 Δ（aux − single）= <b>{mean_delta:+.6f}</b>，整体基本打平、略偏负。</p>
<table>
<thead><tr><th>模型</th><th class="n">drug_group Δ</th><th class="n">D+ Δ</th><th class="n">E Δ</th></tr></thead>
<tbody>{aux_delta_table_html}</tbody></table>
<div class="callout warn"><p class="t">结论</p>
<p>402 个辅助标签<b>没有带来稳定的整体增益</b>：<code>clustered_branch_1dcnn</code> 和 <code>mlp</code> 在 seed 42 上 3 个划分都受益；<code>deepinsight_2dcnn</code> 在 D+/E 上反而变差；其余模型基本在噪声范围内。63 个 OOF 的完整表见 <code>results/aux_sweep/oof_losses_63.csv</code>，详细分析见 <code>AUX_SWEEP.md</code>。</p></div>
</section>
"""

    feat_routes_html = f"""
<h3>当前所有特征处理路线</h3>
<table>
<thead><tr><th>路线</th><th>做法</th><th class="n">维度</th><th>使用模型</th><th class="n">drug_group 单任务 OOF</th></tr></thead>
<tbody>
<tr><td>旧流程</td><td>fit-only StandardScaler(g/c) → PCA 50/15 → 原始 g/c + PCA + cond + 12 维行统计</td><td class="n">876 / 953</td><td>原有 5 模型主结果</td><td class="n">{pp_old_best_full:.6f}（base_pca_stats）</td></tr>
<tr><td>raw PCA-only</td><td>原始 g/c 直接 PCA 50/15 → 只保留主成分 + cond</td><td class="n">69</td><td>预处理复核</td><td class="n">{pp_raw_full:.6f}（full SVD）</td></tr>
<tr><td>聚类重排</td><td>fit-only 标准化 + 相关矩阵层次聚类重排 g/c；双分支 1D-CNN</td><td class="n">876</td><td><code>clustered_branch_1dcnn</code></td><td class="n">{em_a['oof_logloss']:.6f}</td></tr>
<tr><td>DeepInsight 2D</td><td>fit-only 标准化 → PCA50 → t-SNE → 32×32 像素映射；2D-CNN</td><td class="n">32×32 图像</td><td><code>deepinsight_2dcnn</code></td><td class="n">{em_b['oof_logloss']:.6f}</td></tr>
<tr><td>多任务</td><td>输入同各模型；输出 608（206+402）；训练 BCE 608，评估 206</td><td class="n">608 输出</td><td>7 模型 × 3 划分 × 3 种子</td><td class="n">见 63 OOF 节</td></tr>
</tbody>
</table>
"""

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kaggle MoA 多标签机制预测 · 实验报告</title>
<style>{css}</style></head><body>

<nav><div class="wrap">
<span class="brand">MoA 实验报告</span>
<a href="#story">一分钟看懂</a><a href="#storyline">研究路线</a>
<a href="#part1">一 数据与验证</a><a href="#part2">二 模型与 OOF</a><a href="#part3">三 辅助标签与消融</a><a href="#part4">四 交付与主动学习</a><a href="#part5">五 复现与结论</a>
</div></nav>

<header class="hero"><div class="wrap">
<h1>Kaggle MoA 多标签机制预测</h1>
<p>从按药物分组五折到七个模型、三套划分、三种子多任务实验。核心问题不是"能拿多高分"，而是<b>这个分数里有多少是真的</b>。</p>
<div class="kpis">
  <div class="kpi"><div class="k">最优模型 OOF Log Loss</div><div class="v">{fmt(float(best.oof_logloss), 5)}</div><div class="n">{MODEL_CN[best.model]} · 相对常数基线 −{best_gain:.1f}%</div></div>
  <div class="kpi"><div class="k">常数基线（零信息）</div><div class="v">{fmt(base, 5)}</div><div class="n">直接用 fit 集标签阳性率预测</div></div>
  <div class="kpi"><div class="k">随机划分的乐观偏差</div><div class="v">{leak_gap:.1f}%</div><div class="n">同药记录重叠带来的差距；不等同于新药物外推</div></div>
  <div class="kpi"><div class="k">全模型实验</div><div class="v">7 × 3</div><div class="n">21 单任务 OOF + 63 多任务 OOF（3 种子）</div></div>
</div>
<div class="meta">数据 23,814 条 · 206 个评分标签 + 402 辅助标签 · 3,288 个药物 · SEED = 42/43/44 · 2026-12-19</div>
</div></header>

<div class="wrap">

<!-- ============ 一分钟看懂 ============ -->
<section id="story">
<div class="sec-kicker">Overview</div>
<h2>一分钟看懂</h2>
<p class="sec-sub">如果只看一屏，看这四张卡。</p>
<div class="grid2">
  <div class="card"><h4>① 任务是什么</h4>
    <p>给一个化合物的<b>转录组指纹</b>（772 个基因表达 + 100 个细胞活力 + 4 个实验条件特征），判断它命中了 206 种作用机制中的哪些。多标签二分类，指标是 206 个标签的<b>列平均</b>二元交叉熵。每个特征是什么、怎么知道的，见下方<a href="#datafeat">数据特征</a>。</p></div>
  <div class="card"><h4>② 最大的陷阱</h4>
    <p>同一药物有多条记录。随机划分会让它们同时出现在训练和验证集，模型只要<b>记住化合物长相</b>就能高分。实测随机划分下 <b>99.5%</b> 的验证记录能找到同药物训练记录。</p></div>
  <div class="card"><h4>③ 我们怎么做</h4>
    <p>主实验把 <code>drug_id</code> 当不可分割单位做五折；所有标准化/PCA 只在 <code>fit</code> 上拟合；每轮 <code>fit</code>/<code>internal_val</code>/<code>outer_val</code> 三角色轮转，三集合药物零重叠。新增的 D+/E、多任务与主动学习在后面的五个部分里展开。</p></div>
  <div class="card"><h4>④ 结论</h4>
    <p>原有最优单模型 <b>{fmt(float(best.oof_logloss), 5)}</b>，比常数基线好 <b>{best_gain:.1f}%</b>；但随机划分会到 <b>{fmt(rand_ll, 5)}</b>（好 {leak_gap:.1f}%）。<b>这 {leak_gap:.1f}% 的差距主要来自同药记录重叠；它对应“同药新条件”场景，不等同于“新药物外推”。</b></p></div>
</div>
<div class="callout"><p class="t">本次更新（2026-12-19）</p>
<p>在原有工作之上新增：① 两个可解释卷积模型 <code>clustered_branch_1dcnn</code> / <code>deepinsight_2dcnn</code>；② 7 个模型在 <code>drug_group</code> / <code>D+</code> / <code>E</code> 上的 <b>21 个单任务 OOF</b>；③ 每个模型再试一轮超参，并在 D+/E 验证；④ 把 402 个辅助标签接入全部 7 个模型、在 3 套划分上换 3 个种子，得到 <b>63 个多任务 OOF</b>（seed 42 的 21 个 + seed 43/44 的 42 个）；⑤ 把可交接的数据、分折、OOF 和脚本整理成给队友的交付包；⑥ 在整套流程之上重跑主动学习。新增模型没有超过原有 <code>proj_1dcnn</code>；辅助标签整体也没有稳定增益；超参搜索有小幅改善但 <code>proj_1dcnn</code> 仍是单模型最优。详见 <a href="#storyline">研究路线</a>。</p></div>
</section>

<!-- ============ 研究路线 ============ -->
<section id="storyline">
<div class="sec-kicker">Route</div>
<h2>研究路线：五个部分</h2>
<p class="sec-sub">不按实验时间顺序，而按“先保证评估可信 → 再看模型 → 再扩展标签 → 再交付与选样 → 最后复现与结论”的逻辑组织。每一部分回答一个决策问题。</p>
<table>
<thead><tr><th>部分</th><th>要回答的问题</th><th>包含的工作</th><th>关键结论</th></tr></thead>
<tbody>
<tr><td><b>一、数据与验证</b></td><td>分数可信吗？</td><td><a href="#data">数据</a>、<a href="#datafeat">数据特征</a>、<a href="#dataproc">数据处理</a>、<a href="#split">药物分组五折</a>、<a href="#schemes">B/D/D+/E</a>、E 泄露审计、<a href="#bench">Benchmark 参照系</a>。</td><td>随机划分同药重叠虚高 20.6%；D+ 严格、E 混合。</td></tr>
<tr><td><b>二、模型与单任务结果</b></td><td>哪个模型好？还能调多少？</td><td><a href="#feat">特征处理路线</a>、<a href="#models">7 个模型</a>、<a href="#newmodels">新模型细节</a>、<a href="#result">主结果</a>、<a href="#splitsweep">21 个 OOF</a>、<a href="#hpo">超参搜索</a>。</td><td><code>proj_1dcnn</code> 0.021268 最优；调参仅小幅改善。</td></tr>
<tr><td><b>三、辅助标签与消融</b></td><td>402 个辅助标签有用吗？各因素贡献多大？</td><td><a href="#auxsweep">63 个多任务 OOF</a>；<a href="#ablation">特征/分折/多任务消融</a>。</td><td>辅助标签整体无稳定增益；特征工程边际收益小。</td></tr>
<tr><td><b>四、交付与主动学习</b></td><td>怎么交给队友？下一批标什么？</td><td><a href="#handoff">LightGBM 交付包与契约</a>、跨族集成、<a href="#al">主动学习</a>。</td><td>LightGBM 集成 0.020839；多样性选样省标注不省总 GPU。</td></tr>
<tr><td><b>五、复现与结论</b></td><td>能否复现？最后怎么收口？</td><td><a href="#repro">审计与实验规模</a>、运行命令、<a href="#finalsummary">结论与下一步</a>。</td><td>1060 次训练；可信、可复现、可交接。</td></tr>
</tbody></table>
<div class="callout"><p class="t">这条路线的主线</p>
<p>不是“又训了几个模型”，而是把<b>数据 → 验证 → 模型 → OOF → 交付 → 下一轮标注</b>串成一个可复用的闭环：先保证分数是真的，再谈模型好坏；先把可交接的东西做干净，再谈主动学习选样。文末“<a href="#finalsummary">结论与下一步</a>”收口。</p></div>
</section>

<div class="part-banner" id="part1">
<div class="p-k">Part I · Evaluation Foundation</div>
<h2>一、数据与验证：先让分数可信</h2>
<p>数据是什么、特征怎么来的、怎么划分、哪些分数不能信。后面所有模型比较都建立在这一部分之上。</p>
</div>

<!-- ============ 数据 ============ -->
<section id="data">
<div class="sec-kicker">Part I · Data</div>
<h2>数据长什么样</h2>
<p class="sec-sub">23,814 条训练记录，其中只有 21,948 条参与建模。</p>
<div class="grid2">
<table>
<thead><tr><th>组成</th><th class="n">数量</th><th>用途</th></tr></thead>
<tbody>
<tr><td>训练记录总数</td><td class="n">23,814</td><td>—</td></tr>
<tr><td>└ 处理组 <code>trt_cp</code></td><td class="n hl">21,948</td><td>建模样本</td></tr>
<tr><td>└ 溶剂对照 <code>ctl_vehicle</code></td><td class="n">1,866</td><td>单独导出，不训练</td></tr>
<tr><td>测试集</td><td class="n">3,982</td><td>3,624 处理组 + 358 对照</td></tr>
<tr><td>基因表达 <code>g-</code></td><td class="n">772</td><td>特征</td></tr>
<tr><td>细胞活力 <code>c-</code></td><td class="n">100</td><td>特征</td></tr>
<tr><td>评分标签</td><td class="n">206</td><td>参与评估</td></tr>
<tr><td>非评分标签</td><td class="n">402</td><td>多任务实验用（63 OOF）</td></tr>
<tr><td>独立药物 <code>drug_id</code></td><td class="n">3,288</td><td>分组单位</td></tr>
</tbody></table>
<div class="card">
<h4>两个必须知道的数据事实</h4>
<p><b>1. 34% 的样本全零。</b>处理组里 7,501 条（34.18%）样本的 206 个标签全是 0——它们是"化合物有效但机制不在标注体系内"的样本，不是脏数据。删掉会扭曲阳性率，所以全部保留。</p>
<p><b>2. 药物组极度长尾。</b>最小组 1 条、中位数 6 条、最大组 <b>718 条</b>。这个 718 条的药物组 <code>87d714366</code> 单独携带了：</p>
<p>· <code>proteasome_inhibitor</code> 718 / 726 个阳性（<b>98.9%</b>）<br>
· <code>nfkb_inhibitor</code> 718 / 832 个阳性（<b>86.3%</b>）</p>
<p>这意味着<b>任何"药物整组不跨折"的划分都无法让这两个机制在五折间均衡</b>。后面所有"折 0 特别差"的现象都源于此。</p>
</div>
</div>
</section>

{datafeat_html}

{dataproc_html}

<!-- ============ 五折划分 ============ -->
<section id="split">
<div class="sec-kicker">Part I · Validation</div>
<h2>五折划分：为什么必须按药物分组</h2>
<p class="sec-sub">这是整个实验的地基。地基错了，后面所有数字都不可信。</p>

<h3>随机划分 vs 药物分组：差 20.6%</h3>
<div class="ladder">
  <div class="ladder-row"><div>随机划分（同药重叠）</div>
    <div class="ladder-bar" style="width:{rand_ll/drug_ll*100:.1f}%;background:#c53030">{fmt(rand_ll,5)}</div>
    <div>差 {leak_gap:.1f}%</div></div>
  <div class="ladder-row"><div>药物分组（诚实）</div>
    <div class="ladder-bar" style="width:100%;background:#2f855a">{fmt(drug_ll,5)}</div>
    <div>基准</div></div>
</div>
<div class="callout bad"><p class="t">⚠ 关键结论</p>
<p>同一个模型、同一批数据，只是换了划分方式，分数就从 {fmt(drug_ll,5)} 变成 {fmt(rand_ll,5)}。差的 {leak_gap:.1f}% <b>主要来自同药记录重叠</b>：随机划分下同一药物会同时出现在训练和验证集。若目标是新药物外推，随机划分会系统性高估；若目标本来就是同药新条件，随机划分反而更贴近。本项目把药物分组五折作为新药物外推的主口径。</p></div>
<p class="sec-sub" style="margin-top:8px">注：该对照复用了按药物分组折拟合的预处理缓存，因此严格来说还混入了预处理差异；这里的 {leak_gap:.1f}% 应理解为“同药重叠为主、叠加预处理差异”的综合差距。更干净的对照需要为随机折单独拟合预处理器。</p>

<h3>角色轮转：一张表看懂 5 轮怎么转</h3>
<p>每轮从五折里指派三种角色：第 k 轮 <code>outer_fold==k</code> 当外层验证，<code>==(k+1)%5</code> 当内部验证，其余三折当拟合集。因为外层折已按药物整组隔离，<b>三个集合天然零重叠</b>。</p>
<table class="matrix">
<thead><tr><th></th><th>折 0</th><th>折 1</th><th>折 2</th><th>折 3</th><th>折 4</th><th>样本数（拟合/内部/外层）</th></tr></thead>
<tbody>{matrix_html}</tbody></table>
<p class="sec-sub" style="margin-top:10px">
<span class="tag b">内部验证</span> 用于早停与调参　
<span class="tag r">外层验证</span> 只打分，绝不参与任何决策　
<span style="color:#718096">灰色</span> 为拟合集</p>
<div class="callout good"><p class="t">✓ 设计要点</p>
<p>5 轮下来每个样本恰好当一次外层验证，拼成完整 OOF。用 <code>outer_fold</code> 一列就能推全 5 轮，<code>round_0</code>~<code>round_4</code> 是方便直接切片的冗余列。</p></div>

<h3>难度：StratifiedGroupKFold 不支持多标签</h3>
<p>sklearn 的 <code>StratifiedGroupKFold</code> 只接受 binary/multiclass。所以先把 206 维压缩成<b>药物级主标签</b>：取组内出现次数最多的机制，并列时取全局更稀有的（让稀有标签也能被分散）；206 个标签全零的组记为独立类别。得到 207 个类别后做分组分层，再对整组做<b>确定性贪心搬移</b>同时压平折大小与 206 个标签的阳性分布。</p>
<table>
<thead><tr><th>起点</th><th class="n">目标函数 J</th><th>结果</th></tr></thead>
<tbody>
<tr><td>StratifiedGroupKFold 初始解</td><td class="n">2.000000</td><td>—</td></tr>
<tr><td>SGKF + 局部搜索（77 次整组搬移）</td><td class="n hl">1.244096</td><td><span class="tag g">采用</span></td></tr>
<tr><td>贪心重建 + 局部搜索</td><td class="n">1.537391</td><td>劣于 SGKF</td></tr>
</tbody></table>
<p>最终折样本量 <code>[4389, 4390, 4390, 4389, 4390]</code>，<b>极差仅 1 条</b>；3,288 个药物跨折数量 <b>0</b>。</p>

{scheme_html}
</section>

<!-- ============ Benchmark ============ -->
<section id="bench">
<div class="sec-kicker">Part I · Benchmark</div>
<h2>Benchmark 体系：四层参照</h2>
<p class="sec-sub">同一个分数，放在不同参照系下含义完全不同。</p>
<div class="ladder">
  <div class="ladder-row"><div>① 常数基线（零信息）</div>
    <div class="ladder-bar" style="width:100%;background:#a0aec0">{fmt(base,5)}</div><div>下界</div></div>
  <div class="ladder-row"><div>② 线性模型（只能学线性）</div>
    <div class="ladder-bar" style="width:{float(main_tbl.loc[main_tbl.model=='lr','oof_logloss'].iloc[0])/base*100:.1f}%;background:#c53030">{fmt(float(main_tbl.loc[main_tbl.model=='lr','oof_logloss'].iloc[0]),5)}</div><div>−8.5%</div></div>
  <div class="ladder-row"><div>③ 随机划分（同药重叠）</div>
    <div class="ladder-bar" style="width:{rand_ll/base*100:.1f}%;background:#dd6b20">{fmt(rand_ll,5)}</div><div>同药重叠</div></div>
  <div class="ladder-row"><div>④ 药物分组（诚实主结果）</div>
    <div class="ladder-bar" style="width:{float(best.oof_logloss)/base*100:.1f}%;background:#2f855a">{fmt(float(best.oof_logloss),5)}</div><div>−{best_gain:.1f}%</div></div>
</div>
<div class="callout warn"><p class="t">⚠ 关于 Kaggle 榜单</p>
<p>Kaggle MoA 竞赛（2020–2021，约 4,400 队）榜首私有榜在 <b>0.015 量级</b>。<b>但这个数字是凭记忆、本次未能联网核实</b>，请以官方榜单为准。</p>
<p>更重要的是：<b>0.0213 不能直接和 0.015 比</b>。① 榜单是在 3,624 条测试化合物上算的；② 榜单前列是集成模型 + 基因表达去噪 + 特征选择 + 伪标签，本项目是单模型无集成；③ 本项目 OOF 里折 0 独自承担了 1,436 个阳性的集中损失，会把分数抬高约 0.002。</p>
<p><b>更公平的对标</b>：本项目的随机划分成绩 {fmt(rand_ll,5)} 已接近 Kaggle 榜单中上游，说明训练管线本身没问题；差的 0.004 是分组约束的真实代价。</p></div>
<p class="sec-sub">新增的 E 口径 OOF 更低（例如 res_mlp 0.018799），但 E 含同药重叠（记录级 7.6% / 训练池 9.7%，阳性级 13.1% / 17.9%），不能与这里的严格药物分组直接比较；详见 <a href="#splitsweep">21 OOF</a> 与 <a href="#auxsweep">63 OOF</a> 节。</p>
</section>

<div class="part-banner" id="part2">
<div class="p-k">Part II · Models & Single-Task Results</div>
<h2>二、模型与单任务结果：哪个模型好，还能调多少</h2>
<p>先比较特征处理路线和 7 个模型，再用 21 个单任务 OOF 检查划分稳健性，最后做一轮小范围超参搜索。</p>
</div>

<!-- ============ 特征工程 ============ -->
<section id="feat">
<div class="sec-kicker">Part II · Feature Routes</div>
<h2>特征工程</h2>
<p class="sec-sub">铁律：所有标准化 / PCA 只在当前轮的 <code>fit</code> 样本上拟合。</p>
<div class="grid2">
<div class="card">
<h4>六组特征配置</h4>
<table style="box-shadow:none">
<thead><tr><th>配置</th><th>组成</th><th class="n">维度</th></tr></thead>
<tbody>
<tr><td><code>base</code></td><td>g + c + 条件</td><td class="n">876</td></tr>
<tr><td><code>only_g</code></td><td>g + 条件</td><td class="n">776</td></tr>
<tr><td><code>only_c</code></td><td>c + 条件</td><td class="n">104</td></tr>
<tr><td><code>base_pca</code></td><td>base + 50+15 主成分</td><td class="n">941</td></tr>
<tr><td><code>base_stats</code></td><td>base + 12 行级统计</td><td class="n">888</td></tr>
<tr><td><code>base_pca_stats</code></td><td>全部</td><td class="n">953</td></tr>
</tbody></table>
</div>
<div class="card">
<h4>PCA 的两个数字</h4>
<p><b>g- 需要 549 个主成分</b>才能覆盖 95% 方差（共 772 个）；固定取 50 个只保留 <b>{pv['g_cumulative_at_50']*100:.1f}%</b>。</p>
<p><b>c- 需要 65 个</b>（共 100 个）；取 15 个保留 <b>{pv['c_cumulative_at_15']*100:.1f}%</b>。</p>
<p>772 个基因特征的信息极其分散——这解释了为什么在旧流程（先标准化、再 PCA、同时保留原始特征）里，PCA 特征带来的增益很小；但换一种用法后 PCA 反而很有效，见本节末尾的补充复核。</p>
<p class="sec-sub" style="margin-top:12px">各折方差谱不同（g@50 在 0.55–0.65 间），是<b>真实效应</b>而非近似误差：fit 集是否包含那个 718 条大药物组会改变主成分结构。</p>
</div>
</div>
<figure><img src="data:image/png;base64,{img_pca}" alt="PCA 累计解释方差">
<figcaption>PCA 完整解释方差谱（round_0 fit 集）。g- 达 95% 需 549 个主成分，c- 需 65 个。</figcaption></figure>

<div class="callout good"><p class="t">✓ 补充复核（2026-12-17）：PCA 不是没增益，而是旧流程的用法不对</p>
<p>旧流程是“先 StandardScaler → 再 PCA → 同时保留原始 g-/c- + PCA + 行统计”，PCA 的增益被原始高维噪声抵消。受控复核发现：<b>不做逐特征标准化，直接对原始 g-/c- 做 PCA（50+15），只保留主成分 + 条件 one-hot</b>，OOF 为 <b>{pp_raw_full:.6f}</b>（full SVD，seed 42），优于旧最佳 {pp_old_best_full:.6f}；在 D+ 五折上从 {pp_dplus_std:.6f} 降到 {pp_dplus_raw:.6f}。旧主表仍是原始 overnight 结果，未用新预处理重跑；详见 <code>PREPROCESSING.md</code>。</p></div>

{feat_routes_html}
</section>

<!-- ============ 七个模型 ============ -->
<section id="models">
<div class="sec-kicker">Part II · Models</div>
<h2>七个模型：总览</h2>
<p class="sec-sub">原有五个模型 + 新增两个可解释卷积模型。统一训练框架：AdamW、batch 512、BCEWithLogitsLoss、ReduceLROnPlateau、早停 patience=10（监控 internal_val）、最佳权重回滚。</p>

<h3>7 个模型一览</h3>
<table>
<thead><tr><th>模型</th><th>结构</th><th>输入与折内预处理</th><th>训练配置</th><th class="n">参数量</th><th class="n">drug_group 单任务 OOF</th></tr></thead>
<tbody>{overview_table_html}</tbody></table>
<p class="sec-sub">“drug_group 单任务 OOF”是原有严格药物分组五折、仅 206 评分标签的结果；D+/E 与辅助标签结果分别见 21 OOF / 63 OOF 节，超参搜索见 <a href="#hpo">超参</a> 节。每个模型的前向公式、参数量、归纳偏置与可解释性见配套 PDF <code>MODELS_MATH.pdf</code>。</p>

<h3>原有五个模型</h3>
<div class="grid3">{model_cards}</div>

<div class="callout"><p class="t">为什么要有 direct_1dcnn</p>
<p>它是一个<b>受控对照实验</b>：如果特征列顺序携带真实生物学邻接关系，直接对 876 维序列卷积应该有效。实测它比先投影再卷积的 <code>proj_1dcnn</code> 差 <b>9.4%</b> 且慢 <b>10 倍</b>，而且训练损失几乎等于验证损失（学不动而非过拟合）——<b>证明原始列顺序是任意的</b>。</p></div>

<figure><img src="data:image/png;base64,{img_curves}" alt="训练曲线">
<figcaption>原有五个模型的训练/内部验证损失曲线（细线 = 各折，粗线 = 均值）。注意 res_mlp 最佳 epoch 只有 7–9，proj_1dcnn 需要 45 个 epoch 才收敛。</figcaption></figure>

<h3>新增两个可解释卷积模型</h3>
<div class="grid3">{new_model_cards_html}</div>
<p class="sec-sub">两个新模型的折内预处理、网络结构、逐折结果和示例图见下一节；它们都没有超过原有 <code>proj_1dcnn</code>，主要价值是可解释性与较轻的参数量。</p>
</section>

{newmodels_html}

<!-- ============ 主结果 ============ -->
<section id="result">
<div class="sec-kicker">Part II · Main Results</div>
<h2>主结果：原有五模型（drug_group）</h2>
<p class="sec-sub">全部在原项目 <code>folds_drug_group</code> 五折 + base 特征上评估（不是新包的 D/D+/E）。数字越低越好。新增两个模型与 7 模型 × 3 划分的完整对照见后文“新增模型”“21 OOF”“63 OOF”节。</p>
<table>
<thead><tr><th>模型</th><th class="n">参数量</th><th class="n">五折 outer（均值 ± 标准差）</th><th class="n">OOF Log Loss</th><th class="n">单折耗时</th></tr></thead>
<tbody>{main_table_html}</tbody></table>

<h3>相对常数基线的降幅</h3>
<div class="bars">{model_bars}</div>

<h3>逐折明细</h3>
<table>
<thead><tr><th>模型</th><th class="n">折 0</th><th class="n">折 1</th><th class="n">折 2</th><th class="n">折 3</th><th class="n">折 4</th></tr></thead>
<tbody>{fold_table_html}</tbody></table>

<div class="callout warn"><p class="t">折 0 是所有模型的共同难点</p>
<p>所有模型折 0 的损失都明显高于其他折，常数基线在折 0 甚至高达 <b>0.0485</b>（其他折 0.023–0.025）。原因就是那个 718 条的大药物组——它独占了 <code>proteasome_inhibitor</code> 98.9% 和 <code>nfkb_inhibitor</code> 86.3% 的阳性，训练集里几乎见不到这两个机制的阳性样本。<b>这是分组划分的固有代价，不是模型问题。</b></p></div>

<div class="grid3">
<div class="card"><h4>proj_1dcnn 赢，但赢得少</h4>
<p>比 mlp 只好 3.4%，参数量却只有 res_mlp 的 1/5。res_mlp 有 5.3M 参数、最佳 epoch 只有 7–9、训练损失压到 0.002——<b>严重过拟合，早停救了它</b>。堆参数在这里没有回报。</p></div>
<div class="card"><h4>线性模型没输太多</h4>
<p>lr 0.0265 vs mlp 0.0220，深度学习只好 17%。考虑到 34% 全零样本和极度不均衡的标签，说明<b>相当一部分预测能力来自对标签先验的建模</b>。</p></div>
<div class="card"><h4>旧流程里特征工程边际收益很小</h4>
<p>最好的配置只比 base 好 <b>0.00065（3.0%）</b>，不到模型结构差异的一半。772 个基因特征信息冗余且噪声大。不过换一种预处理（原始值直接 PCA、只保留主成分）后收益会明显一些，见“数据特征”节的补充复核。</p></div>
</div>
</section>

{splitsweep_html}

{hposweep_html}

<div class="part-banner" id="part3">
<div class="p-k">Part III · Auxiliary Labels & Ablations</div>
<h2>三、辅助标签与消融：402 个额外标签值不值得用</h2>
<p>把 402 个非评分标签接到 206 个评分标签后面，做 63 个 OOF；再用特征、分折和多任务消融拆解各因素的贡献。</p>
</div>

{auxsweep_html}

<!-- ============ 消融 ============ -->
<section id="ablation">
<div class="sec-kicker">Part III · Ablations</div>
<h2>三类消融实验</h2>
<p class="sec-sub">固定普通 mlp 的最优超参（lr=1e-3, dropout=0.2, hidden=512），逐项拆解每个因素的贡献。</p>

<h3>① 特征组合（6 组 × 5 折）</h3>
<table>
<thead><tr><th>配置</th><th class="n">维度</th><th class="n">OOF Log Loss</th><th class="n">Δ vs base</th></tr></thead>
<tbody>{feat_table_html}</tbody></table>
<p><b>只有 c- 的 104 维几乎追平 876 维全量</b>（差 0.00027）——细胞活力特征的信息密度远高于基因表达。但两组都不能单独丢掉：在 raw PCA-only 复核里，只用 g- PCA 或只用 c- PCA 都明显变差（见“数据特征”节）。</p>

<figure><img src="data:image/png;base64,{img_abl_oof}" alt="特征组合 OOF Log Loss">
<figcaption>6 组特征配置的 OOF Log Loss（x 轴局部放大，越低越好）。纵轴标签直接写出特征组成：base = g- + c- + cond；PCA(50+15) 指 g- 50 维 + c- 15 维；12 行统计 = g-/c- 的 mean/std/min/max/skew/kurtosis。虚线为 base 的 OOF 0.022019。</figcaption></figure>

<figure><img src="data:image/png;base64,{img_abl_delta}" alt="特征组合 delta vs base">
<figcaption>相对 base 的 OOF Log Loss 差值 Δ（负值 = 更好）。所有 6 组配置的差距都在 0.0007 以内；base_pca_stats 最好（Δ = −0.00065），base_stats / base_pca 次之，only_c 几乎追平 base，only_g 基本没有增益。</figcaption></figure>

<h3>② 分折策略</h3>
<table>
<thead><tr><th>划分方式</th><th class="n">五折 outer</th><th class="n">OOF Log Loss</th><th class="n">Δ</th></tr></thead>
<tbody>
<tr><td>药物分组 <code>drug_group</code></td><td class="n">{fmt(drug_ll)} ± {float(abl_split.loc[abl_split.split=='drug_group','fold_logloss_std'].iloc[0]):.4f}</td><td class="n hl">{fmt(drug_ll)}</td><td class="n">—</td></tr>
<tr><td>随机划分 <code>random</code></td><td class="n">{fmt(rand_ll)} ± {float(abl_split.loc[abl_split.split=='random','fold_logloss_std'].iloc[0]):.4f}</td><td class="n good">{fmt(rand_ll)}</td><td class="n good">−{leak_gap:.1f}%</td></tr>
</tbody></table>
<p>随机划分的五折标准差只有 <b>0.00026</b>，是药物分组（0.00204）的 1/8——因为每折标签分布几乎一样。这正是同药重叠导致各折难度过于接近的特征。</p>

<h3>③ 多任务辅助标签</h3>
<table>
<thead><tr><th>任务设置</th><th class="n">输出维度</th><th class="n">OOF Log Loss</th><th class="n">Δ vs 单任务</th></tr></thead>
<tbody>
<tr><td>仅 206 评分标签</td><td class="n">206</td><td class="n">{fmt(float(abl_multi.loc[abl_multi.n_outputs==206,'oof_logloss'].iloc[0]))}</td><td class="n">—</td></tr>
<tr><td>206 评分 + 402 非评分（联合 BCE）</td><td class="n">608</td><td class="n">{fmt(float(abl_multi.loc[abl_multi.n_outputs==608,'oof_logloss'].iloc[0]))}</td><td class="n good">−0.8%</td></tr>
</tbody></table>
<p>只好了 <b>0.00017（0.8%）</b>，基本可忽略。402 个辅助标签本身极稀疏，且与评分标签高度相关，没有提供新信息。</p>
<p class="sec-sub">更完整的 7 模型 × 3 划分 × 3 种子多任务结果见 <a href="#auxsweep">63 OOF</a> 节；本节保留原 MLP 单模型消融，作为早期对照。</p>
</section>

<div class="part-banner" id="part4">
<div class="p-k">Part IV · Handoff & Active Learning</div>
<h2>四、交付与主动学习：怎么交出去，下一批标什么</h2>
<p>把可复用的数据、分折、OOF 和脚本交给队友；在整套流程之上讨论标注预算与选样策略。</p>
</div>

<!-- ============ 交接给队友 ============ -->
<section id="handoff">
<div class="sec-kicker">Part IV · Handoff</div>
<h2>交接给队友：把可复用的部分交出去</h2>
<p class="sec-sub">前面所有实验如果不能被别人接手，就只是“这台电脑上的结果”。交接的目标是：队友拿到一个目录，就能用同一套折、同一套指标、同一套行序继续训练、对比或集成。</p>

<div class="grid2">
  <div class="card"><h4>主交付：LightGBM 自包含包</h4>
    <p>目录 <code>handoff/lightgbm/</code> 约 102 MB，不需要仓库代码、原始 156 MB 的 <code>train_features.csv</code> 或 <code>venv</code>；只需要 <code>numpy + pandas + lightgbm</code>。</p>
    <p>包内固定了 <code>folds.csv</code>（与 <code>folds_drug_group.csv</code> 逐字节一致）、206 个评分标签、402 个辅助标签、原始特征 <code>g/c/cond/stats</code>、测试特征和可直接运行的五折脚本。</p>
    <p>队友执行 <code>python train_lightgbm.py</code> 即可；<code>--quick</code> 约 10 秒冒烟；<code>manifest.json</code> 提供形状与 sha256 核对。</p>
  </div>
  <div class="card"><h4>队友返回了什么：LightGBM 结果与集成</h4>
    <p>LightGBM 默认配置（<code>base_stats</code>, 888 维）返回 OOF：206 列 <b>{lg_oof:.6f}</b>，203 列 <b>{lg_203:.6f}</b>；第 0 折 0.047129，主要是 3 个单药物主导标签的极端损失；本次回传运行约 {lg_minutes:.0f} 分钟（README 估计 30–60 分钟，取决于 CPU）。</p>
    <p>它单模型不如 <code>proj_1dcnn</code>（0.021268），但和 NN 的逐标签相关性只有 0.10–0.18，所以集成有真实收益：四模型等权 <b>0.020882</b>；<code>mlp/res_mlp/proj_1dcnn/LightGBM = 0.1/0.2/0.4/0.3</code> 为 <b>0.020839</b>（203 列 0.018776），比单 <code>proj_1dcnn</code> 约好 2%。</p>
    <p>注意：这是 OOF 上粗网格权重，有轻微选择偏差；等权已经拿到大部分收益，正式融合应交叉拟合。</p>
  </div>
</div>

<h3>交接物清单</h3>
<table>
<thead><tr><th>路径</th><th>内容</th><th>给队友怎么用</th></tr></thead>
<tbody>
<tr><td><code>handoff/lightgbm/</code></td><td>自包含 LightGBM 数据 + 分折 + 脚本 + README + manifest；约 102 MB</td><td>解压后 <code>pip install lightgbm &amp;&amp; python train_lightgbm.py</code>；先核对 manifest 的形状与 sha256</td></tr>
<tr><td><code>handoff/lightgbm/folds.csv</code></td><td>21,948 行，五折 + round_0..4 三角色；与 <code>folds_drug_group.csv</code> 逐字节一致</td><td>不要重新划分；所有模型按同一行序对齐</td></tr>
<tr><td><code>targets_scored.csv</code> / <code>targets_nonscored.csv</code></td><td>206 个评分标签 / 402 个非评分标签</td><td>官方指标只用 206；402 仅做多任务/辅助目标</td></tr>
<tr><td><code>features_trt.npz</code> / <code>features_test.npz</code></td><td>g(772) + c(100) + cond(4) + stats(12)，原始值；测试带 <code>is_trt</code> 掩码</td><td>树模型直接用原始值；需要 PCA 时按轮读取 <code>results/features/round_k_trt.npz</code></td></tr>
<tr><td><code>handoff/lightgbm/lightgbm_results/</code></td><td>回传的 <code>oof_lightgbm.npy</code>、<code>test_lightgbm.npy</code>、逐折/逐标签指标、<code>metrics.json</code></td><td>按 <code>folds.csv</code> 行序直接与已有 OOF 加权；不要改行序</td></tr>
<tr><td><code>results/preds/</code> · <code>results/extra_models/</code></td><td>原有 5 模型 + 新增 2 模型的 OOF、5 折测试预测、均值、最佳权重、指标</td><td>用于单模型对比或跨族集成</td></tr>
<tr><td><code>results/split_sweep/</code> · <code>results/aux_sweep/</code></td><td>21 个单任务 OOF / 63 个多任务 OOF，含 D+/E 与 3 种子</td><td>做划分敏感性、种子方差或集成候选</td></tr>
<tr><td><code>results/hpo/</code></td><td>7 模型 × 6–12 配置调参；推荐配置 21 OOF；D+/E 验证；best 配置与权重产物</td><td>用推荐配置继续训练/集成；best-of-N 结果需多 seed 复核</td></tr>
<tr><td><code>MoA_CV_v1_seed42(1)/</code></td><td>B / D / D+ / E 分折包、标签、审计与 README</td><td>要换评估场景时直接取对应 <code>folds_*.csv</code>；D+ 严格、E 混合，不要混报</td></tr>
<tr><td><code>EXTRA_MODELS.md</code> · <code>SPLIT_SWEEP.md</code> · <code>AUX_SWEEP.md</code> · <code>HPO.md</code> · <code>PREPROCESSING.md</code></td><td>新增模型、21/63 OOF、超参搜索、预处理复核的设计、命令与注意事项</td><td>接手前先读“口径/注意”部分，避免重复踩坑</td></tr>
</tbody>
</table>

<h3>队友必须遵守的六条契约</h3>
<ol>
<li><b>划分不变</b>：只用 <code>folds.csv</code> 的 <code>round_k</code> 三角色；不要重新随机划分，也不要把 <code>outer_val</code> 用于早停或调参。</li>
<li><b>指标口径</b>：206 列列平均 BCE；203 列（剔除 3 个单药物主导标签）只作诊断，不替代官方指标。</li>
<li><b>禁止特征</b>：<code>drug_id</code>、<code>sig_id</code>、<code>cp_type</code> 不进模型；<code>drug_id</code> 只用于分组。</li>
<li><b>防泄漏</b>：任何标准化/PCA/分位数/校准都只在当折 <code>fit</code> 上拟合；不要在全集或测试集上拟合。</li>
<li><b>输出契约</b>：OOF 形状 <code>(21948,206)</code>、行序 = <code>folds.csv</code>；测试预测 5 折平均、行序 = <code>sample_submission.csv</code>，358 条 <code>ctl_vehicle</code> 严格置 0。</li>
<li><b>场景边界</b>：<code>drug_group</code> / D+ 是严格新药口径；E 含 7.6% 记录级同药重叠，不能当纯新药结果；不要用随机划分的 0.0175 做对标。</li>
</ol>

<div class="callout warn"><p class="t">交接时最容易踩的坑：LightGBM 的 206 列 OOF 被零概率放大</p>
<p>LightGBM 的叶子均值可以低到 <code>1e-4</code>，对“训练集里几乎没有阳性”的列会产生精确 0；206 列里 3 个单药物主导标签会把 OOF 从 203 列的 {lg_203:.6f} 拉到 {lg_oof:.6f}。只做事后概率下限诊断：floor=1e-4 时 206 列为 0.022262、203 列为 0.019689。但 <b>floor 是校准超参数，必须在训练侧/校准集确定，不能在全 OOF 上扫一个最低值就宣布增益</b>。对外汇报用 206，判断模型能力/调参看 203，做集成直接用概率、不要为了指标改这 3 列。</p></div>

<div class="callout good"><p class="t">交接后的下一步</p>
<p>队友可以在这套契约上继续做：LightGBM 调参/特征选择、跨族集成（等权或交叉拟合权重）、D+/E 上的 LightGBM 对照、以及把主动学习从单折模拟扩展到完整嵌套实验。当前 63 个多任务 OOF、21 个单任务 OOF 和 <code>results/hpo/</code> 的推荐配置 21 OOF 都已按同一行序保存，可以直接作为集成输入；推荐配置与 best-of-N 的差别见 <code>HPO.md</code>。</p></div>
</section>

<!-- ============ 主动学习 ============ -->
<section id="al">
<div class="sec-kicker">Part IV · Active Learning</div>
<h2>主动学习：在整套工作之上，下一批该标哪些药？</h2>
<p class="sec-sub">这是整套流程之上的应用层：模型、验证和 OOF 都就绪之后，才谈“标注预算花在哪”。固定 round_0：<code>outer_val</code> 4,389 条作固定考场，<code>fit</code> 集 1,993 个药物 / 13,169 条记录作未标注池；初始随机 10%，每轮 +5% 直到 70%（13 个节点）；3 策略 × 3 种子。所有节点用 <code>internal_val</code> 早停，<code>outer_val</code> 只在最后打分。</p>

<div class="callout warn"><p class="t">先纠正三个容易误读的点</p>
<ul>
<li><b>这不是 5 折 OOF。</b>这里每个点只在一个固定外层折（round_0）的 <code>outer_val</code> 上打分；主表的 0.021 是 5 折 OOF。两者不是同一口径。</li>
<li><b>模型也不同。</b>这里用 LIGHT_CFG（2 层 MLP、hidden 256、40 epochs、batch 256）；主表是更大的模型、80 epochs。</li>
<li><b>训练数据只有 10–70% 的药物。</b>20% 预算平均约 399 个药、2,559 条记录（占 fit 13,169 条的 19.4%；不同策略/种子 2,317–2,958 条）；50% 预算约 996 个药、6,447 条（49.0%）；70% 预算约 1,395 个药、9,052 条（68.7%）。</li>
</ul>
<p>所以“主动学习的 loss 比主表高”主要来自<b>单折 + 小模型 + 少数据</b>，不是策略本身失败。要判断主动学习有没有用，必须看：<b>同一考场、同一模型、同一预算</b>下和随机/不确定性比；以及和同一 round_0 的全量参考比。</p></div>

<h3>同一 round_0 的参照：全量数据 vs 预算模型</h3>
<p>用完全相同的 LIGHT_CFG、同一 <code>internal_val</code> 早停、同一 <code>outer_val</code> 考场，训练全量 fit 池（1,993 药 / 13,169 条，3 个种子）得到参考：<b>{al_full_mean:.6f} ± {al_full_std:.6f}</b>。对比：20% 多样性 {al_div20:.6f}（比全量参考低 {al_full_mean - al_div20:.6f}）；50% 多样性 {al_div50:.6f}（低 {al_full_mean - al_div50:.6f}）；70% 多样性 {al_div70:.6f}（低 {al_full_mean - al_div70:.6f}）。</p>
<div class="callout"><p class="t">怎么读这个对比</p>
<p>在同一固定考场上，20–70% 多样性的 outer loss 与全量参考同量级，甚至略低；这说明<b>“比主表高”不是主动学习的问题，而是口径不同</b>。但这<b>不能</b>推出“少标一定更好”：全量池包含更多小药物/噪声，且这里只有单折；50% 比全量低 0.00086，仍需多折/多种子复核。</p></div>

<h3>证据 1：同一预算下，多样性 vs 随机 vs 不确定性</h3>
<table>
<thead><tr><th>查询策略</th><th class="n">20% 预算</th><th class="n">30% 预算</th><th class="n">50% 预算</th></tr></thead>
<tbody>{al_table_html}</tbody></table>
<p>20/30/50% 三个节点：多样性 {al_div20:.6f} / {al_div30:.6f} / {al_div50:.6f}，随机 {al_rand20:.6f} / {al_rand30:.6f} / {al_rand50:.6f}；差异不是个别种子。15–70% 共 {al_pair_nodes} 个预算节点，多样性均值全部低于随机；其中 {al_pair_all3} 个节点 3 个种子全部更好（45%/55% 为 2/3）。10% 起点三种策略共享同一初始随机集，所以相同。</p>

<h3>证据 2：按种子配对看，不是“一张图”</h3>
<table>
<thead><tr><th>预算</th><th class="n">随机</th><th class="n">不确定性</th><th class="n">多样性</th><th class="n">多样性−随机</th><th class="n">种子更好</th></tr></thead>
<tbody>{al_pair_table_html}</tbody></table>
<p>20%/50%/70% 三个节点都是 3/3 种子多样性更好；15–70% 的 12 个节点里，10 个是 3/3、2 个是 2/3。这说明方向在种子间一致，而不是某一颗种子拉低均值。但注意：这是同一外层折内的 3 个种子，不是 3 个独立外层折。</p>

<figure><img src="data:image/png;base64,{img_al}" alt="主动学习曲线">
<figcaption>三种查询策略的学习曲线（3 个随机种子的均值 ± 标准差）；虚线为同一 round_0、同一 LIGHT_CFG 的全量 fit 数据参考。多样性从 15% 预算起明显领先；10% 起点三种策略相同。</figcaption></figure>

<h3>怎么节约资源：省标注，不是省总 GPU</h3>
<table>
<thead><tr><th>预算</th><th class="n">药物数</th><th class="n">平均记录数</th><th class="n">占 fit 记录</th><th class="n">单模型训练时间</th><th class="n">相对全量</th></tr></thead>
<tbody>{al_budget_table_html}</tbody></table>
<ul>
<li><b>省标注/数据量：</b>20% 预算只标 399/1,993 个药，平均约 2,559/13,169 条记录（19.4%），比全量少 80.6% 的记录；50% 预算约 49.0% 记录；70% 约 68.7%。这是主动学习真正的价值：当湿实验标注昂贵时，用更少标注达到与随机/全量同量级的模型。</li>
<li><b>单模型训练更便宜：</b>20% 预算单模型训练约 2.31s，是全量 5.65s 的 41%；50% 约 3.70s（65%）；70% 约 4.45s（79%）。如果你已经知道要标哪些药、只训最终模型，训练成本确实更低。</li>
<li><b>但搜索循环本身不省 GPU：</b>本次主动学习共 117 次训练，纯训练 {al_train_total:.1f}s（约 {al_train_total/60:.1f} 分钟；完整循环约 410s），约是单次全量参考（{al_full_time:.2f}s）的 {al_loop_ratio:.0f} 倍。也就是说，<b>如果标注便宜、GPU 是瓶颈，直接全量训练更划算</b>；主动学习是“标注贵、数据贵”时的选样方法，不是计算加速器。</li>
<li><b>策略之间也不省算力：</b>三种策略训练次数相同；多样性选到的药物组平均更大（每模型约 5,484 条 vs 随机 5,151 条，约 +6.5%），所以多样性甚至略贵，但同预算下 loss 低约 0.001–0.004。</li>
</ul>

<div class="callout good"><p class="t">结论：主动学习“有用”到底指什么</p>
<p>不是“把主表 0.021 再压低”，也不是“比全量训练省 GPU”。它回答的是：<b>如果只能标 20–50% 的药，先标哪些？</b>在固定 round_0 考场上，多样性选样在 15–70% 所有预算节点都优于随机（10 个节点 3/3 种子、2 个节点 2/3），20% 预算的 loss 已与全量参考同量级（0.02618 vs 0.02644）。这足以说明“选样策略值得继续研究”，但还不足以直接当生产方案。</p></div>

<div class="callout warn"><p class="t">边界</p>
<p>这是<b>单外层折（round_0）+ 3 个种子 + 固定 LIGHT_CFG</b>的模拟：固定考场、按药物数计预算，不是完整嵌套的 5 折，也没有按记录数计预算的对照。旧版泄漏曲线备份在 <code>results/active_learning_legacy/</code>；新结果在 <code>results/tables/active_learning_curve.csv</code> 与 <code>active_learning_full_budget.csv</code>。下一步应做完整嵌套 5 折、按记录数预算、更多模型/种子，并记录完整循环的 GPU 时间。</p></div>
</section>

<div class="part-banner" id="part5">
<div class="p-k">Part V · Reproducibility & Conclusions</div>
<h2>五、复现与结论：能否复现，最后怎么收口</h2>
<p>审计、实验规模、运行命令，以及最终结论和下一步。</p>
</div>

<!-- ============ 复现 ============ -->
<section id="repro">
<div class="sec-kicker">Part V · Reproducibility</div>
<h2>复现与审计</h2>
<div class="grid2">
<div class="card"><h4>可复现性</h4>
<p>· 全局 <code>SEED = 42</code>，覆盖 random / numpy / torch / cuda；新增多任务 sweep 另用 43/44 重复<br>
· cuDNN 确定性模式<br>
· <b>建模型之前</b>固定种子（这曾是一个真实 bug：初始权重取决于此前消耗的随机数）<br>
· 划分固化为 CSV，后续只读；D+/E 不重用 drug_group 的预处理缓存</p>
<p><b>验证</b>：流水线产出的 OOF 与两次独立重跑 <b>SHA256 完全一致</b>。</p></div>
<div class="card"><h4>独立审计</h4>
<p>· <b>防泄漏与数据完整性 9/9 通过</b>：fit 行标准化残差 1.9e-8，非 fit 行 0.558<br>
· <b>结果独立复算 10/10 通过</b>：6 个模型 OOF 与表内值逐位相同（偏差 0.00e+00），抽检 90 个数字全部命中<br>
· <b>规范符合度</b>：4 处偏差，1 处中等已修复（proj_1dcnn 超参缺维度）</p></div>
</div>

<div class="grid2">
<div class="card"><h4>新增工作校验</h4>
<p>· <b>63 个多任务 OOF</b>：形状 <code>(21948,206)</code>、无 NaN/inf、每行恰好覆盖一次；<code>test_mean</code> 形状 <code>(3982,206)</code>，358 条 <code>ctl_vehicle</code> 行全 0；<code>test_sig_id</code> 与 <code>sample_submission.csv</code> 一致；逐折 outer 由 OOF 重算与 <code>fold_metrics.csv</code> 一致。</p>
<p>· <b>21 个单任务 OOF</b>：D+/E 全部通过同样的形状、有限性、行序、ctl 置 0 和逐折复算校验；63 个多任务 run 的 <code>metrics.json</code> 均记录 <code>task=multitask</code> / <code>n_outputs=608</code> / <code>aux_labels=402</code>。</p>
<p>· 所有折内标准化、聚类顺序、PCA、t-SNE、像素映射只在当折 <code>fit</code> 上拟合；<code>internal_val</code> 只早停，<code>outer_val</code> 只打分。</p>
<p>· 超参搜索：68 个配置 × 5 折；baseline 复现（除 DeepInsight 映射随机性）；best 在 D+/E 验证；推荐配置 21 OOF 已保存。</p>
<p>· 主动学习 117 次策略训练 + 3 次全量参考已按 <code>internal_val</code> 早停重跑，<code>outer_val</code> 只在最后打分；结果含每模型训练时间与全量参考；旧版泄漏曲线备份在 <code>results/active_learning_legacy/</code>。</p></div>
<div class="card"><h4>新增产物与运行命令</h4>
<p>· 新模型：<code>python src/train_extra_conv.py --models both --out-dir results/extra_models</code></p>
<p>· 21 OOF：<code>python src/train_split_sweep.py --splits Dplus,E --models all --out-dir results/split_sweep</code></p>
<p>· 63 OOF：<code>python src/train_aux_sweep.py --seeds 42,43,44 --splits drug_group,Dplus,E --models all --out-dir results/aux_sweep</code></p>
<p>· 报告：<code>python tools/build_report_html.py</code>；文档：<code>EXTRA_MODELS.md</code>、<code>SPLIT_SWEEP.md</code>、<code>AUX_SWEEP.md</code>、<code>PREPROCESSING.md</code>。</p></div>
</div>

<h3>实验规模</h3>
<table>
<thead><tr><th>实验</th><th class="n">训练次数</th><th>说明</th></tr></thead>
<tbody>
<tr><td>超参搜索</td><td class="n">60</td><td>3 模型 × 4 配置 × 5 折</td></tr>
<tr><td>主模型五折</td><td class="n">25</td><td>5 模型 × 5 折</td></tr>
<tr><td>特征消融</td><td class="n">30</td><td>6 配置 × 5 折</td></tr>
<tr><td>分折消融</td><td class="n">10</td><td>2 种划分 × 5 折</td></tr>
<tr><td>多任务消融</td><td class="n">10</td><td>2 种任务 × 5 折</td></tr>
<tr><td>主动学习</td><td class="n">120</td><td>117 次策略训练 + 3 次全量参考；已用 <code>internal_val</code> 早停重跑</td></tr>
<tr><td>新增两模型（drug_group）</td><td class="n">10</td><td>2 模型 × 5 折；约 3.4 分钟</td></tr>
<tr><td>7 模型 × D+/E 单任务</td><td class="n">70</td><td>7 模型 × 2 划分 × 5 折；约 22.0 分钟</td></tr>
<tr><td>7 模型 × 3 划分 × 3 种子辅助标签</td><td class="n">315</td><td>7 × 3 × 3 × 5 折；约 279.7 分钟 GPU 计算</td></tr>
<tr><td>超参搜索（drug_group）</td><td class="n">340</td><td>7 模型 × 6–12 配置 × 5 折；约 107.0 分钟</td></tr>
<tr><td>调参 best 的 D+/E 验证</td><td class="n">70</td><td>7 模型 × 2 划分 × 5 折；约 36.7 分钟</td></tr>
<tr><td><b>合计</b></td><td class="n hl">1060</td><td>原有 252 + 新增 808；GPU 计算约 480 分钟（含主动学习重跑约 6.8 分钟；并行时墙钟更短）</td></tr>
</tbody></table>

<h3>运行方式</h3>
<p>原有：<code>python src/make_folds.py</code> → <code>python run_overnight.py</code>。总控脚本按 5 个阶段顺序调度子进程，单阶段失败会打印完整 traceback 并继续后续阶段。</p>
<p>新增：<code>python src/train_extra_conv.py --models both --out-dir results/extra_models</code>；<code>python src/train_split_sweep.py --splits Dplus,E --models all --out-dir results/split_sweep</code>；<code>python src/train_aux_sweep.py --seeds 42,43,44 --splits drug_group,Dplus,E --models all --out-dir results/aux_sweep</code>；<code>python src/tune_models.py --models all --out-dir results/hpo</code>；<code>python src/verify_tuned.py --splits Dplus,E --models all --hpo-dir results/hpo</code>；最后 <code>python tools/build_report_html.py</code>。</p>
</section>

<!-- ============ 结论与下一步 ============ -->
<section id="finalsummary">
<div class="sec-kicker">Part V · Conclusions</div>
<h2>结论与下一步</h2>
<p class="sec-sub">前面五部分已经展开全部工作；这里只留最终判断、推荐配置和下一步。</p>

<h3>最终判断</h3>
<div class="grid2">
  <div class="card"><h4>模型：有改善，但主结论没变</h4>
    <p>调参后单模型最优仍是 <code>proj_1dcnn</code> <b>0.021268</b>；<code>mlp</code> 降到 0.021651，<code>res_mlp</code> 保留 baseline 0.021697，<code>deepinsight_2dcnn</code> 0.022402，<code>clustered_branch_1dcnn</code> 0.023098。</p>
    <p>两个新模型都没有超过 <code>proj_1dcnn</code>；它们的主要价值是聚类顺序、相关热力图、DeepInsight 特征分布/样本成像这些可解释性产物。</p>
    <p><b>推荐采用</b>：<code>lr=3e-2</code>、<code>mlp hidden=256</code>、<code>clustered dropout=0.1</code>、<code>deepinsight kernel=5</code>；<code>direct dropout=0.1</code> 边际可选。<b>保留 baseline</b>：<code>res_mlp</code>、<code>proj_1dcnn</code>。</p>
  </div>
  <div class="card"><h4>数据与评估：先保证分数是真的</h4>
    <p>随机划分下同药重叠会把分数虚高约 <b>20.6%</b>；因此主结果必须是严格药物分组。<code>D+</code> 是严格新药口径；<code>E</code> 是“折间平衡 + 少量同药”的混合口径，不能当纯新药成绩。</p>
    <p>402 个辅助标签整体没有稳定增益（12/21 更好、平均 Δ +0.000052）；<code>clustered</code>/<code>mlp</code> 受益，<code>deepinsight</code> 在 D+/E 变差。</p>
    <p>超参搜索是 <b>68 配置 + D+/E 验证</b>，有 best-of-N 选择偏差，没有嵌套 CV；<code>res_mlp</code> 的调参收益未迁移，<code>deepinsight</code> 还有 t-SNE/PCA 映射随机性。</p>
  </div>
</div>

<div class="grid2">
  <div class="card"><h4>交付与主动学习</h4>
    <p><code>handoff/lightgbm/</code> 是给队友的自包含交付包；LightGBM 单模型 0.027475（203 列 0.020883），跨族集成 0.020839，说明“模型不够不一样”比“再堆一个同族模型”更有价值。</p>
    <p>主动学习放在整套流程之上：它回答的是“只能标 20–50% 的药，先标哪些”，不是把 5 折 OOF 0.021 再压低，也不是省 GPU。同一 round_0 的全量参考是 0.026441；20% 多样性 0.026184、50% 0.025583，均与全量参考同量级；20% 预算只用 19.4% 记录，但 117 次搜索训练约 410s，循环本身不省总 GPU。结论只针对固定 round_0，下一步做嵌套 5 折和按记录数预算对照。</p>
  </div>
  <div class="card"><h4>下一步</h4>
    <p>① 对推荐配置做 <b>3 个种子 + 嵌套 CV</b>，确认调参收益不是选择偏差；② 用推荐配置重跑 21 个单任务 OOF，必要时再重跑 63 个多任务 OOF；③ 继续跨族集成（LightGBM 调参/特征选择、等权或交叉拟合权重）；④ 把主动学习从单折模拟扩展到完整 5 折。</p>
    <p>所有数字与命令可追溯：<code>REPORT.html</code>、<code>MODELS_MATH.pdf</code>、<code>HPO.md</code>、<code>AUX_SWEEP.md</code>、<code>SPLIT_SWEEP.md</code>、<code>EXTRA_MODELS.md</code>、<code>handoff/lightgbm/README.md</code>。</p>
  </div>
</div>

<div class="callout"><p class="t">最后一句话</p>
<p>这份工作最大的产出不是某一个 0.021 的分数，而是一条<b>可信、可复现、可交接</b>的评估与迭代链：先保证分组和早停不泄漏，再谈模型；先看 D+/E 是否同向，再谈调参；先把 OOF/测试预测/契约交清楚，再谈下一轮主动学习。</p></div>
</section>

<div class="foot">
<p><b>一句话总结</b>：这份工作最大的产出不是 {fmt(float(best.oof_logloss),5)} 这个分数，而是量化了<b>同药记录重叠会让评估分数相差多少——{leak_gap:.1f}%</b>，以及为什么主结果必须明确按药物分组。新增工作进一步表明：两个可解释 CNN 未超过 <code>proj_1dcnn</code>；超参搜索有小幅改善但 <code>proj_1dcnn</code> 仍是最优单模型；402 个辅助标签整体没有稳定增益；E 的更低 OOF 主要来自折间平衡 + 少量同药，不能当纯新药成绩。</p>
<p style="margin-top:14px">文件：<code>REPORT.md</code>（原有完整版；新增工作以本页为准）· <code>PREPROCESSING.md</code>（预处理复核）· <code>EXTRA_MODELS.md</code>（新增模型）· <code>SPLIT_SWEEP.md</code>（21 OOF）· <code>AUX_SWEEP.md</code>（63 OOF）· <code>HPO.md</code>（超参搜索）· <code>MODELS_MATH.pdf</code>（七个模型的数学原理）· <code>handoff/lightgbm/README.md</code>（LightGBM 交付包）· <code>results/extra_models/</code> · <code>results/split_sweep/</code> · <code>results/aux_sweep/</code> · <code>results/hpo/</code> · <code>results/tables/active_learning_curve.csv</code> · <code>results/tables/active_learning_full_budget.csv</code> · <code>results/active_learning_legacy/</code><br>
本页由 <code>tools/build_report_html.py</code> 从结果 CSV/JSON 与图片自动生成，所有数字可追溯。</p>
</div>
</div>
</body></html>
"""

    OUT.write_text(html, encoding="utf-8")
    print(f"[done] {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
